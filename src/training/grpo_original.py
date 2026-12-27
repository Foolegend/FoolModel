"""Stage 3c: GRPO following the original DeepSeekMath formulation.

Key differences from the simplified ``grpo.py`` / ``grpo_klfix.py``:

- Every outer step samples a group of completions per prompt from the current
  (old) policy pi_old, then runs ``--inner_steps`` (mu) gradient updates on the
  same batch.  Since pi_theta changes during the inner loop, the PPO/GRPO
  importance-sampling ratio rho = pi_theta / pi_old is used with clipping
  ``min(rho * A, clip(rho, 1-eps, 1+eps) * A)``.
- Advantages are group-relative: (r_i - mean(r)) / std(r), shared by all tokens
  of a completion.
- The KL penalty uses the per-token k3 estimator
  ``pi_ref/pi_theta - log(pi_ref/pi_theta) - 1`` and each response is
  normalized by its own completion length ``1 / |o_i|``.
"""

from __future__ import annotations

import argparse
import random
import re

import torch
import torch.nn.functional as F

from ..core.utils import (
    cosine_lr,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    set_seed,
)
from ..datasets.dataset import read_jsonl, render_prompt

NUMBER_RE = re.compile(r"-?\d+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=str, default="checkpoints/sft.pt")
    parser.add_argument("--data", type=str, default="data/rl_prompts.jsonl")
    parser.add_argument("--out", type=str, default="checkpoints/rl3.pt")

    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument(
        "--inner_steps",
        type=int,
        default=4,
        help="GRPO mu: gradient updates per sampled batch",
    )
    parser.add_argument(
        "--clip_eps",
        type=float,
        default=0.2,
        help="PPO/GRPO importance-sampling ratio clipping range",
    )
    parser.add_argument("--batch_prompts", type=int, default=8)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.04, help="KL penalty weight")
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=50)
    parser.add_argument("--eval_max", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def reward_from_completion(completion: str, answer: str) -> float:
    """1.0 if the last integer in the completion matches the answer."""
    numbers = NUMBER_RE.findall(completion)
    if not numbers:
        return 0.0
    try:
        return 1.0 if int(numbers[-1]) == int(answer) else 0.0
    except ValueError:
        return 0.0


@torch.no_grad()
def sample_group(
    model,
    tokenizer,
    instruction: str,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    stop_ids: list[int],
    device: torch.device,
) -> tuple[list[int], list[str]]:
    """Sample `group_size` completions for one instruction."""
    prompt_ids = tokenizer.encode(render_prompt(instruction))
    if len(prompt_ids) + max_new_tokens > model.config.block_size:
        raise ValueError(
            "prompt + max_new_tokens exceeds block_size; lower --max_new_tokens"
        )

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device).repeat(
        group_size, 1
    )
    was_training = model.training
    model.eval()
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        stop_ids=stop_ids,
    )
    model.train(was_training)

    completions: list[int] = []
    texts: list[str] = []
    for seq in out:
        comp = seq[len(prompt_ids) :].tolist()
        if stop_ids and stop_ids[0] in comp:
            comp = comp[: comp.index(stop_ids[0]) + 1]
        completions.append(comp)
        texts.append(tokenizer.decode(comp))
    return completions, texts


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    prompts: list[dict],
    stop_ids: list[int],
    device: torch.device,
) -> tuple[float, list[str]]:
    """Greedy accuracy and a few sample outputs."""
    model.eval()
    correct = 0
    samples = []
    for row in prompts:
        prompt_ids = tokenizer.encode(render_prompt(row["instruction"]))
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(
            idx,
            max_new_tokens=8,
            stop_ids=stop_ids,
            greedy=True,
        )
        comp = out[0, len(prompt_ids) :].tolist()
        if stop_ids and stop_ids[0] in comp:
            comp = comp[: comp.index(stop_ids[0])]
        text = tokenizer.decode(comp).strip()
        correct += reward_from_completion(text, row["answer"])
        if len(samples) < 3:
            samples.append(f"{row['instruction']} -> {text}")
    model.train()
    return correct / max(1, len(prompts)), samples


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"device: {device}")

    model, tokenizer, _ = load_checkpoint(args.init, device)
    reference, _, _ = load_checkpoint(args.init, device)
    reference.eval()
    for param in reference.parameters():
        param.requires_grad_(False)

    prompts = read_jsonl(args.data)
    if not prompts:
        raise ValueError(f"no prompts found in {args.data}")

    newline_id = tokenizer.stoi.get("\n")
    if newline_id is None:
        raise ValueError("tokenizer has no newline token; regenerate the data")
    stop_ids = [newline_id]

    eval_prompts = prompts[: min(args.eval_max, len(prompts))]
    before, _ = evaluate(model, tokenizer, eval_prompts, stop_ids, device)
    print(f"eval accuracy before RL: {before * 100:.1f}%")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01
    )

    def token_logprobs(
        net, input_ids: torch.Tensor, comp_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _ = net(input_ids)
        log_probs = F.log_softmax(logits[:, :-1], dim=-1)
        targets = input_ids[:, 1:]
        tok_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return tok_logp, comp_mask[:, 1:]

    model.train()
    total_updates = args.steps * args.inner_steps
    last_lr = args.lr
    for step in range(1, args.steps + 1):
        batch_prompts = random.sample(prompts, min(args.batch_prompts, len(prompts)))

        sequences: list[list[int]] = []
        masks: list[list[float]] = []
        advantages: list[float] = []
        rewards: list[float] = []
        log_text: list[str] = []

        for row in batch_prompts:
            completions, texts = sample_group(
                model,
                tokenizer,
                row["instruction"],
                args.group_size,
                args.max_new_tokens,
                args.temperature,
                args.top_k,
                stop_ids,
                device,
            )
            group_rewards = torch.tensor(
                [reward_from_completion(t, row["answer"]) for t in texts],
                dtype=torch.float,
                device=device,
            )
            if group_rewards.std(unbiased=False) > 1e-6:
                group_adv = (group_rewards - group_rewards.mean()) / (
                    group_rewards.std(unbiased=False) + 1e-4
                )
            else:
                group_adv = torch.zeros_like(group_rewards)

            prompt_ids = tokenizer.encode(render_prompt(row["instruction"]))
            for comp, adv, rew in zip(
                completions, group_adv.tolist(), group_rewards.tolist()
            ):
                sequences.append(prompt_ids + comp)
                masks.append([0.0] * len(prompt_ids) + [1.0] * len(comp))
                advantages.append(adv)
                rewards.append(rew)
            log_text.append(f"{row['instruction']} -> {texts[0].strip()!r}")

        max_len = max(len(seq) for seq in sequences)
        input_ids = torch.full(
            (len(sequences), max_len),
            tokenizer.unk_id,
            dtype=torch.long,
            device=device,
        )
        comp_mask = torch.zeros(
            (len(sequences), max_len), dtype=torch.float, device=device
        )
        for i, (seq, mask) in enumerate(zip(sequences, masks)):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            comp_mask[i, : len(mask)] = torch.tensor(mask, dtype=torch.float, device=device)

        adv = torch.tensor(advantages, dtype=torch.float, device=device)
        # Behavior-policy log-probabilities: pi_old before any inner update.
        with torch.no_grad():
            old_logp, _ = token_logprobs(model, input_ids, comp_mask)
            ref_logp, _ = token_logprobs(reference, input_ids, comp_mask)

        loss_sum = pg_sum = kl_sum = ratio_sum = clip_sum = 0.0
        for inner in range(1, args.inner_steps + 1):
            update_idx = (step - 1) * args.inner_steps + (inner - 1)
            lr = cosine_lr(
                update_idx,
                total_updates,
                args.lr,
                args.warmup_steps,
                args.min_lr_ratio,
            )
            last_lr = lr
            for group in optimizer.param_groups:
                group["lr"] = lr

            tok_logp, mask = token_logprobs(model, input_ids, comp_mask)
            lengths = mask.sum(dim=1).clamp(min=1.0)

            # PPO/GRPO importance-sampling ratio rho = pi_theta / pi_old.
            ratio = torch.exp(tok_logp - old_logp)
            clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
            adv_t = adv.unsqueeze(1)
            surrogate = torch.minimum(ratio * adv_t, clipped * adv_t)
            pg_term = (surrogate * mask).sum(dim=1) / lengths

            # k3 KL estimator: pi_ref/pi_theta - log(pi_ref/pi_theta) - 1.
            ref_minus_cur = ref_logp - tok_logp
            kl_tok = torch.exp(ref_minus_cur) - ref_minus_cur - 1.0
            kl_term = (kl_tok * mask).sum(dim=1) / lengths

            objective = (pg_term - args.beta * kl_term).mean()
            loss = -objective

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            with torch.no_grad():
                mt = mask.bool()
                if mt.any():
                    rm = ratio[mt]
                    ratio_mean = rm.mean().item()
                    clip_frac = (
                        ((rm < 1.0 - args.clip_eps) | (rm > 1.0 + args.clip_eps))
                        .float()
                        .mean()
                        .item()
                    )
                else:
                    ratio_mean = 0.0
                    clip_frac = 0.0
            loss_sum += loss.item()
            pg_sum += pg_term.mean().item()
            kl_sum += kl_term.mean().item()
            ratio_sum += ratio_mean
            clip_sum += clip_frac

        if step % args.log_interval == 0 or step == 1:
            inv = 1.0 / args.inner_steps
            print(
                f"step {step:4d} | lr {last_lr:.2e} | loss {loss_sum * inv:+.4f} | "
                f"pg {pg_sum * inv:+.4f} | kl {kl_sum * inv:+.4f} | "
                f"ratio {ratio_sum * inv:.3f} | clip {clip_sum * inv:.3f} | "
                f"reward {sum(rewards) / len(rewards):.2f}"
            )
            print(f"  sample: {log_text[0]}")

        if step % args.eval_interval == 0 or step == args.steps:
            accuracy, samples = evaluate(
                model, tokenizer, eval_prompts, stop_ids, device
            )
            print(f"  eval @ {step}: greedy accuracy {accuracy * 100:.1f}%")
            for sample in samples:
                print(f"    {sample}")

    after, _ = evaluate(model, tokenizer, eval_prompts, stop_ids, device)
    print(f"eval accuracy after RL: {after * 100:.1f}% (before {before * 100:.1f}%)")

    save_checkpoint(
        args.out,
        model,
        tokenizer,
        step=args.steps,
        stage="rl3",
        eval_accuracy=after,
    )
    print(f"saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()

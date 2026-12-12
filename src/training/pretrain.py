"""Stage 1: pretraining on raw text with next-token prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..core.model import GPT, GPTConfig
from ..core.tokenizer import CharTokenizer
from ..core.utils import (
    cosine_lr,
    read_tokenizer_texts,
    resolve_device,
    save_checkpoint,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/pretrain.txt")
    parser.add_argument(
        "--tokenizer_extra",
        nargs="*",
        default=["data/sft.jsonl", "data/rl_prompts.jsonl"],
        help="extra text files whose characters are added to the vocabulary",
    )
    parser.add_argument("--out", type=str, default="checkpoints/pretrain.pt")

    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--eval_iters", type=int, default=20)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"device: {device}")

    text = Path(args.data).read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_texts(
        read_tokenizer_texts(args.data, args.tokenizer_extra)
    )
    token_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"corpus: {len(text):,} chars, vocab: {tokenizer.vocab_size}")

    min_required = 2 * (args.block_size + 1)
    if len(token_ids) < min_required:
        raise ValueError(
            f"corpus is too small ({len(token_ids)} tokens); need at least {min_required}"
        )

    split = int(0.95 * len(token_ids))
    train_data = token_ids[:split]
    val_data = token_ids[split:]
    if len(val_data) < args.block_size + 1:
        train_data = token_ids
        val_data = token_ids
        print("warning: validation split too small; using the full corpus for both")

    def get_batch(split_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        data = train_data if split_name == "train" else val_data
        starts = torch.randint(
            len(data) - args.block_size, (args.batch_size,)
        )
        x = torch.stack([data[i : i + args.block_size] for i in starts])
        y = torch.stack([data[i + 1 : i + 1 + args.block_size] for i in starts])
        return x.to(device), y.to(device)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    print(f"parameters: {model.num_parameters():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01
    )

    @torch.no_grad()
    def estimate_loss() -> dict[str, float]:
        model.eval()
        result = {}
        for split_name in ("train", "val"):
            losses = torch.zeros(args.eval_iters, device=device)
            for i in range(args.eval_iters):
                x, y = get_batch(split_name)
                _, loss = model(x, y)
                losses[i] = loss
            result[split_name] = losses.mean().item()
        model.train()
        return result

    model.train()
    for step in range(1, args.max_steps + 1):
        lr = cosine_lr(
            step - 1,
            args.max_steps,
            args.lr,
            args.warmup_steps,
            args.min_lr_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch("train")
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step % args.log_interval == 0 or step == 1:
            print(f"step {step:5d} | lr {lr:.2e} | train loss {loss.item():.4f}")

        if step % args.eval_interval == 0 or step == args.max_steps:
            stats = estimate_loss()
            print(
                f"  eval @ {step}: train {stats['train']:.4f} | "
                f"val {stats['val']:.4f}"
            )

    save_checkpoint(
        args.out,
        model,
        tokenizer,
        step=args.max_steps,
        stage="pretrain",
    )
    print(f"saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()

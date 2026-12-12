"""Generate with a trained checkpoint.

Examples:
    python -m src.inference.sample --ckpt checkpoints/rl.pt --prompt "计算：3 + 5 ="
    python -m src.inference.sample --ckpt checkpoints/rl.pt   # interactive
    python -m src.inference.sample --ckpt checkpoints/pretrain.pt --raw --prompt "3 + 5 ="
"""

from __future__ import annotations

import argparse

import torch

from ..core.utils import load_checkpoint, resolve_device
from ..datasets.dataset import render_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/rl.pt")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument(
        "--raw",
        action="store_true",
        help="use the prompt verbatim instead of the instruction template",
    )
    parser.add_argument("--max_new_tokens", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


@torch.no_grad()
def generate(model, tokenizer, text: str, args, device) -> str:
    ids = tokenizer.encode(text)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    newline_id = tokenizer.stoi.get("\n")
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        stop_ids=[newline_id] if newline_id is not None else None,
        greedy=args.greedy,
    )
    completion = out[0, len(ids) :].tolist()
    return tokenizer.decode(completion).strip()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, tokenizer, _ = load_checkpoint(args.ckpt, device)
    model.eval()

    def answer(user_input: str) -> str:
        text = user_input if args.raw else render_prompt(user_input)
        return generate(model, tokenizer, text, args, device)

    if args.prompt is not None:
        print(answer(args.prompt))
        return

    print("输入指令，空行退出。")
    while True:
        user_input = input("> ").strip()
        if not user_input:
            break
        print(answer(user_input))


if __name__ == "__main__":
    main()

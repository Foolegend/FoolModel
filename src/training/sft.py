"""Stage 2: supervised fine-tuning (SFT) on instruction -> response pairs.

The loss is computed only on response tokens; prompt tokens have label -100.
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from ..core.utils import (
    cosine_lr,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    set_seed,
)
from ..datasets.dataset import SFTDataset, make_sft_collate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=str, default="checkpoints/pretrain.pt")
    parser.add_argument("--data", type=str, default="data/sft.jsonl")
    parser.add_argument("--out", type=str, default="checkpoints/sft.pt")

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"device: {device}")

    model, tokenizer, _ = load_checkpoint(args.init, device)
    dataset = SFTDataset(args.data, tokenizer, model.config.block_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=make_sft_collate(pad_id=tokenizer.unk_id),
    )
    total_steps = args.epochs * len(loader)
    print(
        f"sft samples: {len(dataset)} | batches/epoch: {len(loader)} | "
        f"total steps: {total_steps}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01
    )

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in loader:
            global_step += 1
            lr = cosine_lr(
                global_step - 1,
                total_steps,
                args.lr,
                args.warmup_steps,
                args.min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            _, loss = model(input_ids, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            epoch_loss += loss.item()
            if global_step % args.log_interval == 0:
                print(
                    f"epoch {epoch:2d} | step {global_step:4d} | "
                    f"lr {lr:.2e} | loss {loss.item():.4f}"
                )

        avg_loss = epoch_loss / len(loader)
        print(f"epoch {epoch:2d} finished | avg loss {avg_loss:.4f}")

    save_checkpoint(
        args.out,
        model,
        tokenizer,
        step=global_step,
        stage="sft",
    )
    print(f"saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()

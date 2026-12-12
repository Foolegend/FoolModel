from __future__ import annotations

import math
import os
import random
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import CharTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(
    path: str | Path,
    model: GPT,
    tokenizer: CharTokenizer,
    step: int,
    **extra,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": model.config.to_dict(),
            "tokenizer": tokenizer.itos,
            "step": step,
            **extra,
        },
        path,
    )


def load_checkpoint(
    path: str | Path, device: torch.device
) -> tuple[GPT, CharTokenizer, dict]:
    ckpt = torch.load(path, map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    tokenizer = CharTokenizer(ckpt["tokenizer"])
    return model, tokenizer, ckpt


def cosine_lr(
    step: int,
    max_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return base_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * coeff)


def read_tokenizer_texts(primary: str, extras: list[str]) -> list[str]:
    """Read the pretraining corpus plus optional extra files so that the
    character vocabulary covers every later stage."""
    texts = [Path(primary).read_text(encoding="utf-8")]
    for extra in extras:
        path = Path(extra)
        if path.exists():
            texts.append(path.read_text(encoding="utf-8"))
    return texts


def ensure_parent(path: str | Path) -> None:
    os.makedirs(Path(path).parent, exist_ok=True)

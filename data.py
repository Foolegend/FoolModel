"""Prompt formatting, SFT dataset, and batching helpers."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

PROMPT_TEMPLATE = "### 指令：\n{instruction}\n### 回答：\n"


def render_prompt(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(instruction=instruction.strip())


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class SFTDataset(Dataset):
    """Each item is prompt + response.

    Labels follow the standard shifted convention (labels[t] is the token that
    logits[t] should predict, i.e. input_ids[t + 1]).  Prompt positions get
    -100 so the loss is computed on the response only.
    """

    def __init__(self, path: str | Path, tokenizer, block_size: int):
        self.items: list[dict[str, torch.Tensor]] = []
        self.block_size = block_size

        for row in read_jsonl(path):
            instruction = row["instruction"]
            if row.get("input"):
                instruction = f"{instruction}\n{row['input']}"
            prompt = render_prompt(instruction)
            response = row["response"]
            if not response.endswith("\n"):
                response += "\n"

            prompt_ids = tokenizer.encode(prompt)
            response_ids = tokenizer.encode(response)

            # Truncate to block_size while keeping the response intact.
            if len(response_ids) > block_size:
                response_ids = response_ids[:block_size]
            keep_prompt = block_size - len(response_ids)
            if keep_prompt <= 0:
                prompt_ids = []
            elif len(prompt_ids) > keep_prompt:
                prompt_ids = prompt_ids[-keep_prompt:]

            input_ids = prompt_ids + response_ids
            # GPT.forward uses the "already shifted" convention: labels[t] is
            # the token that logits[t] should predict, i.e. input_ids[t + 1].
            # This is what prevents the model from trivially copying the token
            # at the current position.  Only response tokens are supervised.
            labels = [-100] * len(input_ids)
            for pos in range(len(prompt_ids), len(input_ids)):
                if pos > 0:
                    labels[pos - 1] = input_ids[pos]

            self.items.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

        if not self.items:
            raise ValueError(f"no samples found in {path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def make_sft_collate(pad_id: int):
    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            n = item["input_ids"].size(0)
            input_ids[i, :n] = item["input_ids"]
            labels[i, :n] = item["labels"]
        return {"input_ids": input_ids, "labels": labels}

    return collate

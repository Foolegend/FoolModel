"""Generate the toy datasets used by the three training stages.

The task is single-digit addition.  It is deliberately simple so that the
whole pipeline can run on a laptop CPU and the RL reward is verifiable
(exact-match on the integer answer).

Replace `data/pretrain.txt`, `data/sft.jsonl`, and `data/rl_prompts.jsonl`
with real corpora when you want to train a useful model.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

PROSE = """\
Transformer 是一种基于自注意力机制的神经网络架构。它把输入序列映射为词向量，然后通过多层注意力与前馈网络逐步提取上下文信息。与循环神经网络不同，Transformer 可以并行处理整个序列，因此在训练效率上具有明显优势。

语言模型的预训练目标是预测下一个字符或词。模型阅读大量文本，不断调整参数，使正确下一个字符的概率变大。随着训练进行，模型逐渐学会词序、语法和常识之间的统计规律。The pipeline is: pretrain -> SFT -> RL.

预训练结束后，模型只是一个续写器，还不擅长听从指令。监督微调使用“指令—回答”数据，只在回答部分计算损失，让模型学会按要求的格式作答。强化学习则进一步利用可验证的奖励信号，提高回答正确的概率。

本示例使用一个很小的字符级 Transformer。数据是自动生成的加法题，因此奖励可以直接由答案是否正确得到。对于真实任务，可以把语料替换成更大的文本，把奖励替换成数学判题、代码测试或人类偏好模型。
"""

ARITHMETIC_TEMPLATES = [
    "计算：{a} + {b} =",
    "请计算 {a} + {b}。",
    "{a} 加 {b} 等于多少？",
    "What is {a} + {b}?",
    "{a} + {b} = ?",
    "求 {a} 与 {b} 的和。",
]

GENERAL_QA = [
    ("中国的首都是哪里？", "北京。"),
    ("一周有几天？", "7天。"),
    ("一年有几个月？", "12个月。"),
    ("水的化学式是什么？", "H2O。"),
    ("地球上最大的洋是哪个？", "太平洋。"),
    ("2的平方是多少？", "4。"),
    ("3的平方是多少？", "9。"),
    ("1千米等于多少米？", "1000米。"),
    ("1小时等于多少分钟？", "60分钟。"),
    ("1分钟等于多少秒？", "60秒。"),
    ("太阳从哪个方向升起？", "东方。"),
    ("中国的国庆节是哪一天？", "10月1日。"),
    ("平年一年有多少天？", "365天。"),
    ("光在真空中的速度大约是多少？", "每秒约30万公里。"),
    ("人类用什么器官呼吸？", "肺。"),
]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--pretrain_repeats",
        type=int,
        default=30,
        help="how many times each addition fact appears in the pretraining corpus",
    )
    parser.add_argument(
        "--sft_per_pair",
        type=int,
        default=2,
        help="number of instruction formulations per addition pair for SFT",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = [(a, b) for a in range(10) for b in range(10)]

    # ---- pretraining corpus: raw text, next-token prediction ----
    lines = []
    for _ in range(args.pretrain_repeats):
        shuffled = pairs[:]
        rng.shuffle(shuffled)
        lines.extend(f"{a} + {b} = {a + b}" for a, b in shuffled)
    pretrain_text = PROSE + "\n\n加法练习：\n" + "\n".join(lines) + "\n"
    (out_dir / "pretrain.txt").write_text(pretrain_text, encoding="utf-8")

    # ---- SFT data: instruction -> response ----
    sft_rows: list[dict] = []
    for a, b in pairs:
        templates = rng.sample(ARITHMETIC_TEMPLATES, k=min(args.sft_per_pair, len(ARITHMETIC_TEMPLATES)))
        for template in templates:
            sft_rows.append(
                {
                    "instruction": template.format(a=a, b=b),
                    "response": str(a + b),
                }
            )
    for question, answer in GENERAL_QA:
        sft_rows.append({"instruction": question, "response": answer})
    rng.shuffle(sft_rows)
    write_jsonl(out_dir / "sft.jsonl", sft_rows)

    # ---- RL prompts: the reward function checks the final integer ----
    rl_rows: list[dict] = []
    for a, b in pairs:
        template = rng.choice(ARITHMETIC_TEMPLATES)
        rl_rows.append(
            {
                "instruction": template.format(a=a, b=b),
                "answer": str(a + b),
            }
        )
    rng.shuffle(rl_rows)
    write_jsonl(out_dir / "rl_prompts.jsonl", rl_rows)

    print(f"wrote {out_dir / 'pretrain.txt'} ({len(pretrain_text)} chars)")
    print(f"wrote {out_dir / 'sft.jsonl'} ({len(sft_rows)} samples)")
    print(f"wrote {out_dir / 'rl_prompts.jsonl'} ({len(rl_rows)} prompts)")


if __name__ == "__main__":
    main()

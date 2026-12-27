# 从零训练一个 Transformer：预训练 → SFT → 强化学习

这是一个**完全自包含、可在 CPU 上跑通**的最小 Transformer 训练示例。模型、分词器、训练循环全部手写，只依赖 PyTorch。

三个阶段共用同一个 GPT 风格的 decoder-only Transformer：

| 阶段 | 脚本 | 数据 | 目标 |
|---|---|---|---|
| 1. 预训练 | `src.training.pretrain` | `data/pretrain.txt` 原始文本 | 下一个字符预测，学习语言/算术规律 |
| 2. 监督微调 (SFT) | `src.training.sft` | `data/sft.jsonl` 指令-回答 | 学会按“指令模板”作答，只在回答上算 loss |
| 3. 强化学习 (GRPO) | `src.training.grpo` | `data/rl_prompts.jsonl` | 用可验证奖励提高答对率，同时用 KL 约束靠近 SFT 模型 |
| 3b. GRPO 变体 | `src.training.grpo_klfix` / `grpo_original` | `data/rl_prompts.jsonl` | `grpo_klfix` 修正 KL 梯度；`grpo_original` 按原始 GRPO 论文实现（ratio clipping + k3 KL + 多步内层更新） |

为了能在笔记本上验证整条链路，示例任务是**一位数加法**：数据由 `src.datasets.make_data` 自动生成，奖励直接判断回答的最后一个整数是否等于正确答案。真实任务只需替换数据和奖励函数。

---

## 1. 环境

推荐使用项目内虚拟环境，避免和系统/conda 环境混用。

Windows PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

之后的命令用 `.venv\Scripts\python.exe`（Windows）或 `.venv/bin/python`（macOS/Linux），也可以先激活虚拟环境。

需要 Python 3.10+、PyTorch 2.1+。脚本会自动选择 CUDA / MPS / CPU，也可以显式指定 `--device cpu`。

## 2. 生成数据

```bash
python -m src.datasets.make_data
```

生成：

- `data/pretrain.txt`：说明文字 + 3000 条 `a + b = c` 形式的原始文本（约 32K 字符）
- `data/sft.jsonl`：215 条指令-回答样本（200 条加法 + 15 条常识问答）
- `data/rl_prompts.jsonl`：100 条加法指令及标准答案

## 3. 预训练

```bash
python -m src.training.pretrain \
  --data data/pretrain.txt \
  --out checkpoints/pretrain.pt \
  --block_size 128 --n_layer 4 --n_head 4 --n_embd 128 \
  --batch_size 32 --max_steps 1500 --lr 3e-3
```

输出示例：

```
device: cpu
corpus: 31,796 chars, vocab: 296
parameters: 825,472
step     1 | lr 3.00e-05 | train loss 5.7651
step   250 | lr 2.93e-03 | train loss 0.6986
...
  eval @  1500: train 0.4571 | val 0.4673
saved checkpoint to checkpoints/pretrain.pt
```

CPU 上完整跑完约 3.5 分钟。

预训练 checkpoint 里同时保存了模型权重、模型配置和字符表，后续阶段不需要再传模型超参数。

**快速冒烟测试**（几分钟内跑完）：

```bash
python -m src.training.pretrain --max_steps 400 --eval_interval 200
```

## 4. 监督微调（SFT）

```bash
python -m src.training.sft \
  --init checkpoints/pretrain.pt \
  --data data/sft.jsonl \
  --out checkpoints/sft.pt \
  --epochs 40 --batch_size 16 --lr 5e-4
```

关键点：`src/datasets/dataset.py` 把 prompt 位置的 label 设为 `-100`（并且按“预测下一个 token”的约定把回答 label 左移一位），`CrossEntropyLoss(ignore_index=-100)` 会自动忽略这些位置，因此**只在回答 token 上计算损失**。如果忘记左移，模型会直接复制当前位置的 token，生成结果会退化。

40 个 epoch 在 CPU 上约 10 秒，最终平均 loss 约 0.07。此时模型已经能正确回答 SFT 中见过的指令，但 RL 提示集里还有一些 SFT 未见过的“数字 + 句式”组合。

SFT 后直接测试：

```bash
python -m src.inference.sample --ckpt checkpoints/sft.pt --prompt "计算：3 + 5 =" --greedy
```

## 5. 强化学习（GRPO）

```bash
python -m src.training.grpo \
  --init checkpoints/sft.pt \
  --data data/rl_prompts.jsonl \
  --out checkpoints/rl.pt \
  --steps 600 --batch_prompts 8 --group_size 4 \
  --lr 5e-5 --beta 0.02
```

每一步：

1. 取 8 条指令，每条用当前策略采样 4 个回答（共 32 个序列）；
2. 奖励函数解析回答中的最后一个整数，与标准答案完全一致得 1 分，否则 0 分；
3. 对每条指令的 4 个奖励做组内标准化，得到优势
   `A_i = (r_i - mean(r)) / (std(r) + 1e-4)`（组均值即 baseline，无需 critic）；
4. 损失为
   `loss = -mean(A_i * log π(y_i|x)) + β * mean(KL(π || π_ref))`，
   其中 `π_ref` 是冻结的 SFT 模型；
5. 反向传播更新策略。

训练前后会自动用贪心解码在 100 条指令上评测答对率（这 100 条就是 RL 的训练分布，因此衡量的是策略在该分布上的拟合程度）：

```
eval accuracy before RL: 56.0%
step   20 | lr ... | reward 0.72
  eval @ 200: greedy accuracy 73.0%
...
  eval @ 600: greedy accuracy 84.0%
eval accuracy after RL: 84.0% (before 56.0%)
saved checkpoint to checkpoints/rl.pt
```

CPU 上 600 步约 1 分钟。整条流水线（预训练 + SFT + RL）约 5 分钟。

> 因为这是单步策略梯度（数据总是由当前策略生成的，重要性采样比值恒为 1），所以没有实现 PPO 的 ratio clipping。多步内层更新时再引入 clipping，就得到完整的 PPO-style GRPO。

### grpo_klfix（原 rl2）：修正 KL 梯度加权的 GRPO

`src/training/grpo_klfix.py` 与 `grpo.py` 其他部分完全相同，唯一区别是 KL 项的计算方式：

- `grpo.py` 把 k1 差值 `mean(log π_θ - log π_ref)` 直接加进 loss；对 θ 求导得到的是 `β·∇log π_θ`，在 on-policy 采样下期望为 0，KL 项几乎不产生约束（细节见 `doc/grpo_math.md` 5.3 节）。
- `grpo_klfix.py` 先对 log 比值做停止梯度（`.detach()`），再乘 `log π_θ`：

  ```python
  log_ratio = (tok_logp - ref_logp).detach()
  kl_loss = (log_ratio * tok_logp * mask).sum(dim=1) / lengths
  loss = pg_loss + args.beta * kl_loss.mean()
  ```

  这样梯度变成 `log(π_θ/π_ref) · ∇log π_θ`，KL 惩罚才真正生效。日志同时打印 `kl`（k1 数值估计）和 `klg`（加权后的 KL loss 项）。

用法：

```bash
python -m src.training.grpo_klfix \
  --init checkpoints/sft.pt \
  --data data/rl_prompts.jsonl \
  --out checkpoints/rl2.pt \
  --steps 600 --batch_prompts 8 --group_size 4 \
  --lr 5e-5 --beta 0.02
```

CPU 上 600 步约 1 分钟，实测贪心准确率同样从 56.0% 提升到 84.0%。

### grpo_original（原 rl3）：按原始 GRPO 论文实现的版本

`src/training/grpo_original.py` 按 DeepSeekMath GRPO 的核心要素实现：

- 每个外层 step 先从当前策略 $\pi_{\text{old}}$ 为每个 prompt 采 $G$ 个回答；
- 对同一批数据做 `--inner_steps`（默认 4，即论文里的 $\mu$）次梯度更新；后续内层更新时 $\pi_\theta$ 已改变，因此使用逐 token 重要性采样比值 $\rho=\pi_\theta/\pi_{\text{old}}$，并用 `--clip_eps`（默认 0.2）做 PPO 风格 clipping：
  `min(ρ·A, clip(ρ, 1-eps, 1+eps)·A)`；
- 优势仍是组内相对优势 `(r - mean(r)) / std(r)`，整条回答共享；
- KL 惩罚使用原始 GRPO 的逐 token k3 估计量 `π_ref/π_θ - log(π_ref/π_θ) - 1`，并按每条回答长度做 `1/|o_i|` 归一化；
- 日志额外打印平均 `ratio` 和 `clip` 比例，便于观察当前策略离旧策略有多远。

用法：

```bash
python -m src.training.grpo_original \
  --init checkpoints/sft.pt \
  --data data/rl_prompts.jsonl \
  --out checkpoints/rl3.pt \
  --steps 600 --inner_steps 4 --batch_prompts 8 --group_size 4 \
  --lr 5e-5 --beta 0.02 --clip_eps 0.2
```

默认 `--steps 600 --inner_steps 4` 等价于 2400 次优化器更新；CPU 上比 `grpo.py` 慢约 4 倍。设 `--inner_steps 1` 时退化为单步 on-policy（但仍保留 ratio/clip 结构）。

`inner_steps` 对应原始 GRPO 里的 $\mu$：每采样一批数据后，对同一批数据连续做多少次梯度更新。`inner_steps=1` 就是普通单步 on-policy；大于 1 时，第一次更新后参数已变化，需要重要性采样比值 $\rho=\pi_\theta/\pi_{\text{old}}$ 和 clipping 来修正。上述设置下实测贪心准确率 56% → 89%。

## 6. 推理

```bash
# 单条指令
python -m src.inference.sample --ckpt checkpoints/rl.pt --prompt "计算：7 + 8 ="

# 交互式
python -m src.inference.sample --ckpt checkpoints/rl.pt

# 预训练模型是续写器，不套指令模板
python -m src.inference.sample --ckpt checkpoints/pretrain.pt --raw --prompt "3 + 5 ="
```

## 代码结构

```
src/
├── core/
│   ├── model.py        # GPT 架构、因果注意力、生成（采样/贪心/停用词）
│   ├── tokenizer.py    # 字符级分词器，未知字符映射为 <unk>
│   └── utils.py        # checkpoint、学习率调度、设备、随机种子
├── datasets/
│   ├── dataset.py      # 指令模板、SFT Dataset、padding collate
│   └── make_data.py    # 生成玩具数据
├── training/
│   ├── pretrain.py     # 阶段 1：预训练
│   ├── sft.py          # 阶段 2：SFT
│   ├── grpo.py          # 阶段 3：简化 GRPO
│   ├── grpo_klfix.py    # 阶段 3b：修正 KL 梯度加权的 GRPO
│   └── grpo_original.py # 阶段 3c：原始 GRPO（ratio clipping + k3 KL + 多步内层更新）
└── inference/
    └── sample.py       # 推理
data/                   # 运行时生成的数据
checkpoints/            # 运行时生成的模型权重
```

所有命令都在仓库根目录执行（`python -m` 需要能在当前目录找到 `src` 包）。

### 模型细节

- Pre-LayerNorm decoder block：`x = x + Attn(LN(x)); x = x + MLP(LN(x))`
- 多头因果自注意力使用 `F.scaled_dot_product_attention(is_causal=True)`
- 输入 embedding 与输出投影共享权重
- 残差投影使用 `0.02 / sqrt(2 * n_layer)` 初始化
- 参数规模由 `--n_layer/--n_head/--n_embd/--block_size` 控制

## 换成真实任务

这个示例证明了训练管线是通的，但**字符级小模型 + 玩具数据不具备通用能力**。要训练真正有用的模型：

1. **预训练数据**：换成 TinyStories、中文维基、OpenWebText 等大规模文本（几十 MB 起步，效果随数据量增长）。
2. **分词器**：字符级换成 BPE（如 `tokenizers` 库训练 8K–32K 词表），否则序列会非常长。
3. **模型规模**：GPU 上把 `n_layer/n_head/n_embd` 提到 12/12/768 或更大，并加入混合精度、梯度累积。
4. **SFT 数据**：换成 Alpaca、Firefly 等指令数据，保持“prompt 不算 loss”的做法。
5. **奖励函数**：把 `src/training/grpo.py` 里的整数匹配替换成数学判题（GSM8K）、单元测试（代码）、或奖励模型打分（人类偏好）。
6. **RL 算法**：真实场景通常需要 PPO 的 ratio clipping、多轮内层更新、batch 级优势归一化和参考模型 KL 控制器。

## 常见问题

**Q: 为什么 SFT 后模型只会输出数字，不会说完整句子？**
A: 示例的 SFT 回答全是整数。换真实数据即可。

**Q: 所有奖励都一样时怎么办？**
A: 组内方差为 0 时优势为 0，此时只有 KL 项产生梯度，策略不会偏离参考模型。可以增大 `--group_size`、提高采样温度，或等策略产生对错混合。

**Q: CPU 太慢？**
A: 先跑冒烟测试：`python -m src.training.pretrain --max_steps 400`、`python -m src.training.sft --epochs 3`、`python -m src.training.grpo --steps 30`。有 GPU 时脚本会自动使用。

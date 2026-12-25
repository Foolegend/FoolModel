# GRPO 数学原理（对应 `src/training/rl.py`）

这段代码实现的是简化版 GRPO（Group Relative Policy Optimization）。数学核心可以用四个公式说清楚。

## 1. 优化目标

$$\max_\theta \; \mathbb{E}_{x\sim \mathcal{D},\, y\sim \pi_\theta(\cdot|x)}\big[\,r(x,y)\,\big] \;-\; \beta\,\mathrm{KL}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)$$

- $r(x,y)$：可验证奖励，即答案是否正确（`reward_from_completion`，`rl.py:60`）
- $\pi_{\text{ref}}$：冻结的 SFT 参考模型（`rl.py:154-157`）
- $\beta$：KL 权重 `--beta`（`rl.py:48`）

## 2. 组内相对优势（GRPO 的核心）

对每个 prompt 采样 $G$ 个回答，奖励 $r_1,\dots,r_G$，把组均值当作 baseline，用组内标准差归一化（`rl.py:217-227`）：

$$A_i = \frac{r_i - \bar r}{\sigma_r + \epsilon}$$

这样不需要 value network（PPO 的 critic），用组内比较替代。若整组奖励方差为 0（全对或全错），优势直接置 0，避免无意义梯度（`rl.py:226-227`）。

## 3. 策略梯度（REINFORCE）

$$\nabla_\theta J \approx \mathbb{E}\Big[\, A_i \sum_{t} \nabla_\theta \log \pi_\theta(y_{i,t} \mid x, y_{i,<t}) \,\Big]$$

对应代码（`rl.py:254-259`）：

```python
seq_logp = (tok_logp * mask).sum(dim=1)
pg_loss = -(adv * seq_logp).mean()
```

- `mask` 把 prompt token 的权重设为 0，只对 completion 求对数概率（`rl.py:234, 246-251`）
- 每个回答的 advantage 乘到它整段 token logprob 之和上

注意：因为数据由**当前**策略生成，且每组 batch 只做**一步**梯度更新，PPO 的重要性采样比值恒为 1，所以不需要 ratio 或 clipping——这是注释里说的简化 GRPO（`rl.py:9-11`）。

## 4. KL 惩罚（逐 token 估计）

$$\widehat{\mathrm{KL}} = \frac{1}{L}\sum_{t=1}^{L}\big(\log \pi_\theta(y_t) - \log \pi_{\text{ref}}(y_t)\big)$$

对应 `rl.py:261-263`：

```python
lengths = mask.sum(dim=1).clamp(min=1.0)
kl = ((tok_logp - ref_logp) * mask).sum(dim=1) / lengths
loss = pg_loss + args.beta * kl.mean()
```

这是 KL 的无偏估计（k1 估计量），逐样本对长度归一化后取 batch 均值。

## 训练信号总结

| 组件 | 作用 |
|------|------|
| 组内标准化优势 | 去掉 baseline，方差归一 |
| `-adv * seq_logp` | 提高高奖励、降低低奖励的生成概率 |
| `β * KL` | 拉住策略别偏离 SFT 模型太远 |
| temperature/top_k 采样 | 探索多样性（`rl.py:95-101`） |
| greedy 评测 | 监控确定性准确率 |

一句话：**用组内相对奖励作为优势，做序列级 REINFORCE，并用对数概率差近似 KL 约束**，本质上是"带 KL 正则的策略梯度 + 无需 critic 的组内 baseline 估计"。

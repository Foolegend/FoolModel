# GRPO 数学推导（详细版）

> **代码仓库**：[Foolegend/FoolModel](https://github.com/Foolegend/FoolModel)
> （`release-foolmode-v1` 分支：https://github.com/Foolegend/FoolModel/tree/release-foolmode-v1 ）
>
> **对应源码**：`src/training/rl.py`（**简化版 GRPO**：单步 on-policy、无 PPO clip，
> KL 项用 k1 差值直接入 loss）、`src/training/rl2.py`（按 5.3 节修正 KL 梯度加权的版本），
> 以及 `src/datasets/dataset.py`、`src/core/model.py` 等。
> 本文中所有 `rl.py:行号`、`rl2.py` 等代码引用均基于该仓库的 `release-foolmode-v1` 分支。
>
> 内容：从 KL 正则化 RL 目标出发，逐步推导策略梯度、组内相对优势、GRPO/PPO 代理目标
> 以及 KL 惩罚的估计方式。

---

## 0. 符号约定

| 符号 | 含义 |
|------|------|
| $x$ | prompt（指令），来自数据集 $\mathcal{D}$ |
| $y=(y_1,\dots,y_L)$ | completion（回答），$y_t\in V$ 是第 $t$ 个 token |
| $\pi_\theta(y\mid x)=\prod_{t=1}^{L}\pi_\theta(y_t\mid x,y_{<t})$ | 自回归策略 |
| $\pi_{\text{ref}}$ | 冻结的 SFT 参考模型 |
| $r(x,y)\in\{0,1\}$ | 可验证奖励（答案是否正确） |
| $\beta>0$ | KL 惩罚系数（`--beta`） |
| $G$ | 每个 prompt 的采样组大小（`--group_size`，同一 prompt 采几个回答） |
| $N$ | 一个 batch 里的总回答数：`batch_prompts × group_size`（$N = \text{batch\_prompts}\times G$） |
| $L_i$ | 第 $i$ 个 completion 的 token 数 |
| $m_t\in\{0,1\}$ | completion mask：prompt 位置为 0，completion 位置为 1 |
| $A_i$ | 第 $i$ 个回答的组内相对优势 |
| $\propto$ | 正比于：$a\propto b$ 表示 $a=c\,b$，其中 $c$ 是与 $y$ 无关的常数（通常被归一化消掉） |

---

## 1. 优化目标

先给出本章要研究的目标函数（GRPO / KL 正则化 RL 的目标）：

$$
J(\theta)
= \mathbb{E}_{x\sim\mathcal{D}}
\left[
\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]
-\beta\,\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)
\right]
$$

各符号含义：

- $x\sim\mathcal{D}$：从训练 prompt 数据集 $\mathcal{D}$ 中取一个指令；
- $y\sim\pi_\theta(\cdot\mid x)$：由当前策略（正在训练的模型）采样的回答（completion）；
- $r(x,y)\in\{0,1\}$：可验证奖励，本代码里是"回答最后一个整数是否等于标准答案"（答对 = 1，答错 = 0）；
- $\pi_\theta$：正在优化的策略，初始化自 SFT checkpoint；
- $\pi_{\text{ref}}$：冻结的 SFT 参考模型（不更新）；
- $\beta>0$：KL 惩罚系数（代码 `--beta`，默认 0.02）；
- $\mathrm{KL}(\pi_\theta(\cdot\mid x)\|\pi_{\text{ref}}(\cdot\mid x))$：每个 prompt 上当前策略与参考模型的 KL 散度，再对 prompt 取平均。

目标由两项组成：

1. **奖励项** $\mathbb{E}_{y\sim\pi_\theta}[r(x,y)]$：希望策略回答得对、期望正确率高；
2. **KL 惩罚项** $-\beta\,\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$：希望新策略别偏离 SFT 参考模型太远。

$\beta$ 控制二者的权衡。下面的内容先解释为什么需要这个 KL 项（1.1），
再从"带 KL 约束的奖励最大化"推导出这个目标（1.2），最后分析它的最优解和含义。

### 1.1 为什么不能直接最大化奖励

最朴素的目标是

$$
J_0(\theta)=\mathbb{E}_{x\sim\mathcal{D}}\,
\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]
$$

这里两层 $\mathbb{E}$ 是**嵌套的两次求平均**（不是两个数相乘）：

- 外层 $\mathbb{E}_{x\sim\mathcal{D}}$：先从数据集 $\mathcal{D}$ 里取一个 prompt $x$（在数据集上平均）；
- 内层 $\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}$：给定这个 $x$ 后，再按当前策略
  $\pi_\theta(\cdot\mid x)$ 采样回答 $y$，对回答求平均。

之所以要分两层写，是因为**内层抽样的分布依赖外层抽到的 $x$**，不能写成两个独立期望的乘积。
它们等价于对联合分布
$p_\theta(x,y)=\mathcal{D}(x)\,\pi_\theta(y\mid x)$ 求一次期望：

$$
J_0(\theta)
=\mathbb{E}_{(x,y)\sim p_\theta}[r(x,y)]
=\frac{1}{|\mathcal{D}|}\sum_{x\in\mathcal{D}}\sum_y\pi_\theta(y\mid x)\,r(x,y)
$$

展开看就是：对数据集里的每个 prompt $x$，把当前策略给所有可能回答的概率乘上奖励再求和，
最后对 prompt 取平均。只有 $x$ 的分布是固定的、$y$ 的分布随 $\theta$ 变化（内层），
所以梯度只作用在内层 $\pi_\theta$ 上。

直接优化它会出问题：

1. **奖励稀疏且不可导**：这里 $r\in\{0,1\}$ 只在整条序列结束时给出，
   无法对 token 直接求导，只能用采样估计策略梯度，方差较大。
2. **reward hacking / 分布坍塌**：只要某个退化回答（重复、模板、乱码等）
   能拿到高分，无约束的优化就会把概率质量推到那里，流畅度、格式和指令
   遵循能力都会崩坏。
3. **遗忘参考能力**：参数离开 SFT 区域后，模型会忘掉 SFT/预训练学到的
   通用语言能力，在训练分布之外的 prompt 上泛化变差。

$\pi_{\text{ref}}$ 是 SFT 模型，代表"合理回答的先验分布"。
因此我们要解的其实是：**在提高奖励的同时，让新策略不要离 $\pi_{\text{ref}}$ 太远**。

### 1.2 从约束优化到拉格朗日惩罚

把"不要离参考模型太远"写成一个约束：

$$
\max_\theta\;
\mathbb{E}_{x\sim\mathcal{D}}\,
\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]
\qquad
\text{s.t.}\qquad
\mathbb{E}_{x\sim\mathcal{D}}\,
\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)
\le \delta
$$

引入拉格朗日乘子 $\lambda\ge 0$：

$$
\mathcal{L}(\theta,\lambda)
=
\mathbb{E}_x\Big[\mathbb{E}_{\pi_\theta}[r]\Big]
-\lambda\Big(\mathbb{E}_x\big[\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})\big]-\delta\Big)
$$

给定 $\lambda$，关于 $\theta$ 最大化 $\mathcal{L}$ 等价于最大化

$$
\mathbb{E}_x\Big[\mathbb{E}_{\pi_\theta}[r]
-\lambda\,\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})\Big]+\lambda\delta
$$

常数 $\lambda\delta$ 不影响 $\theta$ 的最优解。令 $\beta=\lambda$，就得到

$$
J(\theta)
= \mathbb{E}_{x\sim\mathcal{D}}
\left[
\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]
-\beta\,\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)
\right]
$$

> **原句（简版）**：如果把 $\pi(\cdot\mid x)$ 直接看作自由变量，该问题关于 $\pi$ 是凹的、
> 约束是凸的，满足 Slater 条件时强对偶成立：对每个约束上界 $\delta$，都存在 $\beta\ge0$
> 使上述拉格朗日问题的解恰好取到该约束。所以惩罚形式不是随意近似，而是对偶问题。
> 对参数化 $\pi_\theta$ 而言问题变成非凸，这是标准近似。

下面逐项解释上面这句话：

先把变量换成固定 $x$ 下自由的概率分布 $\pi(\cdot\mid x)$（暂时不管它是不是神经网络）：

$$
\max_\pi\ \mathbb{E}_\pi[r]
\qquad\text{s.t.}\qquad
\mathrm{KL}(\pi\|\pi_{\text{ref}})\le\delta,\quad
\sum_y\pi(y)=1
$$

**凸性**：把 $\pi$ 看成一个向量 $\{\pi(y)\}_y$。

- 目标是 $\mathbb{E}_\pi[r]=\sum_y\pi(y)r(x,y)$，关于 $\pi$ 是**线性**的（线性函数既凹又凸）；
- $\mathrm{KL}(\pi\|\pi_{\text{ref}})=\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}$
  关于 $\pi$ 是**凸**的，所以可行集合 $\{\pi:\mathrm{KL}\le\delta\}$ 是凸集；
- 归一化约束 $\sum_y\pi(y)=1$ 也是线性的。

所以这是一个"**凹目标 + 凸约束**"的凸优化问题。

**Slater 条件**：存在一个严格满足不等式约束的可行点，即某个 $\pi$ 使
$\mathrm{KL}(\pi\|\pi_{\text{ref}})<\delta$。当 $\delta>0$ 时取 $\pi=\pi_{\text{ref}}$
就有 KL $=0<\delta$，所以满足。

**原问题、对偶问题、弱对偶、强对偶**（一般形式）：

把带约束问题写成

$$
\text{原问题：}\quad p^*=\max_x f(x)\quad \text{s.t.}\quad g(x)\le0
$$

（这里 $x$ 就是 $\pi$，$f(\pi)=\mathbb{E}_\pi[r]$，
$g(\pi)=\mathrm{KL}(\pi\|\pi_{\text{ref}})-\delta$。）
引入乘子 $\beta\ge0$，定义拉格朗日函数
$\mathcal{L}(x,\beta)=f(x)-\beta g(x)$ 和对偶函数

$$
d(\beta)=\max_x \mathcal{L}(x,\beta),
\qquad
d^*=\min_{\beta\ge0} d(\beta)
$$

- **弱对偶（永远成立）**：对任意可行 $x$（即 $g(x)\le0$）和任意 $\beta\ge0$，
  $$\mathcal{L}(x,\beta)=f(x)-\beta g(x)\ge f(x)$$
  所以 $d(\beta)\ge p^*$，进而 $d^*\ge p^*$。
  对偶最优值永远是原问题最优值的**上界**；差值 $d^*-p^*\ge0$ 叫**对偶间隙**。
- **强对偶**：对偶间隙为 0，即 $d^*=p^*$。也就是"放松约束后能拿到的最好上界"
  恰好等于约束问题的最优值，并且存在 $\beta^*\ge0$ 使
  $\max_x\mathcal{L}(x,\beta^*)=p^*$。此时解惩罚问题
  $\max_x[f(x)-\beta^* g(x)]$ 就等价于解原约束问题。

**什么时候强对偶成立**：凸问题 + Slater 条件 $\Rightarrow$ 强对偶。
本问题把 $\pi$ 当自由变量时是凸问题且 $\delta>0$ 时满足 Slater，
所以对每个约束上界 $\delta$ 都存在对应的 $\beta\ge0$，使得

$$
\max_\pi\ \mathbb{E}_\pi[r]
\quad\text{s.t.}\quad \mathrm{KL}(\pi\|\pi_{\text{ref}})\le\delta
$$

与

$$
\max_\pi\ \mathbb{E}_\pi[r]-\beta\,\mathrm{KL}(\pi\|\pi_{\text{ref}})
$$

有同一个最优解（只差常数 $\beta\delta$）。
反过来，非凸问题可能有对偶间隙（例如离散的整数规划问题），
这时无论怎么选 $\beta$ 都可能达不到约束问题的最优值。

几何上，可以想象横轴是 KL、纵轴是奖励的可行曲线：拉格朗日惩罚就是用斜率 $\beta$
的直线去支撑这条曲线；强对偶保证曲线上每一点都能被某条这样的直线支撑。
**所以惩罚形式不是随意写的近似，而是这个带约束问题的对偶写法。**

**为什么后面又说"参数化 $\pi_\theta$ 后是非凸，是标准近似"**：
实际优化时，我们只能考虑神经网络参数化的分布 $\pi_\theta$，$\theta$ 是权重，
$\pi_\theta$ 在 $\theta$ 空间里是一条非线性的流形，目标关于 $\theta$ 一般不再凹，
上面那套凸性/强对偶不能直接套用。此时 $\beta$ 作为超参数凭经验调，
惩罚形式是标准的工程近似——但它在"分布层面"的动机是上面这个严格的对偶问题。

所以这个目标不是拍脑袋写的，而是**带 KL 约束的奖励最大化问题的拉格朗日形式**：

- $\beta$ 是约束的对偶变量，控制"允许偏离参考模型多少"；
- $\beta\to\infty$ 强制 $\pi_\theta=\pi_{\text{ref}}$（完全不学）；
- $\beta\to 0$ 退化为无约束奖励最大化（会 reward hacking）；
- $\beta\in(0,\infty)$ 在"拿高奖励"和"保持接近 SFT"之间做权衡。
  代码默认 `--beta 0.02`，且初始化时 $\pi_\theta=\pi_{\text{ref}}$（加载 SFT checkpoint），
  此时 KL 为 0，后续每步用该惩罚把策略留在一个 trust region 内。

### 1.3 为什么这个目标的最优解是合理的（Gibbs tilt）

固定一个 prompt $x$，把 $\pi(\cdot\mid x)$ 当成一个**自由的概率分布**（先不管它是不是神经网络参数化的），最大化

$$
F[\pi]=\sum_y \pi(y)\,r(x,y)-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}
\quad\text{s.t.}\quad \sum_y\pi(y)=1
$$

这里 $y$ 遍历所有可能的回答序列，$\pi(y)$ 就是分布这一组变量。
约束"概率之和为 1"把各个 $\pi(y)$ 耦合在一起，处理办法是引入拉格朗日乘子 $\alpha$：

$$
\mathcal{J}[\pi,\alpha]
=F[\pi]-\alpha\left(\sum_y\pi(y)-1\right)
$$

加上乘子后，除了这一项，各个 $\pi(y)$ 就是彼此独立的标量变量了。
于是对每个 $\pi(y)$ 分别求偏导并令其为 0（最优的必要条件）。
逐项算：

$$
\frac{\partial}{\partial\pi(y)}\Big[\pi(y)\,r(x,y)\Big]=r(x,y)
$$

$$
\frac{\partial}{\partial\pi(y)}\left[\pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}\right]
=\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}
+\pi(y)\cdot\frac{1}{\pi(y)}
=\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}+1
$$

$$
\frac{\partial}{\partial\pi(y)}\left[-\alpha\left(\sum_{y'}\pi(y')-1\right)\right]=-\alpha
$$

三项加起来等于 0，就得到图中这个方程：

$$
r(x,y)-\beta\left(\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}+1\right)-\alpha=0
$$

其中：

- **"+1"** 来自对 $\pi(y)\log\pi(y)$ 用乘积法则求导（$1\cdot\log\pi+\pi\cdot\frac1\pi$）；
- **$-\alpha$** 来自归一化约束的拉格朗日乘子；
- 方程的含义：最优分布下每个回答 $y$ 的"收益" $r(x,y)-\beta\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}$
  必须都等于同一个常数（$\alpha+\beta$），否则把概率质量从低收益的 $y$ 挪到高收益的 $y$
  还能让目标更大。

解这个方程：

$$
\frac{\pi(y)}{\pi_{\text{ref}}(y)}
=\exp\left(\frac{r(x,y)-\alpha-\beta}{\beta}\right)
=e^{-\frac{\alpha+\beta}{\beta}}\,e^{\frac{r(x,y)}{\beta}}
$$

前面的 $e^{-(\alpha+\beta)/\beta}$ 与 $y$ 无关，是一个"全局常数"，记作
$C=e^{-(\alpha+\beta)/\beta}$。它怎么定下来？用归一化条件：

$$
\pi(y)=C\,\pi_{\text{ref}}(y)\,e^{\frac{r(x,y)}{\beta}}
$$

把所有 $y$ 加起来必须等于 1：

$$
1=\sum_y\pi(y)
=C\sum_y\pi_{\text{ref}}(y)\,e^{\frac{r(x,y)}{\beta}}
\quad\Longrightarrow\quad
C=\frac{1}{\sum_y\pi_{\text{ref}}(y)\,e^{\frac{r(x,y)}{\beta}}}
=\frac{1}{Z(x)}
$$

也就是说 $C$ 不是随意丢掉的，而是**被归一化条件唯一确定了**：
分母正好是配分函数 $Z(x)$。（等价地，$\alpha$ 也被确定为
$e^{-(\alpha+\beta)/\beta}=1/Z$，即 $\alpha=\beta\log Z-\beta$；
实践中不需要显式求 $\alpha$，写成 $\pi(y)\propto\pi_{\text{ref}}(y)e^{r/\beta}$
再做归一化即可。）

> **符号说明 $\propto$**：读作"正比于"。$a\propto b$ 表示存在常数 $c$（与求和/取值的
> 变量 $y$ 无关）使 $a=c\,b$。最常见的是 softmax：
> $p_i\propto e^{z_i}$ 就是 $p_i=e^{z_i}/\sum_j e^{z_j}$。
> 所以
> $\pi(y)\propto\pi_{\text{ref}}(y)e^{r/\beta}$
> 等价于
> $\pi(y)=\frac{1}{Z}\pi_{\text{ref}}(y)e^{r/\beta}$，
> 其中的 $Z$ 由归一化条件 $\sum_y\pi(y)=1$ 确定。
> 看到 $\propto$ 可以理解为"先列出未归一化的权重，最后除以总和归一化"。

把 $C=1/Z(x)$ 代回去，就得到

$$
\pi^*(y\mid x)
=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,
\exp\!\left(\frac{r(x,y)}{\beta}\right),
\qquad
Z(x)=\sum_y\pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right)
\tag{0}
$$

两点补充：

- 这一步对 $y$ 的每个取值求导，是在"所有可能回答"这个分布空间上做的；
  我们只是在分析**最优分布长什么样**，之后才用神经网络 $\pi_\theta$ 去逼近它。
- 如果不想做变分求导，也可以直接验证 (0) 是最优的：由 1.5 的恒等式
  $F[\pi]=\beta\log Z(x)-\beta\,\mathrm{KL}(\pi\|\pi^*)\le\beta\log Z(x)$，
  等号当且仅当 $\pi=\pi^*$。上面的求导只是把这个解推出来。

**这个恒等式的推导**：对 (0) 取对数，

$$
\log\pi^*(y\mid x)
=\log\pi_{\text{ref}}(y\mid x)+\frac{r(x,y)}{\beta}-\log Z(x)
$$

于是对任意分布 $\pi(\cdot\mid x)$，

$$
\begin{aligned}
\mathrm{KL}(\pi\|\pi^*)
&=\sum_y\pi(y)\log\frac{\pi(y)}{\pi^*(y)} \\
&=\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}
-\frac{1}{\beta}\sum_y\pi(y)r(x,y)+\log Z(x)\\
&=\mathrm{KL}(\pi\|\pi_{\text{ref}})
-\frac{1}{\beta}\,\mathbb{E}_\pi[r(x,y)]+\log Z(x)
\end{aligned}
$$

其中 $\log Z(x)$ 这一项是因为 $\sum_y\pi(y)=1$，所以
$\sum_y\pi(y)\log Z(x)=\log Z(x)$。
把上式乘以 $-\beta$ 再移项：

$$
\mathbb{E}_\pi[r(x,y)]-\beta\,\mathrm{KL}(\pi\|\pi_{\text{ref}})
=\beta\log Z(x)-\beta\,\mathrm{KL}(\pi\|\pi^*)
$$

即

$$
F[\pi]=\beta\log Z(x)-\beta\,\mathrm{KL}(\pi\|\pi^*)\le\beta\log Z(x)
$$

因为 KL 非负，且等号当且仅当 $\pi=\pi^*$，所以最大值在 $\pi^*$ 处取得，
最优值为

$$
F[\pi^*]=\beta\log Z(x)
$$

上面的变分求导只是把这个解推出来，而这里的恒等式直接说明它为什么是最优。

这个闭式解说明目标形式是合理的：

> **原结论（简版）**：
>
> - 最优策略只是把参考策略按 $e^{r/\beta}$ 做**软加权（softmax tilt / Boltzmann 重加权）**，
>   奖励多 1 分，概率乘以 $e^{1/\beta}$；
> - 不会塌缩到单一 $\arg\max_y r(x,y)$，仍然保留多样性；
> - 若 $\pi_{\text{ref}}(y\mid x)=0$，则 $\pi^*(y\mid x)=0$：
>   生成不出参考模型完全排除的样本，这正对应 KL 的**支撑集约束**；
> - $\beta$ 是小温度参数：$\beta$ 大则接近参考策略，$\beta$ 小则更激进地偏向高奖励回答。

下面的逐条解释都是对上面结论和公式 (0) 的直观说明与核对，不是新的推导步骤或额外假设；
其中第 (1) 条"概率乘以 $e^{1/\beta}$"和第 (4) 条"小温度参数"两处表述不够严谨，下面会修正：

**(1) 软加权（softmax tilt / Boltzmann 重加权）**

(0) 等价于

$$
\pi^*(y\mid x)\propto \pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}
$$

对任意两个回答 $y,y'$：

$$
\frac{\pi^*(y\mid x)}{\pi^*(y'\mid x)}
=
\frac{\pi_{\text{ref}}(y\mid x)}{\pi_{\text{ref}}(y'\mid x)}
\exp\!\left(\frac{r(x,y)-r(x,y')}{\beta}\right)
$$

也就是：**两者相对概率（odds）在参考模型基础上，再乘一个由奖励差决定的因子**。
奖励高 1 分，相对权重乘以 $e^{1/\beta}$。
注意因为有归一化常数 $Z$ 重新归一，不能说"某个概率直接乘 $e^{1/\beta}$"，
放大的是相对权重。

等价地，对固定的 $x$，把每条完整回答 $y$ 看成一项，令参考模型的 log 概率为
$a_y=\log\pi_{\text{ref}}(y\mid x)$，给它加上奖励项得到新分数

$$
s_y=a_y+\frac{r(x,y)}{\beta}
=\log\pi_{\text{ref}}(y\mid x)+\frac{r(x,y)}{\beta}
$$

再对这组新分数做一次 softmax：

$$
\frac{e^{s_y}}{\sum_{y'}e^{s_{y'}}}
=
\frac{\pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}}
{\sum_{y'}\pi_{\text{ref}}(y'\mid x)e^{r(x,y')/\beta}}
=\pi^*(y\mid x)
$$

这正是公式 (0)。所以"把 $\log\pi_{\text{ref}}+r/\beta$ 当作新 logits 做 softmax"的意思是：
**在参考模型的 log 概率上直接加一个奖励项，再重新归一化**。

两点说明（避免把"softmax tilt"理解错）：

- 这里的 "logits" 是宽泛说法：$\log\pi_{\text{ref}}$ 与参考模型原始的未归一化分数
  （logits）只差一个与 $y$ 无关的常数 $\log\sum_{y'}e^{z_{y'}}$，softmax 会把常数消掉；
- $\pi_{\text{ref}}(y\mid x)$ 是**整条回答**的概率，所以这里的 softmax 是在
  "所有可能的回答序列"上做的，不是词表上的 token softmax。

概率论里，"把基准分布乘上一个指数因子再归一化"叫做**指数倾斜（exponential tilting）**，
这里因子是 $e^{r/\beta}$，所以叫 softmax tilt / Boltzmann 重加权；
"soft" 指它是平滑地重新分配概率，而不是硬取 $\arg\max$。

小例子：参考概率 $(0.5,0.3,0.2)$，奖励 $r=(1,0,0)$，$\beta=1$。计算过程：

| 回答 | $\pi_{\text{ref}}$ | $r$ | $\log\pi_{\text{ref}}$ | $s=\log\pi_{\text{ref}}+r/\beta$ | $e^{s}$ |
|------|------|------|------|------|------|
| $y_1$ | 0.5 | 1 | $-0.693$ | $0.307$ | $1.359$ |
| $y_2$ | 0.3 | 0 | $-1.204$ | $-1.204$ | $0.300$ |
| $y_3$ | 0.2 | 0 | $-1.609$ | $-1.609$ | $0.200$ |

$Z=1.359+0.300+0.200=1.859$，除以 $Z$ 得
$(0.731,0.161,0.108)$。

直接算 $(0.5e,\,0.3,\,0.2)/Z$ 也是 $(1.359,0.300,0.200)/1.859$，结果一致，
因为 $e^{\log\pi_{\text{ref}}+r/\beta}=\pi_{\text{ref}}\,e^{r/\beta}$。

**(2) 不会塌缩到单一 $\arg\max$**

对任意有限的 $\beta>0$，$e^{r/\beta}>0$，所以只要 $\pi_{\text{ref}}(y\mid x)>0$，
$\pi^*(y\mid x)>0$：它仍然是一个分布，而不是把所有概率都压到
$\arg\max_y r(x,y)$。只有 $\beta\to0$ 的极限才会集中到最高奖励答案
（并列最高时按 $\pi_{\text{ref}}$ 的比例分配）。

数值例子：设只有两个回答 $y_1,y_2$，$\pi_{\text{ref}}=(0.6,0.4)$，
$r=(1,0)$，则未归一化权重是 $(0.6e^{1/\beta},\,0.4)$：

| $\beta$ | 归一化后 $\pi^*$ |
|---------|------------------|
| $1$ | $(0.803,\ 0.197)$ |
| $0.1$ | $(0.99997,\ 0.00003)$ |
| $10$ | $(0.624,\ 0.376)$ |

可以看到有限 $\beta$ 下错误回答仍保留一点概率；$\beta$ 小只是让它越来越小。

**(3) 支撑集约束**

若 $\pi_{\text{ref}}(y\mid x)=0$，公式里乘以 0，所以 $\pi^*(y\mid x)=0$。
从 KL 看：若 $\pi^*$ 在 $\pi_{\text{ref}}=0$ 的地方给概率，KL 项
$\log(\pi^*/0)=+\infty$，不可接受。直观上，RL 只能在 SFT 参考模型认为可能
（概率非零）的回答里重新分配概率，不能凭空创造参考模型完全生成不出的回答。
（严格说 softmax 对任何序列概率都大于 0，但极低概率处要抬升概率需付出巨大的 KL
代价，因此实践中相当于一个"近似支撑集"。）

**(4) $\beta$ 的作用**

$\beta$ 是 KL 惩罚强度（类似逆温度），不是"越大越热"：
$-β\,\mathrm{KL}$ 里 $\beta$ 越大，惩罚越强：

- $\beta\to\infty$：$r/\beta\to0$，权重 $\approx\pi_{\text{ref}}$，$\pi^*\to\pi_{\text{ref}}$；
- $\beta\to0$：奖励差被放大，$\pi^*$ 集中到最高奖励答案；
- 代码默认 `--beta 0.02` 较小，所以在 KL 约束下比较积极地追奖励。

这也是 RLHF 与 DPO 使用的同一目标：DPO 正是利用 (0) 的反解，
把奖励用最优策略和参考策略的 log 比值表示，从而消掉显式奖励模型。

展开说：

**RLHF（PPO 版本）**：先做 SFT，再用人类偏好数据训练一个显式的奖励模型
$r_\phi(x,y)$，然后最大化

$$
\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r_\phi(x,y)]
-\beta\,\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})
$$

正是本文的 $J(\theta)$，只是奖励 $r$ 换成了学出来的 $r_\phi$；
流程是"奖励模型 + RL"两阶段。

**DPO（Direct Preference Optimization）**：利用 (0) 的**反解**。
对 (0) 取对数：

$$
\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
=\frac{r(x,y)}{\beta}-\log Z(x)
$$

移到一边：

$$
r(x,y)
=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
+\beta\log Z(x)
\tag{0$''$}
$$

即：**奖励可以写成最优策略与参考策略的 log 比值，加上一个只依赖 $x$ 的常数
$\beta\log Z(x)$**。对同一个 prompt $x$ 的两条回答 $y_w$（人类更喜欢的）和
$y_l$（不喜欢的），常数项相同，相减时消掉：

$$
r(x,y_w)-r(x,y_l)
=
\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
$$

在 Bradley-Terry 偏好模型下
$P(y_w\succ y_l\mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big)$，
把上面的差值代进去，就得到只含策略和参考模型的损失：

$$
\mathcal{L}_{\text{DPO}}(\theta)
=-\log\sigma\!\left(
\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
\right)
$$

这样 DPO **不需要训练显式的奖励模型 $r_\phi$，也不需要 PPO 采样和 RL 循环**，
直接用偏好对做类似分类的监督学习；"奖励"被隐式地表示为
$\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ 的 log 比值。
注意 $Z(x)$ 在比较时消掉，所以奖励只确定到"与 prompt 有关的常数"的等价类。

回到本代码：GRPO 的奖励 $r$ 是程序化、可验证的（答对 = 1），所以不需要奖励模型；
但它优化的 $J(\theta)$ 与 RLHF 是同一个目标，只是把 $r_\phi$ 换成了 verifier
（即 `src/training/rl.py` 里的 `reward_from_completion`：解析回答最后一个整数，
判断是否等于标准答案）。目标函数形式完全相同：

$$
\underbrace{\mathbb{E}_{y\sim\pi_\theta}[r_\phi(x,y)]-\beta\,\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})}_{\text{RLHF}}
\qquad
\underbrace{\mathbb{E}_{y\sim\pi_\theta}[r_{\text{verifier}}(x,y)]-\beta\,\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})}_{\text{本代码 GRPO}}
$$

区别只在奖励来源和优化算法：
RLHF 用小网络学出来的 $r_\phi$ + PPO；
本代码用确定性的判题程序 $r_{\text{verifier}}$ + 组内相对优势（GRPO）。

### 1.4 期望结构的含义

- **外层** $\mathbb{E}_{x\sim\mathcal{D}}$：对 prompt 分布取平均。
  KL 约束是对 prompt 平均的（也可以理解为每个 prompt 一项目标）；
- **内层** $\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}$：奖励按当前策略自己的分布求期望，
  这是策略梯度的由来；
- KL 本身虽然写成"分布之间的距离"，但定义式可改写成
  $\mathbb{E}_{y\sim\pi_\theta}[\log\frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}]$，
  也是对 on-policy 采样的期望。于是整个目标可以合并成一个期望：

$$
J(\theta)
=\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}
\left[
r(x,y)-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
\right]
\tag{1}
$$

这就是代码能直接用当前策略采样、再用 score function 估计梯度的原因。

其中

$$
\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)
=\sum_y \pi_\theta(y\mid x)\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
=\mathbb{E}_{y\sim\pi_\theta}\left[\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\right]
$$

自回归分解后，对数概率和 KL 都是逐 token 的和：

$$
\log\pi_\theta(y\mid x)=\sum_{t=1}^{L}\log\pi_\theta(y_t\mid x,y_{<t}),
\qquad
\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
=\sum_{t=1}^{L}\log\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_{\text{ref}}(y_t\mid x,y_{<t})}
$$

### 1.5 自由能 / 变分推断视角（这个目标的深意）

把 $\pi_{\text{ref}}(y\mid x)$ 看成**先验**，把 $e^{r(x,y)/\beta}$ 看成**似然**，
定义未归一化的后验

$$
\tilde\pi(y\mid x)=\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta},
\qquad
Z(x)=\sum_y\tilde\pi(y\mid x),
\qquad
\pi^*(y\mid x)=\frac{\tilde\pi(y\mid x)}{Z(x)}
$$

对任意分布 $\pi(\cdot\mid x)$，直接计算可得

$$
\mathrm{KL}(\pi\,\|\,\pi^*)
=
\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})
-\frac{1}{\beta}\,\mathbb{E}_{\pi}[r(x,y)]
+\log Z(x)
$$

移项并乘以 $\beta$：

$$
\mathbb{E}_{\pi}[r(x,y)]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})
=
\beta\log Z(x)-\beta\,\mathrm{KL}(\pi\,\|\,\pi^*)
\tag{1$'$}
$$

所以优化目标 (1) **等价于最小化 $\pi$ 到后验 $\pi^*$ 的 KL**：

- 这就是变分推断里的**负自由能 / ELBO**：奖励相当于 log-likelihood，
  KL 相当于信息代价（information cost），目标是"拟合奖励 $\;-\;\beta\times$ 偏离参考的信息量"；
- 最优目标值是 $\beta\log Z(x)$，即配分函数的对数（"soft value"），
  对应 soft 形式的 Bellman backup（log-sum-exp）；
- **与熵正则的关系**：KL 可以拆出一个熵项和一个参考模型 log 概率项。按定义

  $$
  \begin{aligned}
  \mathrm{KL}(\pi\|\pi_{\text{ref}})
  &=\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}\\
  &=\sum_y\pi(y)\log\pi(y)-\sum_y\pi(y)\log\pi_{\text{ref}}(y)\\
  &=-\mathrm{H}(\pi)-\mathbb{E}_\pi[\log\pi_{\text{ref}}]
  \end{aligned}
  $$

  其中 $\mathrm{H}(\pi)=-\sum_y\pi(y)\log\pi(y)=-\mathbb{E}_\pi[\log\pi(y)]$
  就是熵（衡量分布的随机性/多样性）。代入目标：

  $$
  \mathbb{E}_\pi[r]-\beta\,\mathrm{KL}(\pi\|\pi_{\text{ref}})
  =\mathbb{E}_\pi[r]+\beta\,\mathrm{H}(\pi)
  +\beta\,\mathbb{E}_\pi[\log\pi_{\text{ref}}(y\mid x)]
  $$

  即

  $$
  \mathbb{E}_\pi\big[r(x,y)+\beta\log\pi_{\text{ref}}(y\mid x)\big]+\beta\,\mathrm{H}(\pi)
  $$

  含义：

  - 若 $\pi_{\text{ref}}$ 在支撑集上是均匀分布，则 $\log\pi_{\text{ref}}$ 是常数，
    目标等价于最大化 $\mathbb{E}_\pi[r]+\beta\,\mathrm{H}(\pi)$，
    这就是标准的**最大熵强化学习 / 熵正则化 RL**：既要奖励高，又要熵大（别把分布压得太尖）；
  - 一般 $\pi_{\text{ref}}$ 时，把 $\beta\log\pi_{\text{ref}}$ 看成先验带来的附加奖励，
    所以 KL 正则是"带先验的熵正则"：既鼓励多样性，又把分布拉向参考策略；
  - 验证：$\pi_{\text{ref}}$ 均匀时，(0) 退化为 $\pi^*\propto e^{r/\beta}$，
    正是 $\max_\pi\mathbb{E}_\pi[r]+\beta H(\pi)$ 的 Boltzmann 解。

### 1.6 为什么最大化 $r$ 就代表"最好"？

在这个具体任务里，$r(x,y)\in\{0,1\}$ 的定义是"completion 里最后一个整数
是否等于答案"，即"答对"的精确指示函数。因此

$$
\mathbb{E}_{x\sim\mathcal{D}}\,\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]
=
\Pr_{x\sim\mathcal{D},\,y\sim\pi_\theta}\big[\text{回答正确}\big]
$$

最大化它就是在最大化**期望正确率**。如果 verifier 与任务目标完全一致、优化也足够好，
这确实是任务意义上的最好结果。更一般地，如果把 $r$ 视为效用（utility），
"最大化期望效用"就是决策论里的标准理性准则。

但"最好"是由 $r$ **定义**的，$r$ 只是一个代理指标，需要几个前提：

1. **奖励规范正确**：这里只检查最后一个整数，不检查推理过程。
   模型可以多输出一些数字、碰巧猜中、用格式捷径（例如直接猜一个数）来拿分——
   这就是 reward hacking / Goodhart 定律。若 completion 是 `"42, 所以是 7"`，
   奖励只看最后一个整数 `7`，前面的 `42` 不算。这类漏洞会让"最大化 $r$"偏离
   "真正答对且推理正确"。
2. **训练分布 = 目标分布**：外层 $\mathbb{E}_x$ 是训练 prompt 的经验分布，
   在训练集上提高正确率不代表在分布外泛化。
3. **优化是有限样本近似**：采样估计方差、有限步数、每次一个 batch、
   组内样本数 $G$ 有限、还有 KL 约束，所以实际上只是让期望正确率的估计
   呈上升趋势，不保证每一步线上准确率都单调提高。

而且要区分两个"最好"：

- **期望正确率最大**：$\max_\theta \mathbb{E}_\pi[r]$，这是代码优化的对象；
- **单条输出取到最大值**：$\max_y r(x,y)$，即硬 $\arg\max$。

由于 KL 项的存在，代码实际优化的是 $\mathbb{E}[r]-\beta\,\mathrm{KL}$，
它的最优解是 Gibbs tilt (0)：在参考模型支持的范围内，把高奖励答案的概率放大，
但**不会**把概率全部压到某个单一最优答案上（那是 $\beta\to0$ 的极限）。
同时，若某个正确答案在 $\pi_{\text{ref}}$ 下概率为 0，则 KL 正则解仍然给 0：
RL 只能在 SFT 参考模型的支撑集内重新分配概率，无法凭空发现 SFT 生成不出的解。

所以准确的说法是：**在"$r$ 忠实地表示了我们想要的结果"这个前提下，
最大化期望 $r$ 就是最好的；KL 项是为了防止对不完美的 $r$ 过度优化、保持接近 SFT 先验。**
对这道题而言，只要 verifier 正确、评测分布匹配，这个目标就是合理的；
真正要警惕的是"优化能力强于验证能力"时的奖励漏洞。

### 1.7 为什么是最大化 $r$，而不是像预训练与 SFT 那样最小化误差？

先看预训练与 SFT 在做什么。它们有明确的目标序列 $y^*$，并做逐 token 监督：

$$
\mathcal{L}_{\text{SFT}}(\theta)
=
-\mathbb{E}_{(x,y^*)\sim\mathcal{D}}
\sum_{t=1}^{L}
\log\pi_\theta(y_t^*\mid x,y_{<t}^*)
$$

公式读法：

- $\mathbb{E}$ 是"求期望 / 求平均"；
- 下标 $(x,y^*)\sim\mathcal{D}$：从训练数据集 $\mathcal{D}$ 中取一个样本对
  $(x,y^*)$，其中 $x$ 是 prompt（指令），$y^*$ 是它的标准回答（ground truth）。
  上标 $*$ 只是"真值"的标记，不是乘号；
- $\sum_{t=1}^{L}$：对回答的第 $t$ 个 token 求和，$L=|y^*|$；
- $y_t^*$：标准回答的第 $t$ 个 token；$y_{<t}^*=(y_1^*,\dots,y_{t-1}^*)$ 是它前面的前缀，
  $\pi_\theta(y_t^*\mid x,y_{<t}^*)$ 是模型在给定 prompt 和前文时预测该 token 的概率；
- 整个式子就是"对数据集里每个样本、每个回答 token，取 $-\log$ 预测概率再平均"。
  实际实现里 $\mathcal{D}$ 是有限数据集，期望就是按 batch 取平均；
  代码里对应 `src/datasets/dataset.py:61-69` 的 label 移位，
  prompt 位置的 label 设为 `-100` 被忽略（`src/training/sft.py:83-84`）。

注意别把 $y_t^*$ 误读成"模型输出的预测值"：模型的输出是**整个词表上的概率分布**
$\pi_\theta(\cdot\mid x,y_{<t}^*)=\mathrm{softmax}(f_\theta(x,y_{<t}^*))$；
$y_t^*$ 是数据里给的真值 token，只用来在这个分布里"取出对应那一项"。
公式说的是"模型给真值 token 分配了多少概率"，而不是"模型输出了真值"。
用交叉熵写更清楚：

$$
-\log\pi_\theta(y_t^*\mid\cdot)
=
-\sum_{v\in V}\mathbf{1}[v=y_t^*]\log\pi_\theta(v\mid\cdot)
$$

只有真值 token 那一项的指示函数为 1，其余为 0，但被取 log 的仍然是模型预测的
分布。PyTorch 里对应 `log_softmax(logits)[..., target_id]` 再取负号。
训练时 $y_{<t}^*$ 用的是数据里的真值前缀（teacher forcing），
而不是模型自己上一步的预测；推理时前缀才是模型自己生成的 token。

最小化它就是最大化目标序列的 log-likelihood，等价于最小化经验数据分布与模型分布的
KL。它的优点是每个 token 都有可导的监督信号，梯度稠密、方差小。

而 RL 阶段面对的是**结果级反馈**：只有一个 verifier $r(x,y)\in\{0,1\}$，
它只告诉你生成结果对不对，并不告诉你"标准回答的每个 token 应该是什么"；
而且同一个问题的正确回答可能有很多条（不同推理路径、不同表述）。
此时最自然的误差定义就是 0-1 误差：

$$
\mathcal{L}_{\text{RL}}(\theta)
=
\mathbb{E}_{x\sim\mathcal{D}}\,\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}
\big[1-r(x,y)\big]
=
1-\mathbb{E}_{x,y\sim\pi_\theta}[r(x,y)]
$$

所以**最小化期望误差与最大化期望奖励其实是同一个目标**，只是写法不同。
区别只在"怎么优化"：

1. $r(x,y)$ 是通过 token 采样、文本解析（如取最后一个整数）得到的离散函数，
   对 $\theta$ 几乎处处导数为 0——不能像交叉熵那样直接 `loss.backward()`；
2. 序列空间是指数级的：
   $\mathbb{E}[r]=\sum_y\pi_\theta(y\mid x)\,r(x,y)$，
   不存在像 $y^*$ 那样一个可导的逐 token 目标分布；
3. 因此要用 score function 把梯度写成
   $\nabla_\theta\mathbb{E}[r]=\mathbb{E}[r\,\nabla_\theta\log\pi_\theta]$，
   再用采样估计——这就是策略梯度；再减去 baseline、做组内标准化，就是 GRPO。
   （见第 2、3 节。）

---

## 2. 策略梯度推导

### 2.1 log-derivative trick（score function）

对任意（可以依赖 $\theta$ 的）函数 $g_\theta(y)$，若 $y\sim\pi_\theta$：

$$
\nabla_\theta\,\mathbb{E}_{y\sim\pi_\theta}[g_\theta(y)]
=\mathbb{E}_{y\sim\pi_\theta}\Big[\nabla_\theta g_\theta(y)
+g_\theta(y)\,\nabla_\theta\log\pi_\theta(y)\Big]
\tag{2}
$$

推导：把期望展开为求和，

$$
\nabla_\theta\sum_y \pi_\theta(y)g_\theta(y)
=\sum_y\Big[\big(\nabla_\theta\pi_\theta(y)\big)g_\theta(y)
+\pi_\theta(y)\nabla_\theta g_\theta(y)\Big]
$$

再用恒等式

$$
\nabla_\theta\pi_\theta(y)
=\pi_\theta(y)\,\nabla_\theta\log\pi_\theta(y)
\tag{3}
$$

这个恒等式就是**链式法则**：

$$
\nabla_\theta\log\pi_\theta(y)
=\frac{1}{\pi_\theta(y)}\,\nabla_\theta\pi_\theta(y)
$$

（$\log$ 的导数是 $1/x$），两边乘以 $\pi_\theta(y)$ 就得到 (3)。
所以 $\log$ 不是额外引入的，而是为了把"对概率 $\pi_\theta$ 求导"改写成
"$\pi_\theta\times$ 对 $\log\pi_\theta$ 求导"的代数技巧。

这样做的好处：

第一，求和 $\sum_y g(y)\nabla\pi_\theta(y)$ 变成了

$$
\sum_y \pi_\theta(y)\,g(y)\nabla\log\pi_\theta(y)
=\mathbb{E}_{y\sim\pi_\theta}\big[g(y)\nabla\log\pi_\theta(y)\big]
$$

可以直接用采样估计，不需要事先知道归一化常数。

第二，$\nabla_\theta\log\pi_\theta(y)$ 就是 score function；自回归模型里

$$
\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})
$$

把连乘变成连加，逐 token 好算（代码里就是 `log_softmax`）。

第一项就变成 $\mathbb{E}_{\pi_\theta}[g_\theta(y)\nabla_\theta\log\pi_\theta(y)]$，即 (2)。

### 2.2 奖励项的梯度

奖励 $r(x,y)$ 不显式依赖 $\theta$，取 $g_\theta(y)=r(x,y)$，于是 $\nabla_\theta g_\theta=0$：

$$
\nabla_\theta\,\mathbb{E}_{y\sim\pi_\theta}[r(x,y)]
=\mathbb{E}_{y\sim\pi_\theta}\big[r(x,y)\,\nabla_\theta\log\pi_\theta(y\mid x)\big]
\tag{4}
$$

### 2.3 KL 项的完整梯度

记 $h_\theta(y)=\log\dfrac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$，则
$\mathrm{KL}=\sum_y\pi_\theta(y)h_\theta(y)$。对 $\theta$ 求导：

$$
\begin{aligned}
\nabla_\theta\mathrm{KL}
&=\sum_y\Big[\nabla_\theta\pi_\theta(y)\,h_\theta(y)
+\pi_\theta(y)\,\nabla_\theta h_\theta(y)\Big] \\
&=\underbrace{\mathbb{E}_{y\sim\pi_\theta}\big[h_\theta(y)\,\nabla_\theta\log\pi_\theta(y\mid x)\big]}_{\text{score 项}}
+\underbrace{\mathbb{E}_{y\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(y\mid x)\big]}_{=\,?}
\end{aligned}
$$

第二项为零，因为

$$
\mathbb{E}_{y\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(y\mid x)\big]
=\sum_y \pi_\theta(y)\,\nabla_\theta\log\pi_\theta(y)
=\sum_y\nabla_\theta\pi_\theta(y)
=\nabla_\theta\sum_y\pi_\theta(y)
=\nabla_\theta 1=0
\tag{5}
$$

于是

$$
\nabla_\theta\mathrm{KL}\big(\pi_\theta\,\|\,\pi_{\text{ref}}\big)
=\mathbb{E}_{y\sim\pi_\theta}
\left[
\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
\,\nabla_\theta\log\pi_\theta(y\mid x)
\right]
\tag{6}
$$

### 2.4 合并得到精确梯度

把 (4)、(6) 代入 $J=\mathbb{E}[r]-\beta\mathrm{KL}$：

$$
\boxed{
\nabla_\theta J(\theta)
=\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}
\left[
\left(
r(x,y)-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
\right)
\nabla_\theta\log\pi_\theta(y\mid x)
\right]}
\tag{7}
$$

注意 KL 项在 (7) 里是作为 **reward shaping 系数**（乘以 score）出现的，而不是单独求导。
这是后面理解代码实现的关键。

### 2.5 拆到 token 级

利用 $\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$：

$$
\nabla_\theta\log\pi_\theta(y\mid x)
=\sum_{t=1}^{L}\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})
$$

于是 (7) 中的一条样本对应：

$$
\hat g=\left(r(x,y)-\beta\sum_{t=1}^{L}\log\frac{\pi_\theta(y_t\mid\cdot)}{\pi_{\text{ref}}(y_t\mid\cdot)}\right)
\sum_{t=1}^{L}\nabla_\theta\log\pi_\theta(y_t\mid\cdot)
\tag{8}
$$

---

## 3. 基线（baseline）与优势

### 3.1 基线不变性

对任意只依赖 $x$（不依赖 $y$）的函数 $b(x)$：

$$
\mathbb{E}_{y\sim\pi_\theta}\big[b(x)\,\nabla_\theta\log\pi_\theta(y\mid x)\big]
=b(x)\,\mathbb{E}_{y\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(y\mid x)\big]
=0
\tag{9}
$$

（最后一步就是 (5)）。因此

$$
\mathbb{E}\big[(r-b)\nabla_\theta\log\pi_\theta\big]
=\mathbb{E}\big[r\,\nabla_\theta\log\pi_\theta\big]
$$

减去基线不改变梯度期望，是**无偏**的。直观上它把"绝对奖励"变成"相对奖励"，
降低了梯度方差。标量基线的最优取值近似为

$$
b^* \approx \frac{\mathbb{E}\big[r\,\|\nabla_\theta\log\pi_\theta\|^2\big]}
{\mathbb{E}\big[\|\nabla_\theta\log\pi_\theta\|^2\big]}
$$

GRPO 用**组内均值**作为它的简单估计。

### 3.2 组内均值基线

对同一个 prompt 采样 $G$ 个回答 $\{y_i\}_{i=1}^G$，奖励 $\{r_i\}$，令

> 符号提醒：$G$ 是**每个 prompt** 的组大小（同一 prompt 采几个回答）；
> 一个 batch 里有 `batch_prompts` 个 prompt，所有 prompt 的回答总数记作
> $N=\text{batch\_prompts}\times G$。后面推导用 $G$ 描述组内 baseline/标准化，
> 用 $N$ 描述 batch 平均，两者不要混。

$$
\bar r=\frac{1}{G}\sum_{j=1}^G r_j
$$

注意 $\bar r$ 包含了 $r_i$ 本身。因此

$$
\mathbb{E}\Big[(r_i-\bar r)\nabla_\theta\log\pi_\theta(y_i)\Big]
=\left(1-\frac{1}{G}\right)\mathbb{E}\Big[r_i\nabla_\theta\log\pi_\theta(y_i)\Big]
\tag{10}
$$

推导：把 $\bar r$ 展开，

$$
r_i-\bar r=\frac{G-1}{G}r_i-\frac{1}{G}\sum_{j\ne i}r_j
$$

当 $j\ne i$ 时 $y_j$ 与 $y_i$ 独立，故

$$
\mathbb{E}[r_j\nabla_\theta\log\pi_\theta(y_i)]
=\mathbb{E}[r_j]\cdot\mathbb{E}[\nabla_\theta\log\pi_\theta(y_i)]=0
$$

（用 (5)）。所以只留下 $(G-1)/G$ 倍的主项。

- 若改用 leave-one-out 均值 $\bar r_{-i}=\frac{1}{G-1}\sum_{j\ne i}r_j$，则无偏且系数恰为 1。
- 代码使用全体均值，多出常数因子 $(G-1)/G$（$G$ 固定时只相当于缩放学习率）。
- $G=1$ 时因子为 0，正好对应"组内没有比较就没有学习信号"。

### 3.3 组内标准化

代码的实际优势是

$$
A_i=\frac{r_i-\bar r}{\sigma_r+\epsilon},
\qquad
\sigma_r=\sqrt{\frac{1}{G}\sum_{j=1}^G (r_j-\bar r)^2}
$$

（代码用总体标准差 `unbiased=False`，$\epsilon=10^{-4}$。）

- 减均值：baseline，去掉组内偏移。
- 除以 $\sigma_r$：组内归一化。若把所有 $A_i$ 看作在组内做停止梯度缩放，
  它相当于把每组梯度乘上 $1/\sigma_r$，使不同 prompt/不同组的梯度量级可比，
  避免"奖励几乎全相同但偶尔有差异"时梯度太小。
- 当 $\sigma_r\le 10^{-6}$（整组全对或全错），代码令 $A_i=0$，因为此时组内没有相对差异，
  优化方向无法定义。

**二值奖励下的显式形式**：若 $G$ 个中有 $k$ 个正确，$r_i\in\{0,1\}$，则

$$
\bar r=\frac{k}{G},\qquad
\sigma_r=\sqrt{\bar r(1-\bar r)}
$$

**$r_i\in\{0,1\}$ 时为什么成立**：0/1 变量满足 $r_j^2=r_j$，且
$\frac{1}{G}\sum_j r_j=\bar r$。把方差展开：

$$
\begin{aligned}
\sigma_r^2
&=\frac{1}{G}\sum_{j=1}^G (r_j-\bar r)^2\\
&=\frac{1}{G}\sum_j r_j^2
-2\bar r\cdot\frac{1}{G}\sum_j r_j+\bar r^2\\
&=\bar r-2\bar r^2+\bar r^2\\
&=\bar r(1-\bar r)
\end{aligned}
$$

所以 $\sigma_r=\sqrt{\bar r(1-\bar r)}$。

也可以按计数看：$k$ 个 1 的偏差是 $1-\bar r$，$G-k$ 个 0 的偏差是 $-\bar r$，所以

$$
\sigma_r^2
=\frac{1}{G}\Big[k(1-\bar r)^2+(G-k)\bar r^2\Big]
=\bar r(1-\bar r)^2+(1-\bar r)\bar r^2
=\bar r(1-\bar r)
$$

注意这里用的是**总体标准差** `unbiased=False`（除以 $G$）。如果换成样本标准差
`unbiased=True`（除以 $G-1$），结果会是 $\sqrt{\frac{G}{G-1}\bar r(1-\bar r)}$。

正确样本与错误样本的优势分别为

$$
A_+=\frac{1-\bar r}{\sigma_r}=\sqrt{\frac{1-\bar r}{\bar r}},
\qquad
A_-=\frac{-\bar r}{\sigma_r}=-\sqrt{\frac{\bar r}{1-\bar r}}
$$

所以接近全错（$\bar r\approx 0$）时，少数正确样本会获得较大的正优势；
接近全对时，少数错误样本会获得较大的负优势。归一化使两种情况的梯度尺度保持平衡。

### 3.4 停止梯度

优势 $A_i$ 只作为标量权重，不通过它反传给采样过程（代码里先转成 Python float 列表，
再重新构造 tensor）。（这里 $N$ 是 batch 内总回答数 $=\text{batch\_prompts}\times G$，
每条回答一个 $A_i$；$G$ 只是单个 prompt 的组大小。）即

$$
\hat g \approx \frac{1}{N}\sum_{i=1}^{N} A_i\sum_{t=1}^{L_i}\nabla_\theta\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})
\tag{11}
$$

**(11) 和 (8) 的关系**：(8) 是**单条样本**的精确梯度贡献

$$
\hat g^{(i)}
=\left(r_i-\beta\sum_t\log\frac{\pi_\theta}{\pi_{\text{ref}}}\right)
\sum_t\nabla_\theta\log\pi_\theta(y_{i,t}\mid\cdot)
$$

从 (8) 到 (11) 做了三步：

1. **把奖励 $r_i$ 换成组内优势 $A_i$**：减去组均值 baseline（3.2 节，不改变梯度期望，
   式 (9)(10)）再除以 $\sigma_r$（3.3 节），并停止梯度（3.4 节）；
2. **对 $N$ 条样本取平均**：加上 $\frac{1}{N}\sum_{i=1}^N$（(8) 是单条样本，
   (11) 是 batch 内 $N$ 条样本的蒙特卡洛平均）；
3. **KL 项的处理**：本代码没有把 (8) 中那个 $-\beta\sum_t\log\frac{\pi_\theta}{\pi_{\text{ref}}}$
   系数留在 pg 估计里，而是把 KL 作为单独的 loss 项加入（k1 形式，
   其近似性见 5.3 节）。所以 (11) 只剩奖励项的梯度估计。

### 3.5 策略梯度损失：从 $\hat g$ 到代码里的 $\mathcal{L}_{\text{pg}}$

（`pg` 是 **policy gradient（策略梯度）** 的缩写，$\mathcal{L}_{\text{pg}}$ 即策略梯度损失。）

PyTorch/Adam 只能最小化标量 loss，所以把 (11) 的梯度估计写成标量：取负号、
去掉 $\nabla_\theta$，得到

$$
\mathcal{L}_{\text{pg}}(\theta)
=
-\frac{1}{N}\sum_{i=1}^{N} A_i
\sum_{t=1}^{L_i}\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})
\tag{11$'$}
$$

**推导过程**：

1. 目标是最大化期望奖励 $J(\theta)=\mathbb{E}_{x,y\sim\pi_\theta}[r(x,y)]$。
   由 2.1 节的 log-derivative trick，
   $\nabla_\theta J=\mathbb{E}_{y\sim\pi_\theta}[r(x,y)\,\nabla_\theta\log\pi_\theta(y\mid x)]$。
2. 减去 baseline 不改变梯度期望（因为 $\mathbb{E}[\nabla_\theta\log\pi_\theta]=0$）；
   用组内均值 $\bar r$ 当 baseline，再除以组内标准差，得到优势
   $A_i=(r_i-\bar r)/(\sigma_r+\epsilon)$，并把它当作**停止梯度**的常数权重。
3. 自回归分解：
   $\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$，
   所以
   $\nabla_\theta\log\pi_\theta(y\mid x)=\sum_t\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})$，
   求和只覆盖 completion token（prompt 位置由 mask 置 0）。
4. 用采样平均估计期望：采 $N$ 条回答 $y_i$（代码里 $N$ 等于
   `batch_prompts × group_size`），得到梯度估计
   $$
   \hat g=\frac{1}{N}\sum_{i=1}^{N} A_i
   \sum_{t=1}^{L_i}\nabla_\theta\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})
   $$
   即 (11)。
5. 梯度上升 $\theta\leftarrow\theta+\eta\hat g$ 对应框架里最小化标量损失。
   构造标量

   $$
   \mathcal{L}_{\text{pg}}(\theta)
   =-\frac{1}{N}\sum_{i=1}^{N} A_i
   \sum_{t=1}^{L_i}\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})
   $$

   （即上面的 (11$'$)），它的梯度恰好是

   $$
   \nabla_\theta\mathcal{L}_{\text{pg}}=-\hat g
   $$

   **注意**：不是"标量 $\mathcal{L}_{\text{pg}}$ 等于 $-\hat g$"——$\hat g$ 是一个和 $\theta$
   同形状的梯度向量，而 $\mathcal{L}_{\text{pg}}$ 是标量。
   准确说法是"$\mathcal{L}_{\text{pg}}$ 对参数的梯度等于 $-\hat g$"。
   最小化 $\mathcal{L}_{\text{pg}}$ 就等价于沿 $+\hat g$ 方向做梯度上升。
   所以把 $\mathcal{L}_{\text{pg}}$ 交给 autograd/Adam 最小化即可。

它本身就是一个**加权交叉熵 / 加权负对数似然**：
以模型自己采样出的回答为"目标"，以组内相对优势 $A_i$ 为样本权重。

- $A_i>0$（比组内平均好）：提高这些 token 的 log-prob，相当于对这组好样本做 SFT；
- $A_i<0$（比组内平均差）：降低这些 token 的 log-prob，相当于做"反 SFT"；
- SFT 可以看成 $\mathcal{L}_{\text{pg}}$ 的特例：目标序列固定为人工标注 $y^*$，
  权重恒为 1；RL 则是样本自生成、权重来自相对奖励的**加权最大似然**
  （reward-weighted regression 的思想）。

  写成公式最直观。SFT 损失是

  $$
  \mathcal{L}_{\text{SFT}}
  =-\frac{1}{N}\sum_{i=1}^N\sum_{t=1}^{L_i}
  \log\pi_\theta(y^*_{i,t}\mid x_i,y^*_{i,<t})
  $$

  在 $\mathcal{L}_{\text{pg}}$ 里把"采样回答 $y_i$"换成"人工标注 $y_i^*$"，
  并把所有 $A_i$ 设为 $1$，就得到上式。所以 SFT 相当于
  "数据固定（off-policy）、权重恒为 1" 的特例；
  RL 则是"$y_i$ 由当前策略自采样（on-policy）、权重 $A_i$ 随相对奖励变化"。
  （严格说 $A_i$ 可以为负，是**带符号的优势加权**；$A_i>0$ 的部分与
  reward-weighted regression 一致。）

代码中对应 `rl.py:258-259`：

```python
seq_logp = (tok_logp * mask).sum(dim=1)       # Σ_t m_t log π_θ
pg_loss  = -(adv * seq_logp).mean()            # -(1/N) Σ_i A_i Σ_t log π_θ
```

---

## 4. GRPO / PPO 代理目标

### 4.1 重要性采样比值与 clipping

**什么是重要性采样（importance sampling）**：要估计分布 $p$ 下的期望
$\mathbb{E}_{x\sim p}[f(x)]$，但手上的样本是从另一个分布 $q$ 采的，
可以改写

$$
\mathbb{E}_{x\sim p}[f(x)]
=\sum_x p(x)f(x)
=\sum_x q(x)\,\frac{p(x)}{q(x)}\,f(x)
=\mathbb{E}_{x\sim q}\big[w(x)f(x)\big],
\qquad
w(x)=\frac{p(x)}{q(x)}
$$

这里 $w(x)$ 叫**重要性采样权重**：样本来自 $q$ 而不是 $p$，
就用概率比 $p/q$ 把每个样本的贡献放大或缩小，修正分布不一致。

在 PPO/GRPO 里：数据是由**旧策略** $\pi_{\theta_{\text{old}}}$（$q$）采样的，
但我们要优化的是**当前策略** $\pi_\theta$（$p$）。对第 $i$ 条回答的第 $t$ 个 token，
重要性采样比值就是

$$
\rho_{i,t}=\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}
{\pi_{\theta_{\text{old}}}(y_{i,t}\mid x,y_{i,<t})}
$$

含义：如果当前策略比旧策略更可能生成这个 token（$\rho>1$），这个样本就权重大一些；
如果更不可能（$\rho<1$），就缩小。整条序列的比值是各 token 比值的乘积
$\prod_t\rho_{i,t}=\frac{\pi_\theta(y_i\mid x)}{\pi_{\theta_{\text{old}}}(y_i\mid x)}$。
当 $\theta=\theta_{\text{old}}$（刚采完样还没更新）时 $\rho=1$，
退化为普通策略梯度。

原版 GRPO（DeepSeekMath）对**每个 prompt 的组**（$G$ 个回答）的目标为
（实际代码把 batch 内多个 prompt 的组一起平均，总回答数记为 $N$，见 4.3）：

$$
J_{\text{GRPO}}(\theta)
=\mathbb{E}_{x\sim\mathcal{D},\,\{y_i\}\sim\pi_{\theta_{\text{old}}}}
\left[
\frac{1}{G}\sum_{i=1}^G\frac{1}{L_i}\sum_{t=1}^{L_i}
\Big(
\min\big(\rho_{i,t}A_i,\;\mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\big)
-\beta\,\hat D_{\mathrm{KL},i,t}
\Big)
\right]
\tag{12}
$$

其中逐 token 的重要性采样比值为

$$
\rho_{i,t}
=\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}
{\pi_{\theta_{\text{old}}}(y_{i,t}\mid x,y_{i,<t})}
\tag{13}
$$

对 $i$ 固定的项求梯度：

$$
\nabla_\theta\,\rho_{i,t}
=\rho_{i,t}\,\nabla_\theta\log\pi_\theta(y_{i,t}\mid\cdot)
\tag{14}
$$

**推导 (14)**：在 (13) 中，$\pi_{\theta_{\text{old}}}$ 是旧策略，被当作**与 $\theta$ 无关的常数**
（stop-gradient）；$y_{i,t}$ 也是已经采样好的固定 token。
记 $A=\pi_\theta(y_{i,t}\mid\cdot)$、$B=\pi_{\theta_{\text{old}}}(y_{i,t}\mid\cdot)$，
则 $\rho=A/B$，$B$ 对 $\theta$ 的导数为 0。用恒等式 (3)
$\nabla_\theta A=A\,\nabla_\theta\log A$：

$$
\nabla_\theta\rho_{i,t}
=\nabla_\theta\frac{A}{B}
=\frac{\nabla_\theta A}{B}
=\frac{A}{B}\,\nabla_\theta\log A
=\rho_{i,t}\,\nabla_\theta\log\pi_\theta(y_{i,t}\mid\cdot)
$$

等价地，先取 log 再求导也可以：

$$
\log\rho_{i,t}=\log\pi_\theta-\log\pi_{\theta_{\text{old}}}
$$

其中第二项是常数，所以

$$
\nabla_\theta\log\rho_{i,t}=\nabla_\theta\log\pi_\theta
$$

再乘 $\rho_{i,t}$ 就得 (14)。

在 on-policy、$\pi_\theta=\pi_{\theta_{\text{old}}}$ 时，$\rho_{i,t}=1$，
clip 不生效，$\min$ 退化为 $\rho_{i,t}A_i$，于是

$$
\nabla_\theta\,\mathbb{E}\big[\rho_{i,t}A_i\big]
=\mathbb{E}\big[A_i\,\nabla_\theta\log\pi_\theta(y_{i,t}\mid\cdot)\big]
\tag{15}
$$

这正是 (11) 的 token 级形式。这就是 PPO/GRPO 代理目标能估计策略梯度的原因。

### 4.2 为什么本实现 ratio=1 且不需要 clip

**on-policy 的含义**：训练数据由"正在优化的那个策略"自己采样产生，即
**行为策略（生成数据的策略）$=$ 目标策略（被更新的策略）**。

相对地，**off-policy** 指数据来自别的策略，例如旧版本策略、replay buffer、
数据集、人工标注/老师模型数据等。预训练、SFT、DPO 都是 off-policy
（数据不是当前模型自己采的）；RLHF 中 PPO 采样后做多轮更新也属于 off-policy，
需要比值修正和 clip。

on-policy 的好处是策略梯度定理直接适用、方差和偏差可控；
代价是每更新一次策略，旧数据就不能直接用了，采样效率低。

本代码是 on-policy：每步先用当前 $\pi_\theta$ 采样回答，再用同一模型计算 loss、
只更新一步，所以重要性采样比值恒为 1、无需 clip。具体见下面每个 batch 的流程。

`rl.py` 每个 batch：

1. 用**当前**模型采样 $\{y_i\}$；
2. 用当前模型计算 `tok_logp`；
3. 只做**一次** `optimizer.step()`。

所以在计算 loss 的时刻，行为策略就是当前策略，$\rho_{i,t}\equiv 1$，
clip 永远不会触发，代码只需实现 (11)。这也对应文件头注释
`rl.py:9-11` 的说明。

### 4.3 与代码目标函数的对应

代码中（`rl.py:258-263`）：

```python
seq_logp = (tok_logp * mask).sum(dim=1)       # Σ_t m_t log π_θ
pg_loss  = -(adv * seq_logp).mean()            # -(1/N) Σ_i A_i Σ_t log π_θ
kl       = ((tok_logp - ref_logp) * mask).sum(dim=1) / lengths
loss     = pg_loss + args.beta * kl.mean()
```

对应数学形式（$N$ 为 batch 内样本数，$m_t$ 为 completion mask）：

$$
\mathcal{L}(\theta)
=-\frac{1}{N}\sum_{i=1}^N A_i\sum_{t=1}^{L_i}m_{i,t}\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})
+\frac{\beta}{N}\sum_{i=1}^N\frac{1}{\sum_t m_{i,t}}
\sum_{t=1}^{L_i}m_{i,t}\log\frac{\pi_\theta(y_{i,t}\mid\cdot)}{\pi_{\text{ref}}(y_{i,t}\mid\cdot)}
\tag{16}
$$

其中 $m_{i,t}\in\{0,1\}$ 是第 $i$ 条样本第 $t$ 个 token 的 **completion mask**：

- prompt 位置和 padding 位置为 $0$；
- 回答（completion）token 位置为 $1$。

代码里构造 `comp_mask`：`[0.0] * len(prompt_ids) + [1.0] * len(comp)`（`rl.py:234`），
padding 自动为 0。

**为什么取 `comp_mask[:, 1:]` 而不是整个 mask**：`token_logprobs`（`rl.py:180-183`）里

```python
logits = net(input_ids)                    # logits[:, t] 预测 input_ids[:, t+1]
log_probs = F.log_softmax(logits[:, :-1], -1)
targets = input_ids[:, 1:]
tok_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
```

逐行解释：

- `input_ids`：形状 `(B, T)` 的整数张量（`dtype=torch.long`），每个元素是 token 的
  编号（词表下标）。一行就是一条序列 `prompt_ids + comp`，batch 内按最长序列
  padding（补 `tokenizer.unk_id`）到 $T$；
- `logits` 形状 `(B, T, V)`：batch、序列长度 $T$、词表大小 $V$；
- `logits[:, :-1]`：去掉最后一个时间步，形状 `(B, T-1, V)`，
  因为位置 $t$ 的 logits 用来预测位置 $t+1$ 的 token；
  $T$ 个输入 token 只能组成 $T-1$ 个"预测下一个 token"的样本对
  （$0\to1,\dots,T-2\to T-1$），最后一个位置 $T-1$ 后面没有 token 可预测，
  且 `targets` 长度也是 $T-1$；不切掉的话形状对不上，`gather` 无法对齐。
  （推理生成时最后一个 logit 有用，它预测序列之外的新 token；训练时它没有目标。）

  例如序列长度为 $T=3$：`[t0, t1, t2]`，`logits` 有 3 个位置：

  | 位置 | 模型预测的下一个 token |
  |---|---|
  | pos 0 | t1 |
  | pos 1 | t2 |
  | pos 2 | 序列外的下一个 token（训练时没有目标） |

  训练时有真实目标的只有 $T-1=2$ 对：`pos 0 → t1`、`pos 1 → t2`。
  `logits[:, :-1]` 取 `[pos0, pos1]`，形状 `(B, T-1, V)`，
  正好与 `targets = input_ids[:, 1:]` 对齐。
- `F.log_softmax(..., -1)`：在**最后一维（词表维 $V$）** 上做 log-softmax，
  $$\log p_\theta(v\mid\cdot)=z_v-\log\sum_{u\in V}e^{z_u}$$
  得到每个位置对所有词的对数概率（$\le 0$，概率和为 1）；
- `targets = input_ids[:, 1:]`：要预测的目标 token（位置 $1..T-1$），形状 `(B, T-1)`；
- `gather(-1, targets.unsqueeze(-1))`：在词表维把目标 token 对应的那一项 log 概率取出来，
  再 `squeeze(-1)` 得到形状 `(B, T-1)` 的 `tok_logp`。
  注意这是**按编号查表（取对数概率）**，不是采样：`targets = input_ids[:, 1:]`
  只是把序列左移一位取真实下一个 token，然后用它的 id 去 `log_probs` 里查对应的概率。
  真正的随机采样发生在更早的 `sample_group` / `model.generate` 里
  （用 `multinomial` 或贪心 `argmax` 从词表分布抽下一个 token）。

  拆开看：

  - `torch.gather(input, dim, index)` 的含义是：沿 `dim` 维，用 `index` 里的下标去
    `input` 里取值；`dim=-1` 就是最后一维，这里 `log_probs` 是 `(B, T-1, V)`，
    所以 `-1` 等价于 `dim=2`，即**词表维 $V$**；
  - `targets` 形状是 `(B, T-1)`，而 `gather` 要求 `index` 和 `input` 维度数相同，
    所以要 `unsqueeze(-1)` 把它变成 `(B, T-1, 1)`；
  - `gather` 输出形状 `(B, T-1, 1)`，其中 `out[b, k, 0] = log_probs[b, k, targets[b, k]]`，
    也就是第 $b$ 条样本第 $k$ 个位置的目标 token 的 log 概率；
  - 最后 `.squeeze(-1)` 去掉长度为 1 的最后一维，得到 `(B, T-1)`。

也就是说第 $k$ 个输出位置（`tok_logp[:, k]`）对应的是原序列第 $k+1$ 个 token。
mask 是标在**目标 token** 上的，所以必须跟随目标一起右移一位：
`comp_mask[:, 1:]`。

例如序列 $[P_0,P_1,C_0,C_1,C_2]$，mask $=[0,0,1,1,1]$，预测配对是：

| 预测位置 | 目标 token | 对应 mask |
|---|---|---|
| pos 0 | $P_1$ | mask[1] = 0 |
| pos 1 | $C_0$ | mask[2] = 1 |
| pos 2 | $C_1$ | mask[3] = 1 |
| pos 3 | $C_2$ | mask[4] = 1 |

对齐后的 mask 就是 `mask[1:] = [0,1,1,1]`。若错位用 `mask[:-1] = [0,0,1,1]`，
会把第一个 completion token $C_0$ 漏掉。

相乘后：

- prompt 和 padding 的 log 概率都被置 0，不计入 loss；
- 第二项的分母 $\sum_t m_{i,t}$ 就是该回答的有效 token 数。

第一项的梯度就是 (11)；第二项是 k1 形式的 KL 惩罚（见第 5 节）。

---

## 5. KL 估计量

### 5.1 k1 与 k3

逐 token 的 KL 有两种常见无偏/低方差估计量。

符号先统一：$i$ 仍是第 $i$ 条**采样回答（样本）**的下标，$t$ 仍是该回答中
第 $t$ 个 **token 的位置**下标，和前面 (11)(16) 的 $y_{i,t}$、$m_{i,t}$ 一致。
（为免把"第几个样本"和"第几个 token"混在一起，5.1 的公式都显式带 $i,t$ 两个下标。）

**k1（代码采用）**：

$$
\hat D_{\mathrm{KL},i,t}^{(1)}
=\log\frac{\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})}
{\pi_{\text{ref}}(y_{i,t}\mid x_i,y_{i,<t})}
$$

对固定前缀 $x_i,y_{i,<t}$，当 $y_{i,t}\sim\pi_\theta(\cdot\mid x_i,y_{i,<t})$ 时，
它的期望等于该位置的 KL：

$$
\mathbb{E}_{y_{i,t}\sim\pi_\theta(\cdot\mid x_i,y_{i,<t})}
\big[\hat D_{\mathrm{KL},i,t}^{(1)}\big]
=D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid x_i,y_{i,<t})
\,\|\,\pi_{\text{ref}}(\cdot\mid x_i,y_{i,<t})\big)
$$

一条回答的 KL 估计是对它所有 token 取平均：

$$
\widehat{\mathrm{KL}}_i
=\frac{1}{L_i}\sum_{t=1}^{L_i} m_{i,t}\,\hat D_{\mathrm{KL},i,t}^{(1)}
$$

batch 内再平均就是代码里的 `kl.mean()`。

但单个 token 样本可以为负（当 $\pi_\theta$ 在该 token 上概率低于 $\pi_{\text{ref}}$）。

原因很直接：$\hat D_{\mathrm{KL},i,t}^{(1)}$ 就是**这一次采样到的 token** 在两模型下的
log 概率之比。若 $\pi_\theta(y_{i,t})<\pi_{\text{ref}}(y_{i,t})$，比值小于 1，$\log<0$。

为简化，只看一次 token 预测：词表只有 $A,B$ 两个 token（相当于一条长度为 1 的回答），
$\pi_\theta=(0.9,0.1)$，$\pi_{\text{ref}}=(0.5,0.5)$。从 $\pi_\theta$ 反复采样**单 token 回答**，
会得到不同的样本：

- 某次采样得到的单 token 回答是 $A$：
  $\log(0.9/0.5)=\log 1.8\approx+0.588>0$；
- 另一次采样得到的单 token 回答是 $B$：
  $\log(0.1/0.5)=\log 0.2\approx-1.609<0$；

（注意这是**两条独立的样本**：一条采样到 $A$，另一条采样到 $B$，
不是同一条回答里的两个 token。）

- 期望 $=0.9\times0.588+0.1\times(-1.609)=0.368=D_{\mathrm{KL}}\ge0$。

KL 非负是对**期望**而言的（Gibbs 不等式 / Jensen），不是对每个样本：

$$
\mathbb{E}_{\pi_\theta}\Big[-\log\frac{\pi_{\text{ref}}}{\pi_\theta}\Big]
\ge-\log\,\mathbb{E}_{\pi_\theta}\Big[\frac{\pi_{\text{ref}}}{\pi_\theta}\Big]
=-\log 1=0
$$

注意这个 $\mathbb{E}$ 在不等式**外面**：Jensen 不等式只给出"**平均值**
$\ge 0$"（$-\log x$ 是凸函数，$\mathbb{E}[-\log X]\ge-\log\mathbb{E}[X]$），
它**不能**推出对每个具体样本 $y$ 都有 $-\log\frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)}\ge0$。
对单个样本来说：

- 若 $\pi_\theta(y)>\pi_{\text{ref}}(y)$：$\log\frac{\pi_\theta}{\pi_{\text{ref}}}>0$；
- 若 $\pi_\theta(y)<\pi_{\text{ref}}(y)$：$\log\frac{\pi_\theta}{\pi_{\text{ref}}}<0$
  （就是上面例子中那条采样到 $B$ 的单 token 回答，$-1.609$）。

负样本会被正样本平均掉；样本少时 batch 均值也可能偶然为负（只是方差大）。
k3 估计量每项都 $\ge0$，所以原版 GRPO/TRL 更常用它。

**k3（原版 GRPO / TRL 常用）**：

$$
\hat D_{\mathrm{KL},i,t}^{(3)}
=\frac{\pi_{\text{ref}}(y_{i,t}\mid x_i,y_{i,<t})}
{\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})}
-\log\frac{\pi_{\text{ref}}(y_{i,t}\mid x_i,y_{i,<t})}
{\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})}
-1 \;\ge\; 0
$$

利用
$\mathbb{E}_{y_{i,t}\sim\pi_\theta}[\pi_{\text{ref}}/\pi_\theta]=1$ 可得

$$
\mathbb{E}_{y_{i,t}\sim\pi_\theta}\big[\hat D_{\mathrm{KL},i,t}^{(3)}\big]
=1-\mathbb{E}_{y_{i,t}\sim\pi_\theta}
\Big[\log\frac{\pi_{\text{ref}}}{\pi_\theta}\Big]-1
=D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid x_i,y_{i,<t})
\,\|\,\pi_{\text{ref}}(\cdot\mid x_i,y_{i,<t})\big)
$$

**为什么 k3 逐项一定 $\ge0$**：记
$r=\frac{\pi_{\text{ref}}(y_{i,t}\mid\cdot)}{\pi_\theta(y_{i,t}\mid\cdot)}>0$，
k3 就是

$$
f(r)=r-\log r-1
$$

求导：

$$
f'(r)=1-\frac{1}{r},\qquad f''(r)=\frac{1}{r^2}>0
$$

$f'(r)=0$ 只在 $r=1$ 处，且二阶导 $>0$，所以 $r=1$ 是全局最小值点，
$f(1)=1-0-1=0$。因此对任意 $r>0$ 都有 $f(r)\ge0$。
等价地，这是基本对数不等式 $\log r\le r-1$（对任意 $r>0$ 成立）移项的结果。
等号当且仅当 $r=1$，即 $\pi_{\text{ref}}$ 和 $\pi_\theta$ 在该 token 上概率相等。

它始终非负，方差通常更小，所以实践里更常用。

### 5.2 KL 项应当怎样进入梯度

回到精确梯度 (7)：KL 项的正确贡献是

$$
-\beta\,\mathbb{E}_{y\sim\pi_\theta}
\left[
\left(\sum_t\log\frac{\pi_\theta(y_t\mid\cdot)}{\pi_{\text{ref}}(y_t\mid\cdot)}\right)
\left(\sum_t\nabla_\theta\log\pi_\theta(y_t\mid\cdot)\right)
\right]
\tag{17}
$$

也就是说，**log 比值是乘在 $\nabla_\theta\log\pi_\theta$ 前面的系数**。
等价地，可以定义逐 token 整形奖励

$$
r_t'(y_t)
=-\beta\log\frac{\pi_\theta(y_t\mid\cdot)}{\pi_{\text{ref}}(y_t\mid\cdot)}
\tag{18}
$$

再用标准策略梯度更新。由于采样点固定后 log 比值是常数，实际实现中通常对它
做 `detach()`（停止梯度）。

### 5.3 代码中 k1 直接作为 loss 的细节

代码把

$$
\ell_{\mathrm{KL}}
=\frac{\beta}{L}\sum_t\Big(\log\pi_\theta(y_t\mid\cdot)-\log\pi_{\text{ref}}(y_t\mid\cdot)\Big)
$$

直接加进 loss，然后统一 `backward()`。对 $\theta$ 求导时（$\pi_{\text{ref}}$ 冻结）：

$$
\nabla_\theta \ell_{\mathrm{KL}}
=\frac{\beta}{L}\sum_t\nabla_\theta\log\pi_\theta(y_t\mid\cdot)
\tag{19}
$$

在 on-policy 采样 $y\sim\pi_\theta$ 下，由 (5)，

$$
\mathbb{E}_{\pi_\theta}\big[\nabla_\theta\log\pi_\theta(y_t\mid\cdot)\big]=0
$$

所以这一项**在期望意义上并不产生 (17) 的 KL 梯度**（它缺少 log 比值系数，
只相当于给所有 token 的 score 加一个常数偏移），主要起零均值正则/噪声作用。

5.3 建议的修正思路是：把 log 比值作为停止梯度的权重乘在 score 上，
例如：

> 这里的 **score（score function）** 指 $\nabla_\theta\log\pi_\theta(y_t\mid\cdot)$，
> 即对数概率对模型参数的梯度；它是一个和 $\theta$ 同形状的向量，不是标量奖励。
> "把系数乘在 score 上"在代码里就写成"系数 × $\log\pi_\theta$"（交给 autograd 求导，
> 自动得到系数 × $\nabla_\theta\log\pi_\theta$）。


```python
log_ratio = (tok_logp - ref_logp).detach()
kl_penalty = (log_ratio * tok_logp * mask).sum(dim=1) / lengths
loss = pg_loss + args.beta * kl_penalty.mean()
```

这里各量的含义要分清：

- `tok_logp` 是**对数概率** $\log\pi_\theta(y_{i,t}\mid\cdot)$（模型给该 token 分配的概率取 log），
  **不是**概率本身；
- `ref_logp` 是 $\log\pi_{\text{ref}}(y_{i,t}\mid\cdot)$；
- `log_ratio = tok_logp - ref_logp` 是**对数比值**
  $\log\frac{\pi_\theta(y_{i,t})}{\pi_{\text{ref}}(y_{i,t})}$（它的 `exp` 才是概率比值
  $\pi_\theta/\pi_{\text{ref}}$），并且 `.detach()` 已停止梯度；
- `log_ratio * tok_logp` 乘的是"停止梯度的 log 比值系数 × 对数概率"。
  对 `tok_logp` 求导得到 $\log\frac{\pi_\theta}{\pi_{\text{ref}}}\nabla_\theta\log\pi_\theta$，
  正好是 (17) 中需要的 KL 梯度项，而不是"概率 × 概率"或"比值 × 概率"。

注意：**源代码 `rl.py:261-263` 实际不是这样写的**——它的 kl 是
`((tok_logp - ref_logp) * mask).sum(dim=1) / lengths`，没有乘 detached 的 `log_ratio`；
上面这段是"让 KL 惩罚真正有梯度"的修正版，二者的差异见 5.3 节开头。

（等价于把 $-β\,\mathrm{sg}(\log\text{-ratio})$ 作为逐 token 的 reward shaping。）
这里 $\mathrm{sg}(\cdot)$ 是 **stop-gradient（停止梯度）** 的数学记号：
被 $\mathrm{sg}$ 包住的项按常数处理、不对它求导，等价于代码里的 `.detach()`
（TensorFlow 的 `tf.stop_gradient`、JAX 的 `jax.lax.stop_gradient`）。
PyTorch 的 `.detach()` 返回一个**数值相同、但脱离计算图**的张量
（`requires_grad=False`）：前向计算的值不变，但反向传播时不会通过它把梯度传给参数。
如果不用 `.detach()`，`log_ratio * tok_logp` 求导时会把 `log_ratio` 里的
`tok_logp` 也一起求导，多出不需要的项；用了 `.detach()` 后梯度只剩
`log_ratio × ∇logπ_θ`。
所以要的是"log 比值这个系数数值不变，只让 $\log\pi_\theta$ 那一项产生梯度"。
原版 GRPO 使用的 k3 也是另一种实践有效的代理形式，而非 (17) 的逐项展开。

**注意：上面这个写法是逐 token 近似**。(17) 是序列级的
$(\sum_t h_t)(\sum_s\nabla_\theta\log\pi_\theta(y_s))$，包含 $t\ne s$ 的交叉项；
逐 token 写法只保留 $t=s$ 的项 $\sum_t h_t\nabla_\theta\log\pi_\theta(y_t)$。
若要严格对齐序列级 (17)，需要用整条回答的 log 比值做停止梯度系数：

```python
seq_logp = (tok_logp * mask).sum(dim=1)
seq_log_ratio = ((tok_logp - ref_logp) * mask).sum(dim=1).detach()
kl_loss = (seq_log_ratio * seq_logp).mean()
```

（若按代码的长度归一化定义，还要除以 `lengths`。）
实践中另一种更稳定的做法是原版 GRPO/TRL 的逐 token k3 惩罚，它逐项非负、方差小。

**按这个修正后，RL 有什么变化 / 好处**

- **KL 惩罚真正生效**：原代码 `∇kl = β∇logπ_θ`，在 on-policy 下期望为 0，
  相当于几乎没有 KL 约束；修正后梯度变成
  $\beta\,\mathrm{sg}(\log\frac{\pi_\theta}{\pi_{\text{ref}}})\nabla\log\pi_\theta$
  或序列级的对应形式，期望上是真正把 $\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$ 往下降的方向。
- **抑制 reward hacking / 分布坍塌 / 遗忘**：策略离开 SFT 参考模型会被拉回，
  减少钻 verifier 空子的退化输出，保留 SFT 的格式、语言能力和支撑集。
- **β 变成有意义的超参**：它真正控制"奖励 vs 贴近 SFT"的权衡（对偶变量），
  可以调 β 看 KL-准确率曲线；训练更稳，不容易发散。
- **目标与理论一致**：loss 和文档推导的 $J(\theta)$ 对齐，分析/调参更可信。

代价：β 设太大会压低奖励提升、收敛变慢；log 比值系数方差较大，
小 batch 时梯度噪声可能更明显，需要调 β / 用 k3 / 监控 KL（日志里
`kl.mean()` 的 k1 数值估计可以保留用于监控，但 loss 用上面的加权形式）。

---

## 6. 总结：$J(\theta)$ 的 token 级近似目标

前面各节分别给出了目标函数 (1)、策略梯度 (7)(11)、组内优势（3.2–3.4 节）
和 KL 估计量（5.1 节）。这里把它们合成一个公式，得到**代码实际优化的
token 级代理目标** $\mathcal{J}_{\text{tok}}(\theta)$。

### 6.1 从 $J(\theta)$ 到 token 级做了哪些近似

1. **期望换成采样平均**：每个 batch 取 `batch_prompts` 个 prompt，每个 prompt
   采 $G$ 个回答，共 $N=\text{batch\_prompts}\times G$ 条回答；
   第 $i$ 条回答的 tokens 为 $\{y_{i,t}\}_{t=1}^{L_i}$。
2. **奖励换成组内相对优势**：$r_i\longrightarrow A_i$，其中
   $A_i=(r_i-\bar r)/(\sigma_r+\epsilon)$，并停止梯度（3.2–3.4 节）；
   减去 baseline 不改变梯度期望，除以 $\sigma_r$ 做尺度归一化。
3. **序列 log 概率拆成 token 求和**：
   $$\log\pi_\theta(y_i\mid x_i)
   =\sum_{t=1}^{L_i}m_{i,t}\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})$$
   其中 $m_{i,t}$ 是 completion mask（prompt/padding 位置为 0，回答位置为 1）。
4. **KL 项用逐 token k1 估计并平均**：
   $$\widehat{\mathrm{KL}}_i
   =\frac{1}{\sum_t m_{i,t}}\sum_{t=1}^{L_i}m_{i,t}
   \log\frac{\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})}
   {\pi_{\text{ref}}(y_{i,t}\mid x_i,y_{i,<t})}$$

### 6.2 最终的 token 级代理目标

要**最大化**的 token 级目标：

$$
\begin{aligned}
\mathcal{J}_{\text{tok}}(\theta)
=\frac{1}{N}\sum_{i=1}^{N}
\Bigg[
&A_i\sum_{t=1}^{L_i}m_{i,t}\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})\\
&-\frac{\beta}{\sum_{t=1}^{L_i}m_{i,t}}
\sum_{t=1}^{L_i}m_{i,t}
\log\frac{\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})}
{\pi_{\text{ref}}(y_{i,t}\mid x_i,y_{i,<t})}
\Bigg]
\end{aligned}
$$

训练时代码最小化它的负值（与式 (16) 完全一致）：

$$
\begin{aligned}
\mathcal{L}_{\text{tok}}(\theta)=-\mathcal{J}_{\text{tok}}(\theta)
=&-\frac{1}{N}\sum_{i=1}^{N}A_i\sum_{t=1}^{L_i}m_{i,t}\log\pi_\theta(y_{i,t}\mid\cdot)\\
&+\frac{\beta}{N}\sum_{i=1}^{N}\frac{1}{\sum_t m_{i,t}}\sum_{t=1}^{L_i}m_{i,t}
\log\frac{\pi_\theta(y_{i,t}\mid\cdot)}{\pi_{\text{ref}}(y_{i,t}\mid\cdot)}
\end{aligned}
$$

其中第一项就是 `pg_loss`（策略梯度的加权交叉熵代理，$A_i$ 为样本权重，
只对 completion token 求和）；第二项就是 $\beta\times\text{kl}$
（KL 惩罚的 k1 逐 token 平均，按每条回答的有效长度归一，再对 batch 平均）。

- $A_i$ 由组内奖励先标准化再 detach；$N$ 是 batch 内总回答数，$G$ 是每个 prompt 的组大小。

**注意**：这里的 $\mathcal{J}_{\text{tok}}$ 是 $J(\theta)$ 的**代理近似**，不是 $J$ 本身；
而且按 5.3 节的分析，第二项（k1 直接作为 loss）在 on-policy 下期望梯度为 0，
若要让 KL 惩罚真正产生作用，应改用 5.3 中用停止梯度 log 比值加权的形式
（或序列级版本 / k3 惩罚）。

---

## 7. 代码逐项对照

> 代码位置基于仓库 [Foolegend/FoolModel](https://github.com/Foolegend/FoolModel)
> 的 `release-foolmode-v1` 分支（`src/training/rl.py`）。

| 数学量 | 公式 | 代码位置 |
|--------|------|----------|
| 可验证奖励 $r(x,y)$ | 最后一个整数是否等于答案 | `rl.py:60-68`, `rl.py:218` |
| 组内均值 $\bar r$ | $\frac{1}{G}\sum_j r_j$ | `rl.py:223` |
| 组内标准差 $\sigma_r$ | `std(unbiased=False)` | `rl.py:222-224` |
| 相对优势 $A_i$ | $\frac{r_i-\bar r}{\sigma_r+\epsilon}$，$\sigma_r\le 10^{-6}$ 时置 0 | `rl.py:222-227` |
| completion mask $m_t$ | prompt 位置 0，completion 位置 1 | `rl.py:234`, `rl.py:246-251` |
| token 对数概率 $\log\pi_\theta$ | `log_softmax` + `gather` | `rl.py:176-183` |
| 序列对数概率 $\sum_t m_t\log\pi_\theta$ | `(tok_logp * mask).sum(dim=1)` | `rl.py:258` |
| 策略梯度损失 | $-\frac{1}{N}\sum_i A_i\sum_t\log\pi_\theta$ | `rl.py:259` |
| k1 KL 惩罚 | $\frac{1}{L}\sum_t(\log\pi_\theta-\log\pi_{\text{ref}})$ | `rl.py:261-263` |
| 参考模型 | 冻结的 SFT 模型，`eval()` | `rl.py:154-157` |
| 单步 on-policy | $\rho\equiv1$，无 clip | `rl.py:9-11`, `rl.py:265-268` |

---

## 8. 实现层面的近似说明

> 本节引用的代码行号同样基于
> [Foolegend/FoolModel](https://github.com/Foolegend/FoolModel) 的
> `release-foolmode-v1` 分支。

1. **序列级而非长度归一化的策略梯度**：原版 GRPO 对每个回答除以 $L_i$
   （式 (12) 中的 $1/L_i$），代码 (16) 只用 $\sum_t\log\pi_\theta$，相当于按长度加权，
   长回答的梯度更大。`--max_new_tokens=8` 时影响较小，但严格对齐应加 $1/L_i$。
2. **KL 项形式**：代码用 k1 差值直接入 loss，而精确梯度 (17) 需要 log 比值做系数
   （见 5.3）。
3. **采样与打分不完全同分布**：`generate` 中使用了 `temperature` 与 `top_k`
   （`rl.py:95-101`, `src/core/model.py:189-200`），而 loss 里的 `tok_logp` 用原始
   logits 计算。行为策略 $q$ 与 $\pi_\theta$ 略有差异，严格来说 $\rho\ne1$；
   默认 `temperature=1.0`、`top_k=50` 时偏差有限，代码没有做重要性采样修正。
4. **长短序列 padding**：mask 保证 prompt 与 padding 不计入 loss，所以有效梯度只来自
   completion token。

---

## 9. 附：什么时候用 SFT，什么时候用 RL

- **有完整目标序列、目标是模仿** $\to$ SFT / 交叉熵；
- **只有结果对错、存在多解、想超越给定示范** $\to$ 奖励最大化 / RL。

关于本示例：`data/rl_prompts.jsonl` 里其实也带 `answer` 文本，
理论上直接拿这些 (instruction, answer) 继续做 SFT 也能提分；
仓库特意把它们留给 RL，是为了演示"只有 verifiable reward 时也能优化"的流程。
真实场景（数学判题、代码单测、工具调用结果）通常只有验证器，没有标准解过程，
所以用 RL。

# GRPO 数学推导（详细版）

> 对应源码 `src/training/rl.py`。从 KL 正则化 RL 目标出发，逐步推导出策略梯度、
> 组内相对优势、GRPO/PPO 代理目标以及 KL 惩罚的估计方式。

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
| $G$ | 每个 prompt 的采样组大小（`--group_size`） |
| $L_i$ | 第 $i$ 个 completion 的 token 数 |
| $m_t\in\{0,1\}$ | completion mask：prompt 位置为 0，completion 位置为 1 |
| $A_i$ | 第 $i$ 个回答的组内相对优势 |
| $\propto$ | 正比于：$a\propto b$ 表示 $a=c\,b$，其中 $c$ 是与 $y$ 无关的常数（通常被归一化消掉） |

---

## 1. 优化目标

### 1.1 为什么不能直接最大化奖励

最朴素的目标是

$$
J_0(\theta)=\mathbb{E}_{x\sim\mathcal{D}}\,
\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]
$$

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

（如果把 $\pi(\cdot\mid x)$ 直接看作自由变量，该问题关于 $\pi$ 是凹的、约束是凸的，
满足 Slater 条件时强对偶成立：对每个约束上界 $\delta$，都存在 $\beta\ge0$ 使上述
拉格朗日问题的解恰好取到该约束。所以惩罚形式不是随意近似，而是对偶问题。
对参数化 $\pi_\theta$ 而言问题变成非凸，这是标准近似。）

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
- 如果不想做变分求导，也可以直接验证 (0) 是最优的（这就是 1.6 的恒等式）。

**恒等式的推导**：对 (0) 取对数，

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

这个闭式解说明目标形式是合理的。逐条解释：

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

两点说明：

- 这里的 "logits" 是宽泛说法：$\log\pi_{\text{ref}}$ 与参考模型原始的未归一化分数
  （logits）只差一个与 $y$ 无关的常数 $\log\sum_{y'}e^{z_{y'}}$，softmax 会把常数消掉；
- $\pi_{\text{ref}}(y\mid x)$ 是**整条回答**的概率，所以这里的 softmax 是在
  "所有可能的回答序列"上做的，不是词表上的 token softmax。

概率论里，"把基准分布乘上一个指数因子再归一化"叫做**指数倾斜（exponential tilting）**，
这里因子是 $e^{r/\beta}$，所以叫 softmax tilt / Boltzmann 重加权；
"soft" 指它是平滑地重新分配概率，而不是硬取 $\arg\max$。

小例子：参考概率 $(0.5,0.3,0.2)$，奖励 $r=(1,0,0)$，$\beta=1$。
取 log 加奖励得新分数 $(0.307,-1.204,-1.609)$，做 softmax 得
$(0.731,0.161,0.108)$，与直接算 $(0.5e,0.3,0.2)/Z$ 结果一致。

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

### 1.4 KL 为什么用这个方向

这里采用前向 KL $\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$，原因有两点：

1. **可做 on-policy 估计**：它天然写成 $\mathbb{E}_{y\sim\pi_\theta}[\log\frac{\pi_\theta}{\pi_{\text{ref}}}]$，
   正好可以用策略自己采样的 $y$ 来估计；其梯度也能写成 score 形式（见 (6)、(7)）。
2. **支撑集约束**：若 $\pi_\theta$ 把概率放到 $\pi_{\text{ref}}$ 概率为 0 的位置，
   KL 会趋于 $+\infty$，从而抑制策略漂到参考模型完全不会生成的外推区域；
   同时它允许把概率质量集中到高奖励的方向。

### 1.5 期望结构的含义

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

### 1.6 自由能 / 变分推断视角（这个目标的深意）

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
- 用 $\mathrm{KL}(\pi\|\pi_{\text{ref}})=-\mathrm{H}(\pi)-\mathbb{E}_\pi[\log\pi_{\text{ref}}]$
  可把目标改写成
  $$\mathbb{E}_\pi\big[r(x,y)+\beta\log\pi_{\text{ref}}(y\mid x)\big]+\beta\,\mathrm{H}(\pi)$$
  当 $\pi_{\text{ref}}$ 是均匀分布时，它就退化为标准的**最大熵强化学习**
  （熵正则化 RL）；一般情况下 KL 正则就是"带先验的熵正则"。

### 1.7 为什么偏偏用 KL

KL 不是唯一可选的散度（任意 $f$-divergence 都行），但它具备几个关键性质，
使它成为这类目标的标准选择：

1. **非负、只在两分布相同时为 0，且关于 $\pi$ 凸**：保证问题有唯一最优解，
   并且由 (1$'$) 有闭式形式；
2. **在分布空间度量距离**，不依赖参数化方式或参数尺度（相比参数的 $L_2$ 距离更合理）；
3. **信息论含义**：KL 是相对熵，目标就是"奖励减去信息代价"，有自由能/变分解释；
4. **on-policy 可估计**：前向 KL 写成 $\mathbb{E}_{y\sim\pi_\theta}[\log\frac{\pi_\theta}{\pi_{\text{ref}}}]$，
   直接用当前策略采样即可估计，梯度还能写成 score function 形式（见第 2 节）；
5. **支撑集约束**：$\pi_\theta$ 在 $\pi_{\text{ref}}\approx 0$ 的地方给概率会付出无穷代价，
   防止策略漂到参考模型不会生成的外推区域。

### 1.8 为什么最大化 $r$ 就代表"最好"？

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

### 1.9 为什么是最大化 $r$，而不是像预训练/SFT 那样最小化误差？

先看预训练 / SFT 在做什么。它们有明确的目标序列 $y^*$，并做逐 token 监督：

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
  实际实现里 dataset 的 $\mathcal{D}$ 是有限数据集，期望就是按 batch 取平均。
  代码里对应 `src/datasets/dataset.py:61-69` 的 label 移位，
  prompt 位置的 label 设为 `-100` 被忽略（`src/training/sft.py:83-84`）。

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

把代码里的策略梯度损失换个角度看会更清楚：

$$
\mathcal{L}_{\text{pg}}
=
-\frac{1}{N}\sum_{i=1}^{N} A_i
\sum_{t=1}^{L_i}\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})
$$

它本身就是一个**加权交叉熵 / 加权负对数似然**：
以模型自己采样出的回答为"目标"，以组内相对优势 $A_i$ 为样本权重。

- $A_i>0$（比组内平均好）：提高这些 token 的 log-prob，相当于对这组好样本做 SFT；
- $A_i<0$（比组内平均差）：降低这些 token 的 log-prob，相当于做"反 SFT"；
- SFT 可以看成 $\mathcal{L}_{\text{pg}}$ 的特例：目标序列固定为人工标注 $y^*$，
  权重恒为 1；RL 则是样本自生成、权重来自相对奖励的**加权最大似然**
  （reward-weighted regression 的思想）。

补充两点：

- 如果说"预测值和期望值的误差"，在回归问题里那是 MSE，用来学一个值函数
  $V(x)\approx\mathbb{E}[r\mid x]$；但值函数本身不直接给出策略，还要再做策略改进。
  GRPO 干脆用组均值 $\bar r$ 作为 $\mathbb{E}[r\mid x]$ 的蒙特卡洛估计（当 baseline），
  连 critic 都省了。
- 什么时候用哪种：有完整目标序列、目标是模仿 $\to$ SFT / 交叉熵；
  只有结果对错、存在多解、想超越给定示范 $\to$ 奖励最大化 / RL。
  本示例的 `data/rl_prompts.jsonl` 里其实也带 `answer` 文本，
  理论上直接拿这些 (instruction, answer) 继续做 SFT 也能提分；
  仓库特意把它们留给 RL，是为了演示"只有 verifiable reward 时也能优化"的流程。
  真实场景（数学判题、代码单测、工具调用结果）通常只有验证器，没有标准解过程，
  所以用 RL。

自回归分解后，对数概率和 KL 都是逐 token 的和：

$$
\log\pi_\theta(y\mid x)=\sum_{t=1}^{L}\log\pi_\theta(y_t\mid x,y_{<t}),
\qquad
\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
=\sum_{t=1}^{L}\log\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_{\text{ref}}(y_t\mid x,y_{<t})}
$$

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
$\mathbb{E}[r_j\nabla_\theta\log\pi_\theta(y_i)]
=\mathbb{E}[r_j]\cdot\mathbb{E}[\nabla_\theta\log\pi_\theta(y_i)]=0$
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
再重新构造 tensor），即

$$
\hat g \approx \frac{1}{N}\sum_{i=1}^{N} A_i\sum_{t=1}^{L_i}\nabla_\theta\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})
\tag{11}
$$

---

## 4. GRPO / PPO 代理目标

### 4.1 重要性采样比值与 clipping

原版 GRPO（DeepSeekMath）对每个 prompt 的组目标为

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

其中重要性采样比值为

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

在 on-policy、$\pi_\theta=\pi_{\theta_{\text{old}}}$ 时，$\rho_{i,t}=1$，
clip 不生效，$\min$ 退化为 $\rho_{i,t}A_i$，于是

$$
\nabla_\theta\,\mathbb{E}\big[\rho_{i,t}A_i\big]
=\mathbb{E}\big[A_i\,\nabla_\theta\log\pi_\theta(y_{i,t}\mid\cdot)\big]
\tag{15}
$$

这正是 (11) 的 token 级形式。这就是 PPO/GRPO 代理目标能估计策略梯度的原因。

### 4.2 为什么本实现 ratio=1 且不需要 clip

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

第一项的梯度就是 (11)；第二项是 k1 形式的 KL 惩罚（见第 5 节）。

---

## 5. KL 估计量

### 5.1 k1 与 k3

逐 token 的 KL 有两种常见无偏/低方差估计量：

**k1（代码采用）**：

$$
\hat D_{\mathrm{KL}}^{(1)}(t)
=\log\frac{\pi_\theta(y_t\mid\cdot)}{\pi_{\text{ref}}(y_t\mid\cdot)}
$$

在 $y\sim\pi_\theta$ 下其期望等于 KL：

$$
\mathbb{E}_{\pi_\theta}\big[\hat D_{\mathrm{KL}}^{(1)}(t)\big]
=\mathbb{E}_{\pi_\theta}\big[\log\pi_\theta(y_t\mid\cdot)-\log\pi_{\text{ref}}(y_t\mid\cdot)\big]
=D_{\mathrm{KL}}(t)
$$

但单个样本可以为负（当 $\pi_\theta$ 在该 token 上概率低于 $\pi_{\text{ref}}$）。

**k3（原版 GRPO / TRL 常用）**：

$$
\hat D_{\mathrm{KL}}^{(3)}(t)
=\frac{\pi_{\text{ref}}(y_t\mid\cdot)}{\pi_\theta(y_t\mid\cdot)}
-\log\frac{\pi_{\text{ref}}(y_t\mid\cdot)}{\pi_\theta(y_t\mid\cdot)}
-1 \;\ge\; 0
$$

利用 $\mathbb{E}_{\pi_\theta}[\pi_{\text{ref}}/\pi_\theta]=1$ 可得

$$
\mathbb{E}_{\pi_\theta}\big[\hat D_{\mathrm{KL}}^{(3)}(t)\big]
=1-\mathbb{E}_{\pi_\theta}\Big[\log\frac{\pi_{\text{ref}}}{\pi_\theta}\Big]-1
=D_{\mathrm{KL}}(t)
$$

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

若要在代码中严格实现 (7)/(17)，应把 log 比值作为停止梯度的权重乘在 score 上，
例如：

```python
log_ratio = (tok_logp - ref_logp).detach()
kl_penalty = (log_ratio * tok_logp * mask).sum(dim=1) / lengths
loss = pg_loss + args.beta * kl_penalty.mean()
```

（等价于把 $-β\,\mathrm{sg}(\log\text{-ratio})$ 作为逐 token 的 reward shaping。）
原版 GRPO 使用的 k3 也是另一种实践有效的代理形式，而非 (17) 的逐项展开。

---

## 6. 代码逐项对照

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

## 7. 实现层面的近似说明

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

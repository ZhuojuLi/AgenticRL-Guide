# 01 · 策略梯度与现代推理优化数学底座（REINFORCE → PPO / DPO → GRPO / Dr.GRPO / DAPO / GSPO / CISPO）

> 本文系统推导从经典策略梯度到现代 RLVR（Reinforcement Learning with Verifiable Rewards）的核心公式，拆解 Hugging Face `TRL` 与 `verl` 的实现口径差异，并给出可直接运行的长度偏差与熵漂移对照实验（见 [`lab/grpo_losses.py`](../../lab/grpo_losses.py) 与 [`lab/run_grpo_length_entropy_demo.py`](../../lab/run_grpo_length_entropy_demo.py)）。

---

## 1. REINFORCE：方差来源与基线减除的无偏性证明

设策略 $\pi_\theta(y \mid x) = \prod_{t=1}^{|y|} \pi_\theta(y_t \mid x, y_{<t})$，目标是最大化期望回报 $J(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}[R(x, y)]$。由 log-derivative 恒等式：

$$\nabla_\theta J(\theta) = \mathbb{E}_{x, y \sim \pi_\theta}\!\left[R(x, y)\,\nabla_\theta \log \pi_\theta(y \mid x)\right] = \mathbb{E}_{x, y \sim \pi_\theta}\!\left[\sum_{t=1}^{|y|} R(x, y)\,\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right]$$

### 1.1 为什么原始 REINFORCE 在 LLM 上方差极高？
1. **整条序列共用标量回报**：长推理链或工具轨迹动辄数千至数万 token，每个 token 都乘以同一个全局回报 $R(x,y)$，信噪比随序列长度 $T$ 急剧恶化（方差量级至少与 $T$ 同阶增长）。
2. **全正回报下的“盲目推高”**：当 $R(x,y) \in \{0, 1\}$ 时，正确样本全部推高概率、错误样本梯度为 $0$，而非显式压低错误路径；一旦采样数有限，随机抽中某条长轨迹即可主导梯度方向。
3. **非零均值放大二阶矩**：对任意与动作 $y$ 无关的基线 $b(x)$，梯度估计量为 $g_b = (R(x,y) - b(x))\,\nabla_\theta \log \pi_\theta(y \mid x)$。

### 1.2 基线减除严格无偏证明
对任意仅依赖状态/提示 $x$（不依赖采样轨迹 $y$）的标量基线 $b(x)$：

$$\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[b(x)\,\nabla_\theta \log \pi_\theta(y \mid x)\right] = b(x)\sum_y \pi_\theta(y \mid x)\frac{\nabla_\theta \pi_\theta(y \mid x)}{\pi_\theta(y \mid x)} = b(x)\,\nabla_\theta \sum_y \pi_\theta(y \mid x) = b(x)\,\nabla_\theta 1 = 0$$

因此 $\mathbb{E}[g_b] = \nabla_\theta J(\theta)$ **严格无偏**。进一步求最小方差最优基线：令 $\psi(y) = \|\nabla_\theta \log \pi_\theta(y \mid x)\|_2^2$，最小化 $\mathrm{Var}(g_b) = \mathbb{E}[(R - b)^2 \psi] - \|\nabla J\|^2$ 得：

$$b^*(x) = \frac{\mathbb{E}_{y \sim \pi_\theta}[R(x,y)\,\psi(y)]}{\mathbb{E}_{y \sim \pi_\theta}[\psi(y)]}$$

工程上用组均值 $\bar{R}(x)$（GRPO / RLOO）或 Critic $V_\phi(s_t)$（PPO）近似 $b^*(x)$。注意 **RLOO（Leave-One-Out）** 对第 $i$ 条样本采用 $b_{-i}(x) = \frac{1}{G-1}\sum_{j \ne i} R_j$，与 $y_i$ 严格独立，从而保持无偏；而组均值 $\bar{R} = \frac{1}{G}\sum_{j=1}^G R_j$ 满足 $R_i - \bar{R} = \frac{G-1}{G}(R_i - b_{-i})$，仅差常数缩放因子 $\frac{G-1}{G}$。

---

## 2. PPO：广义优势估计（GAE）与信任域裁剪

### 2.1 广义优势估计（GAE，Schulman et al., [arXiv:1506.02438](https://arxiv.org/abs/1506.02438)）
定义单步 TD 残差 $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$，则 $k$-步优势估计满足 $\hat{A}_t^{(k)} = \sum_{l=0}^{k-1} \gamma^l \delta_{t+l}$。GAE 对所有 $k$-步估计做指数加权平均：

$$\hat{A}_t^{\mathrm{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-1-t} (\gamma \lambda)^l \delta_{t+l}$$

- $\lambda = 0$：退化为单步 TD $\delta_t$，**低方差、高偏差**（强依赖 $V_\phi$ 准确度）；
- $\lambda = 1$：退化为蒙特卡洛 $\sum_{l=0}^{T-1-t} \gamma^l r_{t+l} - V_\phi(s_t)$，**无偏、高方差**；
- 在 LLM 稀疏终局奖励场景（$r_t = 0\ (t<T),\; \gamma = 1$），当取消 Critic 时 $\lambda=1$ 即回到整条回复共享终局优势；而在长程多轮工具场景中，若 Critic 未充分预热，高误差的 $V_\phi$ 会直接毒化所有早期 token 梯度。

### 2.2 Clipped Surrogate Objective（PPO，Schulman et al., [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)）
令重要性采样比率 $\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid x, y_{i,<t})}$：

$$\mathcal{L}^{\mathrm{CLIP}}(\theta) = -\mathbb{E}\!\left[\min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \mathrm{clip}\big(\rho_{i,t}(\theta),\, 1-\epsilon_{\mathrm{low}},\, 1+\epsilon_{\mathrm{high}}\big)\hat{A}_{i,t}\Big)\right]$$

裁剪的悲观下界语义：
- 当 $\hat{A}_{i,t} > 0$（好动作）：若 $\rho_{i,t} > 1+\epsilon_{\mathrm{high}}$，梯度被截断为 $0$，防止单步过度抬高概率；但若 $\rho_{i,t} < 1-\epsilon_{\mathrm{low}}$，**不截断**，允许模型把它拉回来。
- 当 $\hat{A}_{i,t} < 0$（坏动作）：若 $\rho_{i,t} < 1-\epsilon_{\mathrm{low}}$，梯度被截断为 $0$，防止把某动作彻底打死；若 $\rho_{i,t} > 1+\epsilon_{\mathrm{high}}$，仍继续施加负梯度压低它。

---

## 3. DPO：隐式奖励推导与离线分布偏移缺陷

由 KL 约束 RLHF 目标（Rafailov et al., [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)）：

$$\max_{\pi_\theta}\; \mathbb{E}_{x, y \sim \pi_\theta}[r(x,y)] - \beta\,\mathbb{D}_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot \mid x)\right)$$

通过拉格朗日乘子法求得闭式最优策略：

$$\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}r(x,y)\right) \iff r(x,y) = \beta \log\frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x)$$

将其代入 Bradley-Terry 偏好模型 $P(y_w \succ y_l \mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)$，配分函数 $\beta \log Z(x)$ 恰好抵消，得到 DPO 损失：

$$\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}_{\mathrm{pref}}}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]$$

### 为什么 DPO 在长程代码 / Agent 推理上明显受限于离线分布偏移？
1. **静态离线支撑集（Out-of-Distribution Extrapolation）**：DPO 只在固定数据集 $(y_w, y_l)$ 上拉开对数似然差。随着 $\pi_\theta$ 偏离数据生成策略，模型很容易把概率质量泄露到数据集中**从未出现过的 OOD 退化序列**上，导致 $y_w$ 和 $y_l$ 的绝对概率同时下降（只是 $y_l$ 降得更快），即“似然塌缩（Likelihood Displacement）”。
2. **缺乏环境在线交互反馈**：在 3D/CAD 或多轮工具修复任务中，模型一旦改错一行代码，后续状态 $s_{t+1}$ 立刻脱离离线演示轨迹的访问分布（Exposure Bias / Compounding Error）。只有在线采样 + 真实环境验证（RLVR / On-Policy RL）才能直接在 $\pi_\theta$ 自己的访问分布上纠偏。

---

## 4. GRPO、Schulman `k3` KL 估计器与两类系统性偏差

### 4.1 标准 GRPO 目标（DeepSeekMath, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)；DeepSeek-R1, [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)）
去掉 Critic 网络，对每个 prompt $x$ 采样 $G$ 条回复 $\{y_i\}_{i=1}^G$，组内归一化优势：

$$\hat{A}_i = \frac{r_i - \mathrm{mean}(\{r_j\}_{j=1}^G)}{\mathrm{std}(\{r_j\}_{j=1}^G) + \varepsilon_{\mathrm{std}}}$$

标准序列平均 GRPO 目标：

$$\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{x, \{y_i\}}\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\left(\min\!\big(\rho_{i,t}\hat{A}_i,\, \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\big) - \beta\,\mathbb{D}_{\mathrm{KL}}^{\mathrm{k3}}(\pi_\theta \| \pi_{\mathrm{ref}})\right)\right]$$

### 4.2 Schulman `k1 / k2 / k3` KL 估计器推导（[Schulman 2020](http://joschu.net/blog/kl-approx.html)）
我们要估计反向 KL：$\mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}}) = \mathbb{E}_{y \sim \pi_\theta}\!\left[\log\frac{\pi_\theta(y)}{\pi_{\mathrm{ref}}(y)}\right]$。令对数比 $r = \frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)}$，即 $\log r = \log \pi_{\mathrm{ref}}(y) - \log \pi_\theta(y)$：

| 估计器 | 表达式 | 无偏性 | 非负性 | 方差特性 |
|---|---|---|---|---|
| **`k1`** | $-\log r = \log \pi_\theta - \log \pi_{\mathrm{ref}}$ | 无偏 | 否（单样本可为负） | 高方差 |
| **`k2`** | $\frac{1}{2}(\log r)^2$ | **有偏**（仅在 $r\approx 1$ 附近二阶近似） | 是 | 极低方差 |
| **`k3`** | $(r - 1) - \log r = e^{\log \pi_{\mathrm{ref}} - \log \pi_\theta} - 1 - (\log \pi_{\mathrm{ref}} - \log \pi_\theta)$ | **严格无偏** | **严格非负（逐 token $\ge 0$）** | 控制变量显著降方差 |

**证明 `k3` 同时满足无偏与非负**：
1. **无偏性**：$\mathbb{E}_{y \sim \pi_\theta}[r - 1] = \sum_y \pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - 1 = \sum_y \pi_{\mathrm{ref}}(y) - 1 = 0$，故 $\mathbb{E}_{\pi_\theta}[(r-1)-\log r] = \mathbb{E}_{\pi_\theta}[-\log r] = \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$。
2. **逐点非负性**：由初等不等式 $e^u \ge 1 + u\ (\forall u \in \mathbb{R})$，令 $u = \log r$，立即得 $r - 1 - \log r \ge 0$，当且仅当 $r = 1$（即 $\pi_\theta = \pi_{\mathrm{ref}}$）时取等号。

> **工程实现细节（极其易错）**：在计算梯度时，如果直接把 `k3` 当作普通 loss 反向传播，其对 $\log \pi_\theta$ 的导数为 $1 - r = 1 - \frac{\pi_{\mathrm{ref}}}{\pi_\theta}$，与反向 KL 的真实梯度 $\nabla_\theta \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ 的期望一致；但若 $\log \pi_{\mathrm{ref}} - \log \pi_\theta$ 出现极大正值，需先 `clamp`（如 `[-20, 20]`）防止 `exp()` BF16/FP32 溢出为 `inf/NaN`。

### 4.3 GRPO 的两大优化偏差（Dr.GRPO，Liu et al., [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)）
1. **回复级长度归一化偏差（Response-Level Length Bias）**：
   - 标准 GRPO 对每条样本除以各自长度 $|y_i|$，导致每个 token 的有效梯度权重为 $\frac{\hat{A}_i}{|y_i|}$：
   - 对**正确样本（$\hat{A}_i > 0$）**：越短的回复单 token 权重越大 → 模型被激励**压缩正确回答**；
   - 对**错误样本（$\hat{A}_i < 0$）**：越长的回复单 token 负惩罚越小（$\propto -1/|y_i|$） → 模型在解不出来时**疯狂拉长无效废话以摊薄负梯度**！这就是许多“R1-Zero 复现长度暴涨但正确率不涨”的隐蔽元凶。
2. **题目难度偏差（Question-Level Difficulty Bias）**：
   - 组内除以 $\mathrm{std}(\{r_j\}) = \sqrt{p(1-p)}$（二值奖励下）：当某题极易（$p \to 1$）或极难（$p \to 0$）时，$\mathrm{std} \to 0$，该题的梯度权重被异常放大，压过中等难度（$p \approx 0.5$，信息量最大）的题目。

**Dr.GRPO 修正**：去掉组内除以 $\mathrm{std}$，并用全局常数（如 `max_completion_length`）替代每条样本独立的 $1/|y_i|$：

$$\mathcal{L}_{\mathrm{Dr.GRPO}}(\theta) = -\frac{1}{G \cdot L_{\max}}\sum_{i=1}^G \sum_{t=1}^{|y_i|} \min\!\Big(\rho_{i,t}\,(r_i - \bar{r}),\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\mathrm{low}}, 1+\epsilon_{\mathrm{high}})\,(r_i - \bar{r})\Big)$$

---

## 5. DAPO、GSPO 与 CISPO：2025–2026 主流推理优化演进

### 5.1 DAPO（ByteDance Seed & Tsinghua AIR, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)）四大核心机制
1. **Clip-Higher（非对称裁剪防熵崩塌）**：将对称裁剪 $[1-0.2,\, 1+0.2]$ 改为非对称 $[1-\epsilon_{\mathrm{low}},\, 1+\epsilon_{\mathrm{high}}]$（典型 $\epsilon_{\mathrm{low}}=0.2,\; \epsilon_{\mathrm{high}}=0.28$）。
   - **机理**：低概率探索 token（如关键转折词 `"Wait"`, `"Alternatively"`，初始概率 $p \approx 0.01$）若受 $1.2$ 上界限制，单步最多涨到 $0.012$；高概率保守 token（$p \approx 0.8$）一步就能冲到 $0.96$。放宽 $\epsilon_{\mathrm{high}}$ 专门为低概率好 token 打开上升通道，显著延缓策略熵过早崩塌。
2. **Dynamic Sampling（动态过采样滤除零方差死组）**：持续采样直到 batch 内每道题都满足 $0 < |\{i: r_i = 1\}| < G$（全对或全错组 $\hat{A}_i \equiv 0$ 直接剔除），避免大量零梯度样本稀释有效 batch size。
3. **Token-Level Policy Gradient Loss**：把组内所有样本的所有有效 token 拉平求全局均值 $\frac{1}{\sum_{i=1}^G |y_i|}\sum_i \sum_t (\cdot)$，让每个 token 在梯度中享有同等话语权，消除长短样本不对称权重。
4. **Overlong Reward Shaping**：对截断超长回复施加软性长度惩罚区间（Soft Overlong Punishment），避免因硬截断把“思考方向正确但没写完”的轨迹当成纯错误样本注入噪声梯度。

### 5.2 GSPO 与 GSPO-token（Qwen Team, [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)）
针对超长多轮代码轨迹与 MoE 模型上 token 级重要性比率 $\rho_{i,t}$ 高方差漂移（以及 vLLM vs Megatron 算子浮点差异），GSPO 定义序列级几何平均重要性比：

$$s_i(\theta) = \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log\frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid x, y_{i,<t})}\right)$$

裁剪阈值需按序列平均尺度同步收紧（论文量级 $\epsilon_{\mathrm{low}}\approx 3\times 10^{-4},\; \epsilon_{\mathrm{high}}\approx 4\times 10^{-4}$，**绝不能直接套用 GRPO 的 `0.2`**）。当多轮 Agent 需要 token/turn 级差异优势 $\hat{A}_{i,t}$ 时，使用 `GSPO-token`：

$$s_{i,t}(\theta) = \mathrm{sg}\big[s_i(\theta)\big] \cdot \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\mathrm{sg}\big[\pi_\theta(y_{i,t} \mid x, y_{i,<t})\big]}$$

前向值恒为平滑的 $s_i(\theta)$，反向梯度精确保留逐 token 的 $\hat{A}_{i,t}\nabla_\theta \log\pi_\theta(y_{i,t})$。

### 5.3 CISPO（MiniMax-M1, [arXiv:2506.13585](https://arxiv.org/abs/2506.13585)）
标准 PPO/GRPO 裁剪一旦越界就把该 token 梯度直接置零，可能丢失关键推理分支信号。CISPO 改为对重要性采样权重施加 **stop-gradient 裁剪系数**，让所有 token 保持非零但有界的梯度流：

$$\mathcal{L}_{\mathrm{CISPO}}(\theta) = -\mathbb{E}\!\left[\mathrm{sg}\!\Big(\mathrm{clip}\big(\rho_{i,t}(\theta),\, 1-\epsilon_{\mathrm{low}},\, 1+\epsilon_{\mathrm{high}}\big)\Big)\,\hat{A}_{i,t}\,\log\pi_\theta(y_{i,t} \mid x, y_{i,<t})\right]$$

---

## 6. 源码靶场解剖：Hugging Face `TRL` 与 `Tülu 3` 对照

### 6.1 `trl/trainer/grpo_trainer.py` 核心开关映射
在 Hugging Face TRL（`GRPOConfig` + `GRPOTrainer.compute_loss`）中，上述所有演进已收敛为 4 个正交配置项：

| TRL 配置项 | 关键取值 | 对应数学与工程语义 |
|---|---|---|
| `loss_type` | `"grpo"` / `"dapo"` / `"dr_grpo"` / `"bnpo"` / `"cispo"` / `"sapo"` | `"grpo"` 按每条序列 $|y_i|$ 独立求均值（含长度偏差）；`"dapo"`（新版默认）按全局累积 batch 有效 token 总数归一化；`"dr_grpo"` 按固定常数 `B * max_completion_length` 归一化 |
| `scale_rewards` | `"group"` / `"batch"` / `"none"` (`False`) | `"group"` 除以组内 std（原生 GRPO）；`"batch"` 除以全局 batch std 缓解单题难度偏差；`"none"` 不除 std（Dr.GRPO 推荐） |
| `epsilon` / `epsilon_high` | 默认 `0.2` / `None`（DAPO 常用 `0.28`） | `epsilon_high` 启用非对称 Clip-Higher |
| `beta` | 默认 `0.0`（纯 RLVR 常见）或 `0.01~0.04` | 非零时启用 `k3` 逐 token 反向 KL 惩罚并记录 `_metrics[mode]["kl"]` |

### 6.2 `Tülu 3`（Lambert et al., [arXiv:2411.15124](https://arxiv.org/abs/2411.15124)）对本体系的方法论定位
Tülu 3 系统确立了现代开源后训练三段式标准：**精选多域 SFT（技能注入与格式冷启动） → On-Policy 偏好对齐 → RLVR（可验证规则奖励直接强化最终正确率）**，并实证“仅凭可验证二值奖励 + 低 KL 惩罚即可在不退化通用能力的前提下持续拉高推理与编程指标”——这与我们在 3D/CAD 管线中“256K 全参 SFT + 10% 五域通用锚点防遗忘 → ≤64K 确定性 Repair-RL”的分阶段设计完全呼应。

---

## 7. 嫁接验证实验：纯 PyTorch Token-level GRPO / Dr.GRPO / DAPO 长度与熵漂移对照

为了将数学推导落到可复现代码，本仓库在 [`lab/grpo_losses.py`](../../lab/grpo_losses.py)（核心实现不足 200 行纯 PyTorch）中完整实现了：
- `schulman_kl(logp, ref_logp, kind="k3")`（支持 `k1 / k2 / k3` 与数值防溢出）；
- `compute_advantages(rewards, group_size, scale_rewards="group"|"batch"|"none")`；
- `grpo_loss(..., mode="grpo"|"dr_grpo"|"dapo"|"gspo"|"cispo", eps_low=0.2, eps_high=0.28)`。

### 本地可执行验证脚本与实测对照（`seed=2026`）
运行 [`lab/run_grpo_length_entropy_demo.py`](../../lab/run_grpo_length_entropy_demo.py) 构造自回归策略（Token 0 选择常见有效解 / 稀有替代有效解 / 错误分支，错误分支后续逐 token 自回归决定 `CONTINUE` 或 `STOP`），在 PyTorch `2.6.0` 下实测得到：

| Variant | Wrong E[Len] (Init → Final) | Strategy Entropy (Init → Final) | Valid Prob | Rare-Alt Valid Prob |
|---|---:|---:|---:|---:|
| `grpo`（$1/\|y_i\|$ + 组内 `std` + 对称 `0.20`） | `6.00` → **`38.66`** | `0.835` → `0.235` | `0.9962` | `0.0541` |
| `dr_grpo`（常数 $L_{\max}$ + 去 `std` + 对称 `0.20`） | `6.00` → **`16.19`** | `0.835` → `0.246` | `0.9982` | `0.0621` |
| `dapo`（全局 token 均值 + 动态采样 + `Clip-Higher 0.28`） | `6.00` → **`16.42`** | `0.835` → **`0.264`** | **`0.9996`** | **`0.0730`** |

结果直接印证了两项理论预期：① Vanilla GRPO 因 $1/|y_i|$ 摊薄了长错误轨迹的逐 token 负惩罚，错误回复期望长度从 `6.00` 飙升至 `38.66`（`6.4×`），而 Dr.GRPO 与 DAPO 将该膨胀削减一半以上；② DAPO 的非对称 `Clip-Higher`（`eps_high=0.28`）为低初始概率的稀有有效分支保留了上升通道，最终稀有有效分支概率较 Vanilla GRPO 高出 `+34.9%`，策略熵保持最高。

### 迁移至 3D / CadQuery 真实仓库的完整实验规格
1. **任务池**：从 CadQuery 参数化建模任务中抽取短程生成/修复题（`max_completion_length = 4096`，每题 $G=8$ 条采样）；
2. **验证器**：以 OCCT `BRepCheck_Analyzer` + 装配干涉 `0.0 mm³` + `--probe` 参数响应组成确定性二值/分层奖励；
3. **三臂严格配对**（同初始 SFT 检查点、同随机种子、同 prompt 序列、同 `beta=0.01`）：
   - Arm A：`vanilla_grpo`（样本级 $1/|y_i|$ + 组内 `std` 归一化 + 对称 $\epsilon=0.2$）；
   - Arm B：`dr_grpo`（常数 $L_{\max}$ 归一化 + 去 `std` 归一化）；
   - Arm C：`dapo`（全局有效 token 归一化 + `Clip-Higher` $[0.2, 0.28]$ + 零方差组动态过滤）；
4. **观测指标**：按训练步数同步记录 ① 正确样本与错误样本各自的平均输出长度（检验错误样本是否膨胀）、② 逐 token 策略熵 $H(\pi_\theta)$、③ Clip fraction（上界/下界分开打点）与 ④ 留出集 `Accepted@1` 与 `pass@8`。

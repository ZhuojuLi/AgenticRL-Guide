# 04 · 长程评测统计严谨性与合成课程自演化（无偏 `pass@k` · Paired Bootstrap · SPICE 自博弈）

> 本文推导代码与 Agent 评测的统计严谨性底座——无偏 `pass@k` 估计量及其揭示的 RLVR“锐化 vs 探索”权衡、成对分层 Bootstrap 置信区间与 Holm-Bonferroni 多重比较校正，剖析 **SPICE** 文档锚定自博弈与失败轨迹聚类自适应课程，并给出可直接落地的统计工具库（[`lab/eval_stats.py`](../../lab/eval_stats.py)）与留出仓库修复 `pass@1 / pass@8 / pass@32` 评测协议。

---

## 1. 无偏 `pass@k` 估计量数学推导与数值稳定实现

### 1.1 为什么朴素 $\hat{p}^k$ 估计量严重有偏？
设单道题独立采样 $n$ 次，其中 $c$ 次通过验证（$0 \le c \le n$）。若直接拿经验通过率 $\hat{p} = c/n$ 代入 $1 - (1 - \hat{p})^k$，由于函数 $f(p) = 1 - (1-p)^k$ 对 $p$ 严格凹（$k \ge 2$），由 Jensen 不等式：

$$\mathbb{E}\!\left[1 - (1-\hat{p})^k\right] < 1 - (1 - p)^k$$

朴素插件估计量在有限 $n$ 下会**系统性低估真实 `pass@k`**（尤其是 $n$ 与 $k$ 接近时误差巨大）。

### 1.2 最小方差无偏估计量（Chen et al., Codex, [arXiv:2107.03374](https://arxiv.org/abs/2107.03374)）
在已观测到 $n$ 次独立同分布试验恰有 $c$ 次成功的充分统计量条件下，从这 $n$ 次样本中**不放回随机抽取 $k$ 次**，至少抽中 1 次成功的条件概率为：

$$\widehat{\mathrm{pass@}k}(n, c) = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} = 1 - \prod_{j=0}^{k-1} \frac{n - c - j}{n - j} \qquad (\text{当 } n - c < k \text{ 时精确为 } 1)$$

**严格无偏性证明（Rao-Blackwell / 对称性）**：
令 $I = \mathbb{1}[\text{前 } k \text{ 次采样至少 1 次通过}]$，显然 $\mathbb{E}[I] = \mathrm{pass@}k$。因 $n$ 次独立试验具有置换对称性，在给定总通过数 $C = c$ 的条件下，所有 $\binom{n}{c}$ 种通过位置排布等概率出现，故 $\mathbb{E}[I \mid C = c] = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$。由全期望公式（Tower Property）：

$$\mathbb{E}\!\left[\widehat{\mathrm{pass@}k}(n, C)\right] = \mathbb{E}\!\left[\mathbb{E}[I \mid C]\right] = \mathbb{E}[I] = \mathrm{pass@}k$$

**数值稳定实现要点**：绝不要直接算阶乘 $\binom{n}{k}$（$n > 170$ 即触发 float64 溢出），而是直接计算乘积 $\prod_{i=n-c+1}^{n} \left(1 - \frac{k}{i}\right)$（见 [`lab/eval_stats.py`](../../lab/eval_stats.py) 中的 `pass_at_k_unbiased`）。

---

## 2. `pass@1` 利用深度 vs 大 $k$ `pass@k` 探索广度：RLVR 的“分布锐化”警钟

### 2.1 核心发现（Yue et al., [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)）
*Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* 通过系统测量大 $k$（最高至 `pass@256` / `pass@1024`）揭示了一个极其关键的反直觉现象：
1. **小 $k$（`pass@1`）显著抬升**：RLVR 训练后的模型在一次采样通过率上大幅击败 Base 模型；
2. **大 $k$（如 `pass@64 / 256`）反被 Base 追平甚至反超**：RLVR 往往并非真正“凭空发明了 Base 完全不会的新解法”，而是在显著压低策略熵 $H(\pi_\theta)$、将概率质量集中到 Base 原本已能采出的少数高回报路径上（**Distribution Sharpening**），代价是**压缩了解空间覆盖率与探索边界**；
3. **与强师蒸馏（Distillation）的本质互补**：相比纯 RLVR 的“内部锐化”，来自更强教师模型的蒸馏（以及 DeepSeek-R1 报告中展示的小模型蒸馏跃迁）可以真正把 Base 原先采样不到的新推理模式注入支撑集，**同时推高大 $k$ 下的覆盖上限**。

### 2.2 工程监控铁律
在任何 SFT / RLVR 迭代中，**只报 `pass@1` 是危险的**：
- 必须同屏绘制 **`pass@1` / `pass@8` / `pass@32` 曲线 + 策略熵 $H(\pi_\theta)$ 曲线 + 样本间解多样性（如 AST / diff 唯一率）**；
- 若出现“`pass@1` 上升但 `pass@32` 陡降且策略熵塌缩”，说明模型陷入过度锐化（Mode Collapse），应立即检查：
  1. 是否未开启 `DAPO Clip-Higher`（$\epsilon_{\mathrm{high}} > \epsilon_{\mathrm{low}}$）保护低概率探索词元；
  2. `KL` 锚点 $\beta$ 是否过小或缺失；
  3. 是否需要引入跨阶段强师蒸馏（如 Stage 4 跨家族 Best-of-2 在策略 RFT）或自适应难例课程补充支撑集。

---

## 3. 统计严谨性：成对分层 Bootstrap、置换检验与多重比较校正

在真实仓库修复、3D 场景或 PPT 评测中，题集规模通常在 40–200 题之间，且题目常按**仓库家族（Repository Family）**或**任务类别**成簇分布。直接拿两个臂的整体均值做普通独立样本 $t$ 检验存在三大统计学错误：忽略同题配对相关性、忽略同仓库聚类相关性、未控制多臂比较的假阳性膨胀（FWER）。

### 3.1 严格配对检验与分层聚类聚合流水线
1. **题内配对差分（Within-Item Pairing）**：对同一测试题 $j$ 与同一随机种子 $s$，计算两臂配对差 $\Delta_{j,s} = Y^{(A)}_{j,s} - Y^{(B)}_{j,s}$；跨 $S$ 个配对种子取均值 $\bar{\Delta}_j$，大幅消除题目本身难易度方差；
2. **按独立簇等权聚合（Cluster-Level Aggregation）**：若多道题来自同一上游代码仓/零件族 $c \in \{1,\dots,C\}$，先在簇内聚合得簇均值 $d_c = \frac{1}{|I_c|}\sum_{j \in I_c} \bar{\Delta}_j$，避免某一个大仓库以题量优势主导全局结论；
3. **成对符号翻转置换检验（Paired Sign-Flip Permutation Test）**：在零假设 $H_0: \mathbb{E}[d_c] = 0$（两臂可交换）下，对每个独立簇随机翻转符号 $s_c \in \{-1, +1\}$，计算观测统计量 $\bar{d} = \frac{1}{C}\sum_c d_c$ 的双侧/单侧精确 $p$ 值（$C \le 20$ 可精确枚举 $2^C$，更大时用 $B \ge 10^4$ 次蒙特卡洛抽样）；
4. **联合聚类 Bootstrap 置信区间**：有放回重采样簇（同时可选第二层重采样配对种子），取分位数 $[q_{\alpha/2}, q_{1-\alpha/2}]$ 给出 95% 置信区间；
5. **Holm-Bonferroni 逐步校正（FWER 控制）**：当主结论需要同时比较 $m$ 个对照（例如同时对比 `Method vs Baseline-1` 与 `Method vs Baseline-2`）时，将 $m$ 个原始 $p$ 值升序排列 $p_{(1)} \le \dots \le p_{(m)}$，调整后 $p$ 值为：

$$\tilde{p}_{(i)} = \min\!\left(1,\; \max_{1 \le j \le i} (m - j + 1)\,p_{(j)}\right)$$

比经典 Bonferroni 检验力更高，同时严格保证家族错误率 $\mathrm{FWER} \le \alpha$。

> 以上全部统计检验（无偏 `pass@k`、聚类成对 Bootstrap CI、精确/蒙特卡洛成对符号翻转检验、Holm-Bonferroni 校正）均已封装在 [`lab/eval_stats.py`](../../lab/eval_stats.py) 并通过单元测试。

---

## 4. 合成课程自演化：失败轨迹聚类与 SPICE 文档锚定自博弈

### 4.1 基于失败轨迹聚类的自适应课程（Auto-Curriculum）
在 RLVR 训练中，静态题池很快会落入两极分化——简单题全对（$p=1$，零方差死组），超难题全错（$p=0$，零梯度死组），真正贡献有效梯度的只有“能力前沿区（$p \in [0.15, 0.85]$）”。工程上通过三步闭环维持高信噪比：
1. **失败根因分类与嵌入聚类**：将失败 rollout 按确定性错误签名聚类（如 CadQuery 中的“布尔求交 `!IsDone()` / 装配间隙超差 / 悬空不连通”，或 PPT 中的“文本框溢出 / 流程图连线穿卡 / 表格撑破”）；
2. **前沿难度动态配权（Learning Progress / Variance Weighting）**：优先采样通过率方差 $p_i(1-p_i)$ 最大（或近期通过率提升最快）的题目簇；
3. **逆向/定向合成变体**：针对高频失败簇，自动微调参数约束、零件数或初始脏稿复杂度，批量合成处于模型当前能力边缘的专项 Repair 题。

### 4.2 SPICE：文档锚定自博弈（Liu et al., Meta FAIR, [arXiv:2510.24684](https://arxiv.org/abs/2510.24684)）
无锚定自博弈（让模型凭空自己出题自己做）极易退化为幻觉回音室或出题与解题串通的平凡题。**SPICE（Self-Play In Corpus Environments）** 给出极具启发性的解法：
- **外部语料作为客观环境 + 信息不对称**：同一底座分饰两角——**Challenger** 阅读外部真实文档/语料并据此构造有客观答案的推理题；**Reasoner** 在**看不到原文档**的条件下独立解题；
- **方差最大化前沿奖励**：Challenger 的奖励并非让 Reasoner 彻底失败，而是最大化 Reasoner 组内通过率的方差（即精准卡在“会一半、错一半”的能力边界上）；
- **向代码/CAD/文档 Agent 的直接迁移**：把“外部语料”替换为**真实开源 CAD 零件库 / 真实破损代码仓 / 真实复杂 PPT 原稿**——Challenger（或确定性扰动器）在可见真值的前提下注入可控缺陷并生成修复规格，Reasoner 在隔离沙盒中看不见真值代码，必须通过工具探索与执行反馈独立修复！

---

## 5. 嫁接验证实验：留出仓库修复评测补齐 `pass@1 / pass@8 / pass@32` 解空间多样性诊断

### 衔接背景
在 `3d-animation-research-notes` 仓库中，合作方已提交 `192 H100-hour` 留出真实仓库修复评测提案（`SWE-bench-Live`，目标 `160` 题跨 `≥20` 独立上游仓库家族，单题 `1 rollout` 测 `pass@1` 与成对符号翻转 + Holm 校正）。该设计对主终点 `pass@1` 非常严谨，但**单 rollout 无法区分“真实能力扩容”还是“分布锐化塌缩”**。

### 增补 `pass@1 / pass@8 / pass@32` 多样性子实验协议
在主评测预算之外（或从留出集按仓库家族分层预留的 `32` 题子集上，固定不泄露测试集），为 **Base / SFT / Online-RL** 三组检查点执行：
1. **统一采样设置**：每题采样 $n = 32$ 条独立轨迹（`temperature = 0.8`, `top_p = 0.95`，同 token/tool 预算上限 `8,192 tok / 8 tool calls`）；
2. **三类同屏定量指标**（全部直接由 [`lab/eval_stats.py`](../../lab/eval_stats.py) 计算输出）：
   - **无偏通过率曲线**：`pass@1`、`pass@4`、`pass@8`、`pass@16`、`pass@32` 及其按仓库家族聚类的 **95% 成对 Bootstrap CI**；
   - **探索收窄系数（Narrowing Ratio）**：计算 $\Delta_{\text{narrow}} = (\mathrm{pass@}32_{\mathrm{RL}} - \mathrm{pass@}32_{\mathrm{SFT}}) - (\mathrm{pass@}1_{\mathrm{RL}} - \mathrm{pass@}1_{\mathrm{SFT}})$，以及 `RL-only solved` vs `SFT-only solved` 题目集合的韦恩分解（诊断 RL 是“把原本能偶发解出的题稳固化”，还是“攻克了 SFT 32 次都解不出的新题”）；
   - **解空间多样性与策略熵**：平均逐 token 采样熵 $H(\pi_\theta)$、通过补丁的归一化 AST/Unified-Diff 唯一解占比。
3. **决策闭环**：若实测显示 `pass@1` 显著提升而 `pass@32` 净跌且 `SFT-only solved` 占比高，即触发“回放锚点 + Clip-Higher + 强师蒸馏扩界”修正，防止模型以牺牲泛化探索空间换取单一基准刷分。

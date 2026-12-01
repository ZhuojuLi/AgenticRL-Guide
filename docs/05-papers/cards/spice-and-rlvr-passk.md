# 论文精读卡片：SPICE 文档锚定自博弈 & RLVR 的 `pass@k` 锐化边界

- **论文 1**：*SPICE: Self-Play In Corpus Environments Improves Reasoning*（Liu et al., Meta FAIR，[arXiv:2510.24684](https://arxiv.org/abs/2510.24684)）
- **论文 2**：*Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*（Yue et al.，[arXiv:2504.13837](https://arxiv.org/abs/2504.13837)）
- **所属支柱**：`04-评测与合成课程` · **阅读状态**：`精读 + 统计诊断工具实现` · **整理日期**：`2026-12-02`

---

## 1. 为什么把这两篇放在同一张卡片对照读？

> 两篇合起来刚好构成 RLVR 能力边界的一体两面：**Yue et al. (2025)** 用大 $k$ `pass@k` 泼了一盆极其清醒的冷水——常规固定题池上的 RLVR 往往只是在**锐化 Base 已有分布**（抬高 `pass@1` 却可能收窄大 $k$ `pass@k`）；而 **SPICE (2025)** 指出突破静态题池天花板的一条核心出路——**用外部真实语料作客观锚点，让 Challenger 与 Reasoner 在信息不对称下持续自演化前沿课程**。

---

## 2. Yue et al. (arXiv:2504.13837)：RLVR 的“分布锐化 vs 探索收窄”

1. **核心观测**：
   - 在 `k = 1` 时，RLVR 模型大幅领先 Base 模型；
   - 将采样预算拉大到 `pass@64 / pass@256` 时，未经过 RL 的 Base 模型经常追平甚至反超 RLVR 模型！
2. **机理解释**：
   - RLVR 通过降低策略熵 $H(\pi_\theta)$ 将概率质量集中到 Base 原本就能采出、但概率偏低的正确推理路径上（极大提升了采样效率），代价是压缩了覆盖范围；
   - 相比之下，来自更强教师的**知识蒸馏（Distillation）**确实能把新推理模式注入支撑集，同步抬高大 $k$ 上限。
3. **本仓验证工具**：[`lab/eval_stats.py`](../../../lab/eval_stats.py) 中的 `diagnose_sharpening_vs_expansion` 直接计算 `pass@1` / `pass@k`、收窄系数 $\Delta_{\text{narrow}}$ 以及 `RL-only` vs `SFT-only` 韦恩分解，避免被单一 `pass@1` 曲线蒙蔽。

---

## 3. SPICE (arXiv:2510.24684)：文档锚定信息不对称自博弈

1. **为什么无锚定自博弈会崩？** 模型凭空自己出题自己解，很快退化成幻觉回音室或“互相串通的平凡题”。
2. **SPICE 的双角色 + 信息不对称闭环**：
   - **Challenger**：从海量真实外部语料抽取文档，基于文档客观事实构造有明确答案的推理/分析题；
   - **Reasoner**：在**看不到源文档**的条件下独立解题，形成天然的信息不对称；
   - **前沿方差奖励**：Challenger 的奖励并非把 Reasoner 难死，而是**最大化 Reasoner 组内通过率的方差**（精准锁定能力前沿，既非 100% 简单题也非 0% 无解题）。
3. **结果**：跨多个模型家族在数学推理（`+8.9%`）与通用推理（`+9.8% ~ +11%`）上实现持续无人工标注自进化。

---

## 4. 向代码 / CAD / PPTD 环境的自然迁移

- 把 SPICE 里的“外部文本语料”替换为**真实开源仓库 / 真实 CAD 零件库 / 真实复杂 PPT 成品**——Challenger（或确定性缺陷注入器）看着完整真值构造可控故障与验收规格，Reasoner 在隔离沙盒里看不见真值，只能靠多轮工具交互与验证反馈完成修复；同时持续监控留出集上的 `pass@1 / pass@8 / pass@32` 曲线，兼顾利用深度与探索广度。

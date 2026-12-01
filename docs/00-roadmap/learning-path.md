# Agentic RL 学习路径图（从策略梯度公式到分布式多轮 RLVR）

> 这是一份给自己的长期学习地图：目标不是“刷完所有名词”，而是按 **数学推导 → 最小代码复现 → 框架源码拆解 → 真实可验证环境实测** 四步，把 Agentic Post-Training 的关键关节逐个打通。

---

## 一、四阶段能力阶梯

```mermaid
flowchart TD
  S1["Stage 1 · 策略梯度与 RLVR 数学底座<br/>REINFORCE / PPO / DPO / GRPO<br/>Dr.GRPO / DAPO / GSPO / CISPO<br/>手写 <200 行 PyTorch 复现偏差"]
  S2["Stage 2 · 多轮信用分配与防 Reward Hacking<br/>ORM vs PRM · PBRS 策略不变性<br/>GiGPO / HBA / CompactionRL<br/>物理只读沙盒与对抗作弊审计"]
  S3["Stage 3 · 分布式训推与框架源码<br/>FSDP2 / Megatron TP·PP·CP<br/>TRL / verl 3D-HybridEngine / OpenRLHF / slime<br/>TITO 词元直通 · IcePop · 权重同步火焰图"]
  S4["Stage 4 · 严格统计评测与自演化课程<br/>无偏 pass@k · RLVR 锐化 vs 扩容<br/>聚类成对 Bootstrap + Holm 校正<br/>失败聚类 + SPICE 自博弈课程"]

  S1 --> S2 --> S3 --> S4
```

---

## 二、每个主题的“学透”自检标准

不按“收藏了多少篇论文”计进度，每个核心主题按下面 5 条自检，满足 4 条才在 [BACKLOG.md](../../BACKLOG.md) 里打勾进入下一块：

1. **白板讲清机制**：不看笔记能讲清输入/输出、直觉动机，以及它与相邻方法的本质差别；
2. **推导关键公式**：能写出核心目标函数、梯度或不变性证明，并从公式预测超参变化对训练曲线的影响；
3. **写过最小复现**：在 [`lab/`](../../lab/) 里有带单元测试的纯 PyTorch / Python 验证代码；
4. **读过源码实现**：至少对照过一个主流开源框架（`TRL` / `verl` / `OpenRLHF` / `slime`）的对应模块；
5. **落到真实场景**：能解释它在真实长程代码/视觉/文档环境里最容易踩的坑和对应的诊断探针。

---

## 三、推荐阅读与实践顺序

| 阶段 | 核心笔记 | 必读论文卡（`docs/05-papers/cards/`） | 配套代码实验（`lab/`） |
|---|---|---|---|
| **Stage 1：优化目标** | [策略梯度与 RLVR 数学底座](../01-theory/policy-gradient-and-rlvr-math.md) | [DAPO & Dr.GRPO](../05-papers/cards/dapo-and-dr-grpo.md) · [GSPO](../05-papers/cards/gspo-2507.18071.md) | [`lab/grpo_losses.py`](../../lab/grpo_losses.py) · [`run_grpo_length_entropy_demo.py`](../../lab/run_grpo_length_entropy_demo.py) |
| **Stage 2：奖励与沙盒** | [多轮信用、PBRS 与安全沙盒](../03-reward-and-sandbox/credit-assignment-pbrs-sandbox.md) · [20+ 实战避坑手册](../03-reward-and-sandbox/rl-pitfalls-field-guide.md) | [GiGPO](../05-papers/cards/gigpo-2505.10978.md) · [PhyCAD HBA](../05-papers/cards/phycad-hba-2611.09401.md) · [Anthropic 生产黑客](../05-papers/cards/anthropic-rl-hacking-2511.18397.md) · [Rubric 黑客](../05-papers/cards/rubric-hacking-2605.12474.md) | [`lab/reward_shaping_audit.py`](../../lab/reward_shaping_audit.py) |
| **Stage 3：系统与源码** | [分布式训推与长序列通信](../02-frameworks/distributed-rl-systems.md) · [TRL 源码笔记](../02-frameworks/trl-grpo-trainer-notes.md) · [verl / OpenRLHF / slime 架构拆解](../02-frameworks/verl-and-slime-architecture.md) | [GLM-5 / slime](../05-papers/cards/glm5-slime-2602.15763.md) · [CompactionRL](../05-papers/cards/compaction-rl-2607.05378.md) | `8×H100` `verl` FSDP→vLLM 火焰图协议（见 `BACKLOG.md`） |
| **Stage 4：评测与课程** | [统计严谨性与合成课程](../04-eval-and-curriculum/eval-statistics-and-curriculum.md) | [SPICE & RLVR pass@k 锐化](../05-papers/cards/spice-and-rlvr-passk.md) | [`lab/eval_stats.py`](../../lab/eval_stats.py) |

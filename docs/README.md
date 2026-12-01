# 完整文档导航（Documentation Index）

> 按学习顺序组织的全部专题笔记、框架源码拆解、避坑手册、论文卡片与工程手记入口。

---

## 00 · 学习路径（Roadmap）
- [Agentic RL 四阶段学习路径图与自检标准](00-roadmap/learning-path.md)

## 01 · 策略梯度与 RLVR 数学底座（Theory）
- [REINFORCE → PPO / DPO → GRPO / Dr.GRPO / DAPO / GSPO / CISPO 全推导](01-theory/policy-gradient-and-rlvr-math.md)

## 02 · 分布式训推与框架源码笔记（Frameworks & Systems）
- [分布式训推一体与长序列通信架构（FSDP2 / Megatron CP / `verl` / `OpenRLHF` / 异步陈旧度）](02-frameworks/distributed-rl-systems.md)
- [源码精读：Hugging Face TRL `GRPOTrainer` 核心损失与超参映射](02-frameworks/trl-grpo-trainer-notes.md)
- [源码架构拆解：`verl`（3D-HybridEngine）vs `OpenRLHF` vs `THUDM/slime`](02-frameworks/verl-and-slime-architecture.md)

## 03 · 多轮信用分配、奖励塑形与安全沙盒（Reward & Sandbox）
- [ORM vs PRM、PBRS 策略不变性证明、容器隔离与 PPTD 对抗审计](03-reward-and-sandbox/credit-assignment-pbrs-sandbox.md)
- [Agentic RL 实战避坑手册（20 条跨论文与工程实证踩坑清单）](03-reward-and-sandbox/rl-pitfalls-field-guide.md)

## 04 · 评测统计严谨性与合成课程（Eval & Curriculum）
- [无偏 `pass@k`、RLVR 锐化警钟、聚类成对 Bootstrap / Holm 校正与 SPICE 自博弈](04-eval-and-curriculum/eval-statistics-and-curriculum.md)

## 05 · 论文阅读账本与精读卡片（Papers）
- [论文阅读总账本（~35 篇按四大支柱索引）](05-papers/README.md)
  - [DAPO & Dr.GRPO](05-papers/cards/dapo-and-dr-grpo.md)
  - [GSPO & GSPO-token](05-papers/cards/gspo-2507.18071.md)
  - [GiGPO](05-papers/cards/gigpo-2505.10978.md)
  - [GLM-5 / `slime`](05-papers/cards/glm5-slime-2602.15763.md)
  - [CompactionRL](05-papers/cards/compaction-rl-2607.05378.md)
  - [PhyCAD (HBA)](05-papers/cards/phycad-hba-2611.09401.md)
  - [Anthropic Production RL Hacking](05-papers/cards/anthropic-rl-hacking-2511.18397.md)
  - [Reward Hacking in Rubric RL](05-papers/cards/rubric-hacking-2605.12474.md)
  - [SPICE & RLVR `pass@k` 锐化](05-papers/cards/spice-and-rlvr-passk.md)

## 06 · 工程实战手记（Field Notes）
- [实战手记：把 Agentic RL 嫁接到视觉代码（3D/CAD）与结构化文档（PPTD）环境](06-field-notes/visual-code-and-pptd-notes.md)

## 配套可运行代码与维护模板
- 轻量代码靶场：[`lab/grpo_losses.py`](../lab/grpo_losses.py) · [`lab/run_grpo_length_entropy_demo.py`](../lab/run_grpo_length_entropy_demo.py) · [`lab/eval_stats.py`](../lab/eval_stats.py) · [`lab/reward_shaping_audit.py`](../lab/reward_shaping_audit.py)
- 单元测试：[`tests/`](../tests/)（`16/16` 通过）
- 持续更新模板：[`templates/`](../templates/) · [学习日志](../LEARNING_LOG.md) · [待办队列](../BACKLOG.md)

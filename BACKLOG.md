# 待办队列（Study & Experiment Backlog）

> 记录接下来计划继续啃透的论文、开源框架源码和实机小实验。每完成一项就勾选并同步记录到 [LEARNING_LOG.md](LEARNING_LOG.md)。

---

## 一、数学推导与算法靶场（`01-theory/` & `lab/`）

- [x] 推导 REINFORCE 基线无偏性、PPO/GAE、DPO、GRPO、Schulman `k1/k2/k3`、Dr.GRPO、DAPO、GSPO、CISPO
- [x] 手写 <200 行纯 PyTorch GRPO/Dr.GRPO/DAPO/GSPO/CISPO 损失与单测（[`lab/grpo_losses.py`](lab/grpo_losses.py)）
- [x] 合成自回归实验复现 Vanilla GRPO 长度膨胀与 DAPO `Clip-Higher` 熵保持
- [ ] 补齐 **SAPO（平滑软门控策略优化）** 与 **RLOO / REINFORCE++** 数学推导及 `lab/grpo_losses.py` 扩展对照
- [ ] 补一篇 **OPD / MOPD（多教师在线策略蒸馏）** 专题笔记（对比 `DeepSeek-V4` 缓存隐状态全词表 KL、`Kimi K3` 截断逐 token `MOPD`、`GLM-5` Cross-Stage OPD）

## 二、开源框架源码精读（`02-frameworks/`）

- [x] 梳理 Hugging Face `TRL` `GRPOTrainer` 核心损失与配置开关
- [x] 对比 `verl`（HybridFlow）、`OpenRLHF` 与 `THUDM/slime` 训推架构
- [ ] 逐行精读 `verl/workers/sharding_manager/fsdp_vllm.py` 与 `megatron_vllm.py`（结合具体版本号与张量形状画出完整重分片数据流）
- [ ] 逐行精读 `THUDM/slime` 的 `TITO` 词元网关与异步 Rollout Orchestrator 实现
- [ ] 整理 `AReaL`（[arXiv:2505.24298](https://arxiv.org/abs/2505.24298)）异步队列陈旧度控制与源码拆解笔记

## 三、论文精读卡片扩充（`05-papers/cards/`）

- [x] 首批 9 篇精读卡片（`DAPO/Dr.GRPO`、`GSPO`、`GiGPO`、`GLM-5/slime`、`CompactionRL`、`PhyCAD`、`Anthropic RL Hacking`、`Rubric Hacking`、`SPICE & RLVR pass@k`）
- [ ] 提炼 `DeepSeek-V4`（`2606.19348`）与 `Kimi K3`（`2607.24653`）两张大厂旗舰 RL 架构对照卡
- [ ] 提炼 `IterCAD`（`2606.13368`）与 `ReLook`（`2510.11498`）多轮视觉自修卡片
- [ ] 提炼 `WebCatalyst`（`2611.05151`）与 `RULER`（`2609.25270`）视觉防作弊卡片
- [ ] 精读 **MiniMax-M1 / CISPO**（`2506.13585`）并补单篇卡片
- [ ] 精读 **DeepSeek-R1**（`2501.12948`）与 **Tülu 3**（`2411.15124`）整理冷启动 SFT vs RLVR 对比卡片

## 四、实机 GPU 与真实环境验证实验（`06-field-notes/` & `lab/`）

- [x] 离线验证 PBRS 抗环路刷分、PhyCAD HBA 跨层保序与 PPTD 5 类对抗作弊拦截逻辑（[`lab/reward_shaping_audit.py`](lab/reward_shaping_audit.py)）
- [x] 实现无偏 `pass@k`、聚类成对 Bootstrap、精确符号翻转检验与 Holm 校正工具（[`lab/eval_stats.py`](lab/eval_stats.py)）
- [ ] **实验 A（`8×H100` Profiling）**：在真实 `verl` `FSDP2 + vLLM` 任务中用 `torch.profiler` + `nsys` 绘制 FSDP → vLLM 权重重分片火焰图与阶段耗时拆分表
- [ ] **实验 B（CadQuery 短程 RLVR）**：先跑 P1 信号密度探针（非死组率 `≥60%`），再在 `verl` 上实测 30 步多轮 Dr.GRPO / DAPO / GSPO 曲线与长度/熵漂移
- [ ] **实验 C（`ppt-agent-harness` 真实渲染对抗审计）**：将 5 类对抗作弊用例直接跑进 LibreOffice/Poppler 渲染管线校验零漏检拦截
- [ ] **实验 D（`pass@1 / pass@8 / pass@32` 曲线审计）**：在留出代码/仓库修复子集上对比 Base / SFT / RL 的 `pass@k` 覆盖率、策略熵与 `RL-only vs SFT-only` 分解

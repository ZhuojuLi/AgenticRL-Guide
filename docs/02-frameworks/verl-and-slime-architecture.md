# 源码架构拆解：`verl`（3D-HybridEngine）vs `OpenRLHF`（Ray Async）vs `slime`（TITO + IcePop）

- **对标开源仓库**：[`volcengine/verl`](https://github.com/volcengine/verl) · [`OpenRLHF/OpenRLHF`](https://github.com/OpenRLHF/OpenRLHF) · [`THUDM/slime`](https://github.com/THUDM/slime)
- **基础前置笔记**：[分布式训推一体与长序列通信架构](distributed-rl-systems.md)
- **整理日期**：`2026-12-02`

---

## 1. 一张表看懂三大开源 RL 引擎的设计哲学

| 维度 | `verl`（HybridFlow） | `OpenRLHF` | `THUDM/slime`（GLM-5 底座） |
|---|---|---|---|
| **核心论文 / 出处** | [arXiv:2409.19256](https://arxiv.org/abs/2409.19256)（ByteDance Seed） | [arXiv:2405.11143](https://arxiv.org/abs/2405.11143) | [arXiv:2602.15763](https://arxiv.org/abs/2602.15763)（Z.ai / 清华） |
| **编程与控制模型** | **单控制器 Driver (`ray_trainer.py`) + 多控制器 SPMD `RayWorkerGroup`** | Ray 分布式多 Actor（Trainer Pool + vLLM Async Engine Pool） | 物理分离异步 Server-Client + Multi-Task HTTP Rollout Orchestrator |
| **默认部署形态** | **Co-located 3D-HybridEngine**（同一批 GPU 时分复用，亦支持异步 server） | 支持 **Disaggregated 分离池** 与 Hybrid Sleep 模式 | **原生训推物理分离 + PD 分离推理池**（专攻高长尾多轮沙盒） |
| **权重同步核心模块** | `verl/workers/sharding_manager/fsdp_vllm.py` (`FSDPVLLMShardingManager`) / `megatron_vllm.py` | `--vllm.sync_backend nccl` 跨池 Packed Tensor Broadcast | 异步周期权重推送 + 同步重置优化器动量防跨版本冲刷 |
| **多轮 Agent 稳定性杀手锏** | 灵活接管算法循环 + FSDP2 `DTensor` 零盘同步 | `--train.async_enable` + `--train.partial_rollout_enable` 跨版本续采 | **`TITO` 词元直通网关** + 确定性 `topk` + **`IcePop` `[0.5, 2.0]` 离群置零** + 沙盒故障样本隔离免罚 |

---

## 2. `verl` 核心代码导读路线（从入口到权重重分片）

如果要按最少文件数啃透 `verl` 的 FSDP + vLLM 闭环，按这 4 个文件顺序读效率最高：

1. **`verl/trainer/ppo/ray_trainer.py`**（单控制器大脑）：
   - 盯住 `fit()` 主循环里的五步数据流：`generate_sequences` → `compute_rm_score` → `compute_log_prob` / `compute_ref_log_prob` → `compute_advantage` → `update_actor`；
   - 所有跨 Worker 数据交换都封装在统一的 **`DataProto`**（含 `TensorDict` + `non_tensor_batch`），控制器无需关心底层卡怎么切分。
2. **`verl/workers/fsdp_workers.py`**（`ActorRolloutRefWorker`）：
   - 看清同一个 Ray Actor 进程如何同时持有 FSDP 训练模型与 vLLM 推理引擎，并通过 `offload_param` / `offload_optimizer` 控制峰值显存。
3. **`verl/workers/sharding_manager/fsdp_vllm.py`**（`FSDPVLLMShardingManager`）：
   - 核心就在 `__enter__()` 与 `__exit__()` 上下文管理器：
     - `__enter__()`：卸载优化器（若启用）→ 唤醒 vLLM 显存池 → 对 FSDP2 `DTensor` 分片做局部 `all_gather` 并经 `dtensor_weight_loader` 映射为 vLLM TP 布局 → 原地 `load_weights`；
     - `__exit__()`：触发 vLLM `sleep()` 释放 KV Cache 与权重显存 → 恢复 FSDP 分片权重准备反向传播。
4. **`verl/trainer/ppo/core_algos.py`**：
   - 对照各种优势估计算子（GAE、GRPO、RLOO、REINFORCE++）与 KL 惩罚项（`k1 / k2 / k3`）的向量化实现，可直接和本仓 [`lab/grpo_losses.py`](../../lab/grpo_losses.py) 逐行互参。

---

## 3. 中小集群（8×H100）vs 大集群（32+ 卡）的工程选型笔记

- **8 卡起步验证（例如 8B/9B 短程 CadQuery RLVR）**：首选 **`verl` Co-located HybridEngine（FSDP2 + vLLM TP=2/4）**——无需把 8 卡硬切成 4+4 导致显存紧张，单控制器改算法、加自定义 HBA 优势或挂 `TITO` / `IcePop` 钩子最顺手；
- **32+ 卡长尾沙盒缩放（多轮 SWE / 复杂 3D 渲染）**：长尾单条耗时相差 10× 时，同步屏障会造成严重 GPU 空转，应切换到 **异步流式 Server 模式（`verl` async server / `OpenRLHF` / `slime`）**，并务必补齐三道硬护栏：① `TITO` 原始 `token_ids` 直通；② 陈旧度上限 $\tau_{\max}$ + `IcePop` / `TIS`；③ 沙盒基础设施超时标记 `infra_error` 剔除不计 0 分。

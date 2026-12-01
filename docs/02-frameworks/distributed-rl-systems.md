# 02 · 分布式训推一体与长序列通信架构（FSDP / Megatron CP · `verl` 3D-HybridEngine · `OpenRLHF` Ray · 异步陈旧度修正）

> 本文拆解支撑 **256K–384K 长上下文多模态 SFT** 与 **大规模在线 Agentic RL** 的底层分布式系统：从 ZeRO-3 / FSDP2 与 Megatron TP/PP/CP（Ring Attention vs Ulysses）的显存-通信铁账，到 `verl`（HybridFlow）与 `OpenRLHF` 的训推权重重分片与异步采样陈旧度修正，并给出 8×H100 节点上的权重同步通信剖析与火焰图落地方案。

---

## 1. 训练态并行底座：ZeRO-3 / FSDP 与 Megatron TP / PP / CP（256K–384K 实战）

设模型参数量为 $\Psi$，使用混合精度训练（BF16 参数与梯度 + FP32 主权重与 AdamW 一阶/二阶矩），单卡不切分时静态显存为 **$16\Psi$ Bytes**（$2\Psi$ BF16 权重 + $2\Psi$ BF16 梯度 + $4\Psi$ FP32 master weight + $8\Psi$ FP32 Adam states）。

### 1.1 ZeRO-3 / PyTorch FSDP2（`DTensor`）
- **显存分片**：将参数、梯度、优化器状态沿数据并行度 $N_{\mathrm{DP}}$ 全部均匀切分，单卡静态显存降至 $\frac{16\Psi}{N_{\mathrm{DP}}}$。
- **通信账本**：每层前向 `AllGather` 汇聚权重（通信量 $\Psi$）、用完即释放；反向再次 `AllGather` 权重（$\Psi$）+ `ReduceScatter` 归约梯度（$\Psi$）；单步总通信量 $3\Psi$（相对 DDP 的 $2\Psi$ 多 $1.5\times$）。
- **FSDP2 工程升级**：放弃 FSDP1 的 `FlatParameter` 扁平拼接，改用逐参数 `DTensor`（沿第 0 维分片），消除参数重排拷贝、原生兼容 `torch.compile`，并极大简化了向 `vLLM / SGLang` 张量并行推理权重转换的视图映射（`dtensor_weight_loader`）。

### 1.2 Megatron-Core 4D 并行与 256K–384K 长序列上下文并行（CP）
在 256K–384K 超长多轮轨迹训练中，激活值（Activations）远超参数显存成为首要瓶颈，需组合 **TP + SP + PP + CP**：

| 并行维度 | 切分对象 | 核心通信原语 | 适用边界与工程取舍 |
|---|---|---|---|
| **TP + SP**（Tensor + Sequence Parallel） | MLP/Attention 权重矩阵；LayerNorm/Dropout 沿序列切分 | 前向/反向各 2 次 `AllGather` + `ReduceScatter` | 强依赖机内 NVLink（单机内 `TP ≤ 8`）；切小每层激活但跨机通信极慢 |
| **PP**（Pipeline Parallel） | Transformer 层切分至多阶段 | 相邻 stage 点对点 `P2P Send/Recv` | 适合跨机扩展（通信量小），需配 1F1B / Virtual PP 压低气泡；首尾层（Embedding/LM-Head）负载常需手动调不均匀层分配 |
| **CP · Ring Attention**（[arXiv:2310.01889](https://arxiv.org/abs/2310.01889)） | 序列沿长度维度切分到 $N_{\mathrm{CP}}$ 卡 | 环形点对点传递 K/V 块，与 FlashAttention 计算重叠 | 通信量与序列长 $S$ 和 $N_{\mathrm{CP}}$ 成正比；无注意力头数整除约束，**支持 GQA 少 KV 头与超长序列**；需用 Zig-Zag 负载切分平衡因果掩码下三角算力 |
| **CP · DeepSpeed-Ulysses**（[arXiv:2309.14509](https://arxiv.org/abs/2309.14509)） | 序列维切分 → Attention 前转为头维切分 | 两次 `All-to-All`（进出 Attention 各一次） | 通信体积恒定（$S/N_{\mathrm{CP}}$ 与设备数同比例缩放时不增通信），延迟低；**受限于 `num_kv_heads >= N_CP`**（GQA 下需复制 KV 头或与 Ring 混用组成 Unified CP） |

> **Hybrid GDN（如 Qwen3.5 / Qwen3.8 线性注意力 + 局部全注意力混合架构）实战坑点**：
> - 在 `3d-animation-research-notes` 的 9B/27B `ms-swift Megatron` 实测中（见 `exp-24h-20261129/REPORT.md`）：
>   1. **CP 与 GatedDeltaNet 的冲突**：当使用 `TP=2, CP=2` 时，线性递归层 `GatedDeltaNet` 需要做全长序列 `all-gather` 才能串行/分块扫描，激活峰值远高于单机内直接 `TP=4, CP=1`；
>   2. **多文档 Packing 隔离硬核验**：混装长短样本（如 `256K` 3D 轨迹 + 10% 通用锚点，0 额外 pack）前，必须源码核验 `packed_seq_params.cu_seqlens_q` 已完整透传至 CUDA `causal_conv1d(..., cu_seqlens=...)` 与 FLA `chunk_gated_delta_rule(..., cu_seqlens=...)`，杜绝跨文档隐藏状态泄漏；
>   3. **分块 LM-Head CE 与 CPU Offload**：在 256K–384K 下，词表 $V \approx 152\text{K}$ 的整段 logits 张量动辄数十 GB，必须启用分块融合交叉熵（如 `chunk_size=16384`）+ 优化器状态 CPU offload，才能以极低吞吐损失（仅比同长度 LoRA 慢 `7.8%`）跑通 100% 全参 SFT。

---

## 2. 训推一体与 3D 权重重分片：`verl`（HybridFlow）源码解剖

传统 RLHF 系统面临“双引擎分裂”难题：训练侧依赖 FSDP / Megatron-LM（擅长反向传播、梯度累加与优化器状态分片），采样侧依赖 vLLM / SGLang（依赖 PagedAttention、Continuous Batching 与 CUDA Graph 榨干解码吞吐）。两者权重排布截然不同，若写盘重载或跨节点冗余部署，显存与切换延迟都不可接受。

### 2.1 `verl`（HybridFlow，Sheng et al., [arXiv:2409.19256](https://arxiv.org/abs/2409.19256)）编程模型
`verl` 将**单控制器（Single-Controller）的编排灵活性**与**多控制器（Multi-Controller）的 SPMD 通信效率**合二为一：

```mermaid
flowchart LR
  subgraph CTRL["Single-Controller Driver (ray_trainer.py)"]
    LOOP["RL Loop: rollout -> reward -> advantage -> update_actor"]
  end

  subgraph WG["Multi-Controller RayWorkerGroup (SPMD on N GPUs)"]
    direction TB
    ACT["ActorRolloutRefWorker<br/>(FSDP2 / Megatron-Core)"]
    SM["ShardingManager<br/>(FSDPVLLMShardingManager / MegatronVLLMShardingManager)"]
    INF["vLLM / SGLang Rollout Engine<br/>(TP_rollout + Sleep/Wakeup)"]
    ACT <-->|"__enter__(): 3D Weight Resharding<br/>__exit__(): Sleep & Offload KV"| SM
    SM <--> INF
  end

  LOOP -->|"dispatch(DataProto) via Ray"| WG
  WG -->|"collect(DataProto)"| LOOP
```

- **单控制器层**（`verl/trainer/ppo/ray_trainer.py`）：主进程像写单机 Python 一样清晰编写 `PPO / GRPO / DAPO / GSPO` 数据流，只通过 `DataProto` 与 `RayWorkerGroup` 交互；
- **多控制器层**（`verl/workers/fsdp_workers.py`、`verl/workers/megatron_workers.py`）：每个 GPU 进程持有独立的分布式计算图，训练与推理内部的 Collective 通信（NCCL AllGather / AllReduce）完全在 Worker 之间点对点并行执行，不经过中心驱动器。

### 2.2 3D-HybridEngine 与 `FSDPVLLMShardingManager` 权重重分片机理
核心代码路径：`verl/workers/sharding_manager/fsdp_vllm.py`（及 Megatron 侧 `megatron_vllm.py`）与 `verl/utils/vllm_utils.py`。

1. **Co-located 零冗余显存复用**：同一批物理 GPU 时分复用给训练与采样：
   - 采样前（`__enter__`）：
     1. 若启用 CPU Offload，先将优化器状态与梯度卸载到宿主机内存；
     2. 唤醒 vLLM 显存池（`vLLM sleep level=1/2` → `wake_up` 分配 KV Cache 与权重槽位）；
     3. **逐层 / 分桶 Gather + Reshard**：对 FSDP2 的 `DTensor`（沿第 0 维跨 `DP` 分片）在**推理 TP 组或局部子组内**按需 `full_tensor()` / `all_gather`，重映射为 vLLM 的列/行切分张量并行格式（例如将 QKV 融合权重拆解或按 `tp_rank` 切片），直接通过 `model.load_weights(...)` 原地拷入 vLLM GPU 显存，**全程零磁盘 I/O、零完整模型冗余常驻**；
   - 采样后（`__exit__`）：
     1. 释放 vLLM KV Cache 与权重显存（`sleep()` + `torch.cuda.empty_cache()`）；
     2. 恢复 FSDP 分片权重与优化器状态，立刻切入前向/反向更新。
2. **微分组对齐（Zero-Redundancy Micro-DP Group）**：
   - 在 3D-HybridEngine（Megatron `TP_t, PP_t, DP_t` → vLLM `TP_g`）中，HybridEngine 构造微数据并行组，使每个推理 TP 组只需从**同一个节点内 NVLink 相连的训练 rank** 聚合权重，避免跨机 InfiniBand 的全量重分布，论文报告权重重分片延迟可压至毫秒–秒级（相对传统跨节点广播降幅达数倍）。

---

## 3. 分离式异步引擎：`OpenRLHF`（Ray + vLLM NCCL Broadcast）

与 `verl` 的 Co-located HybridEngine 相对，`OpenRLHF`（Hu et al., [arXiv:2405.11143](https://arxiv.org/abs/2405.11143)）也广泛支持 **Disaggregated（物理分离）异步架构**：训练 GPU 池（DeepSpeed ZeRO-3 / FSDP）与采样 GPU 池（Ray 管理的 vLLM `AsyncLLMEngine`）各自常驻独立卡组。

### 3.1 NCCL 权重广播链路（`--vllm.sync_backend nccl`）
1. **构建跨池 NCCL 通信组**：由训练侧 Rank 0（或每个 TP/PP 主节点）与全部 vLLM Worker 组成专用 Stateless Process Group；
2. **分桶打包广播（Packed Tensor Broadcast）**：逐层或按固定字节桶（如 256MB–512MB）在训练侧 `AllGather` 收集 ZeRO-3 分片参数 → 直接通过 `ncclBroadcast` 推入 vLLM GPU 显存 → 立即触发原地 `load_weights`；用双 CUDA Stream 重叠打包与广播，避免上千个小张量触发通信内核启动风暴；
3. **Co-located vs Disaggregated 选型边界**：

| 维度 | Co-located HybridEngine (`verl`) | Disaggregated Async (`OpenRLHF` / `AReaL` / `slime`) |
|---|---|---|
| 硬件门槛 | **中小集群（8–32 卡）极高性价比**，无需静态切分训推卡比 | 需要足够卡数（如 16 卡 vLLM + 16 卡 Train）静态配比 |
| 负载不均衡（长尾轨迹） | 同步屏障下，整组需等待最慢一条长轨迹/沙盒结束才切训练 | **彻底消除长尾气泡**，采样池流式生产、训练池按队消费 |
| 权重同步开销 | 机内 NVLink 原地重分片 + Sleep/Wakeup | 跨卡组 NCCL Broadcast（带宽受 IB/RoCE 制约） |
| 策略一致性 | 严格 On-Policy（陈旧度 $\tau=0$） | 引入 Off-Policy 陈旧度（$\tau \ge 1$），必须配套重要性采样修正 |

---

## 4. 异步 Off-Policy Rollout 的陈旧度（Staleness）与训推漂移修正

在多轮工具/沙盒 Agentic RL 中（如 3D/CAD 渲染或 SWE 仓库测试），不同轨迹耗时可相差 10× 以上，采用异步引擎（如 **AReaL** [arXiv:2505.24298](https://arxiv.org/abs/2505.24298)、**OpenRLHF `--train.async_enable`**、**`THUDM/slime`** [arXiv:2602.15763](https://arxiv.org/abs/2602.15763)）几乎是必然选择。但异步采样会同时引入两类分布失配：

1. **版本陈旧度（Policy Staleness）**：轨迹由旧权重 $\pi_{\theta_{t-\tau}}$ 采出（甚至在启用 `partial_rollout` 跨版本续写时，同一条轨迹前半段由 $\theta_{t-2}$、后半段由 $\theta_{t-1}$ 采出），而训练时正在更新 $\pi_{\theta_t}$；
2. **训推引擎数值失配（Inference-Training Engine Mismatch）**：vLLM（FP8/BF16 PagedAttention + 批调度算子）与训练侧（FSDP/Megatron FlashAttention）算出的 $\log \pi_{\mathrm{infer}}(y_t)$ 与 $\log \pi_{\mathrm{train}}(y_t)$ 存在系统性微小偏差，在长序列乘性重要性比率上会被放大。

### 四道工业级稳定防线
1. **队列陈旧度硬上限（Bounded Staleness $\tau_{\max}$）**：在异步队列中显式标注每条轨迹的 `policy_version`，丢弃或重算超过最大陈旧步数（典型 $\tau_{\max} \in [1, 4]$）的样本；
2. **截断重要性采样（TIS / IcePop / CISPO）**：
   - 在策略梯度中显式引入采样策略 $\mu = \pi_{\mathrm{infer}}(\theta_{\mathrm{old}})$ 到当前训练策略 $\pi_\theta$ 的重要性比 $\rho_t = \frac{\pi_\theta(y_t)}{\mu(y_t)}$：
   - **TIS（Truncated Importance Sampling）**：以 $\min(\rho_t, C)$ 截断极端离群权重防止梯度爆炸；
   - **IcePop**（`slime` / GLM-5）：直接将 $\rho_t \notin [0.5, 2.0]$ 的异常离群 token 梯度置零（避免训推数值尖峰引爆一步崩盘）；
   - **CISPO**（MiniMax-M1）：用 stop-gradient 裁剪的 $\mathrm{sg}(\mathrm{clip}(\rho_t))$ 保留受控梯度；
   - **GSPO**：在序列/轮次粒度做几何平均 $s_i(\theta)$ 平滑单 token 引擎浮点抖动，允许直接消费 vLLM 吐出的 `logprobs`；
3. **TITO（Token-In-Token-Out）原生词元直通**：绕开“Token IDs → 文本 decode → 拼回 Chat Template → 重新 tokenize”的有损重分词链路（重分词会导致 BPE 边界漂移，使 $\pi_{\mathrm{infer}}$ 与 $\pi_{\mathrm{train}}$ 在错位 token 上计算比率而直接崩盘）；
4. **训推漂移在线监测红线**：每步持续监控 $\Delta_{\log p} = \left|\log \pi_{\mathrm{train}}^{\mathrm{old}} - \log \pi_{\mathrm{infer}}^{\mathrm{old}}\right|$ 的 $p_{99}$ 分位；在我们的 3D `Repair-RL` 探针 P3 门禁中锁定 **$p_{99}(|\Delta_{\log p}|) < 0.10$**，一旦越线先排查 TITO 与 RoPE/YaRN 配置一致性，严禁盲目调小学习率掩盖。

---

## 5. 嫁接验证实验：8×H100 上 `verl` FSDP → vLLM 权重同步剖析与时间线火焰图

### 实验目标
定量定位单机 `8×H100 NVLink` 节点运行多轮 CadQuery / 代码 RL（`Qwen3-8B` / `Qwen3.5-9B`，`FSDP2 + vLLM TP=2/4`）时，每个 RL Step 中四个阶段的真实时间占比与显存水位：
1. **Stage A — Rollout Generation**（vLLM 多轮推理 + 沙盒 OCCT 校验等待）；
2. **Stage B — Weight Resharding & Sync**（`FSDPVLLMShardingManager.__enter__` 内 FSDP `AllGather` + DTensor 切分 + vLLM `load_weights` 的 NCCL 耗时）；
3. **Stage C — Old/Ref Logprob Forward**（校验是否可用 GSPO / TITO 省去重算）；
4. **Stage D — Actor Backward & Optimizer Step**（FSDP `ReduceScatter` + CPU Offload 换入换出）。

### 可复现 Profiling 协议（`torch.profiler` + NVTX + Nsight Systems）
1. **代码埋点**：在 `verl/workers/sharding_manager/fsdp_vllm.py` 的 `__enter__` / `__exit__`、`generate_sequences` 与 `update_actor` 处插入 `torch.cuda.nvtx.range_push/pop` 与 `torch.cuda.Event(enable_timing=True)` 精确计时；
2. **两级采集命令**：
   - **PyTorch Trace（生成 Perfetto / Chrome 火焰图）**：对第 3–5 步（跳过 warmup JIT）包裹 `torch.profiler.profile(activities=[CPU, CUDA], record_shapes=True, profile_memory=True)`，导出 `trace_step3.json` 在 `ui.perfetto.dev` 中直接观察 `ncclKernel_AllGather_*` 与 `vLLM load_weights` 是否存在串行空洞；
   - **Nsight Systems（核验 NVLink 带宽利用率）**：
     ```bash
     nsys profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true \
       --capture-range=nvtx --nvtx-capture="rl_step_3" \
       -o verl_8xh100_reshard_step3 \
       python3 -m verl.trainer.main_ppo ...
     ```
3. **关键对照变量**：
   - `vLLM TP=1` vs `TP=2` vs `TP=4` 对权重重分片耗时与长序列 Rollout 吞吐的帕累托前沿；
   - `param_offload=True` vs `False`、`optimizer_offload=True` vs `False` 在 `8×H100 80GB` 上的显存峰值与步时间差；
   - 同步 `Co-located (8 卡复用)` vs 半分离 `4 卡 vLLM + 4 卡 FSDP` 在多轮沙盒长尾分布下的端到端 `tokens/s` 对比。
4. **验收指标**：输出每个阶段的毫秒级拆分表（目标权重同步 `< 5%` 单步耗时）、有效 NVLink 带宽（`GB/s`）及优化前后的时间线火焰图对比。

# 03 · Distributed RL Systems & Weight Resharding Architecture

> Dissects the distributed systems stack behind long-context multi-turn SFT and asynchronous Agentic RL: ZeRO-3 / FSDP2 `DTensor` memory-communication accounting, Megatron 4D parallelism (`TP/SP/PP/CP`), co-located 3D weight resharding (`verl` HybridEngine), disaggregated async rollout pools, and staleness control.

---

## 1. Training Parallelism Accounting: FSDP2 & 4D Context Parallelism

For a model with $\Psi$ parameters trained in mixed precision (BF16 weights & gradients + FP32 master weights & AdamW first/second moments), unsharded static memory is **$16\Psi$ bytes** ($2\Psi + 2\Psi + 4\Psi + 8\Psi$).

### 1.1 ZeRO-3 / PyTorch FSDP2 (`DTensor`)
- **Static memory**: Sharding parameters, gradients, and optimizer states across $N_{\mathrm{DP}}$ ranks reduces static memory per GPU to $\frac{16\Psi}{N_{\mathrm{DP}}}$.
- **Communication volume**: Forward `AllGather` ($\Psi$) + backward `AllGather` ($\Psi$) + gradient `ReduceScatter` ($\Psi$) totals **$3\Psi$** per step ($1.5\times$ DDP's $2\Psi$).
- **FSDP2 advantage**: Representing each parameter natively as a dim-0 sharded `DTensor` (rather than FSDP1's concatenated `FlatParameter`) eliminates copy-reshaping overhead, composes cleanly with `torch.compile`, and enables direct per-tensor slicing into inference `TP` views.

### 1.2 Long-Sequence Parallelism (`128K--256K` Contexts)
At long sequence lengths $S$, activation memory dominates static weights, requiring 4D parallelism (**TP + SP + PP + CP**):

| Dimension | Partitioned Object | Primary Collective | Trade-Off & Boundary |
|---|---|---|---|
| **TP + SP** | Linear weights; LayerNorm/Dropout along sequence | `AllGather` + `ReduceScatter` (2x fwd, 2x bwd) | Requires intra-node NVLink (`TP <= 8`); high cross-node latency |
| **PP** | Layer blocks across pipeline stages | Point-to-point `Send/Recv` | Low bandwidth for cross-node scaling; requires 1F1B / Virtual-PP to bound bubble fraction |
| **CP · Ring Attention** (`arXiv:2310.01889`) | Sequence length across $N_{\mathrm{CP}}$ ranks | Ring P2P K/V block passing overlapped with FlashAttention | No head-divisibility constraint (works with low-KV-head GQA); requires zig-zag causal load balancing |
| **CP · DeepSpeed-Ulysses** (`arXiv:2309.14509`) | Sequence-sharded -> head-sharded around attention | Two `All-to-All` collectives per layer | Constant per-rank comm volume as $S$ and $N_{\mathrm{CP}}$ co-scale; constrained by `num_kv_heads >= N_CP` |

**Long-sequence systems checklist**:
1. **Chunked / fused linear cross-entropy**: Materializing full FP32 logits of shape $[B, S, V]$ for large vocabularies ($V > 150\text{K}$) at $S = 128\text{K}+$ consumes tens of gigabytes; fused chunked CE reduces LM-head peak memory below `4--6 GiB`.
2. **Packed-sequence state isolation**: When packing variable-length trajectories without padding, verify `cu_seqlens` boundaries propagate into every attention, causal-conv1d, and recurrent linear-attention kernel so state never leaks across packed episodes.

---

## 2. Co-Located 3D Weight Resharding (`verl` / HybridFlow)

Online RL requires both high-throughput autoregressive decoding (PagedAttention + continuous batching in `vLLM` / `SGLang`) and memory-efficient backward passes (`FSDP2` / `Megatron`). Disk checkpoint round-trips between the two are prohibitively slow.

```mermaid
flowchart LR
  subgraph CTRL["Single-Controller Driver"]
    LOOP["RL Step: rollout -> verify -> advantage -> actor_update"]
  end

  subgraph WG["Multi-Controller RayWorkerGroup (SPMD GPUs)"]
    direction TB
    ACT["Trainer Worker (FSDP2 / Megatron)"]
    SM["ShardingManager (3D Reshard + KV Sleep/Wake)"]
    INF["Rollout Engine (vLLM / SGLang TP)"]
    ACT <--> SM
    SM <--> INF
  end

  LOOP -->|"dispatch batch"| WG
  WG -->|"collect trajectories"| LOOP
```

### Zero-Disk In-Memory Resharding Lifecycle (`arXiv:2409.19256`)
1. **Transition to Rollout (`__enter__`)**:
   - Offload optimizer states to pinned host RAM (if configured) and wake the inference allocator (`wake_up()`).
   - Gather FSDP2 `DTensor` shards layer-by-layer (or within NVLink-local micro-DP groups in 3D-HybridEngine), slice directly into the inference engine's tensor-parallel layout, and load weights in-place in GPU memory.
2. **Transition to Training (`__exit__`)**:
   - Put the rollout engine to sleep (`sleep()`), releasing KV cache pages, and immediately resume sharded forward/backward updates.

---

## 3. Co-Located vs Disaggregated Asynchronous Architectures

Multi-turn tool and sandbox trajectories exhibit heavy-tailed wall-clock durations (`10x+` variance across container builds, test suites, or renders), motivating disaggregated async pools (`OpenRLHF`, `AReaL` `arXiv:2505.24298`, `slime` `arXiv:2602.15763`):

| Dimension | Co-Located HybridEngine | Disaggregated Async Pool |
|---|---|---|
| **Cluster footprint** | Optimal on `8--32` GPUs (100% GPU reuse across phases) | Splits dedicated rollout GPUs and trainer GPUs (or dynamically borrows idle ranks) |
| **Long-tail sandbox skew** | Synchronous barrier waits for slowest trajectory in batch | **Eliminates straggler bubbles** via streaming rollout queues |
| **Weight sync path** | Intra-node NVLink reshard + KV sleep/wake | Packed NCCL broadcast / RDMA delta sync across pools |
| **Policy consistency** | Strictly on-policy ($\tau = 0$) | Bounded off-policy staleness ($\tau \ge 1$); requires IS / TIM correction |

---

## 4. Four Stability Invariants for Asynchronous Agentic RL

1. **Bounded Policy Staleness ($\tau_{\max}$)**: Tag every trajectory segment with the generating `policy_version` and discard or recompute rollouts exceeding $\tau_{\max} \in [1, 4]$ update steps.
2. **Strict Token-In-Token-Out (`TITO`)**: Pass raw `token_ids` and `rollout_logprobs` directly from the inference engine into the trainer buffer. Never decode responses back to strings and re-tokenize via chat templates—BPE boundary shifts misalign token positions and corrupt importance ratios.
3. **Infrastructure Fault Isolation**: Distinguish deterministic agent code errors from sandbox infrastructure faults (container daemon timeout, host OOM, network reset). Drop or resample `infra_error` episodes (`None`) rather than assigning `0.0` reward, which artificially shifts group baselines.
4. **Online Log-Prob Mismatch Telemetry**: Continuously monitor $p_{99}\!\left(\left|\log \pi_{\mathrm{train}}^{\mathrm{old}} - \log \pi_{\mathrm{infer}}^{\mathrm{old}}\right|\right) < 0.10$ at step 0 and throughout training before tuning learning rates.

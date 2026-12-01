# 源码精读笔记：Hugging Face TRL `GRPOTrainer` 核心损失与超参映射

- **目标源码**：`huggingface/trl` — `trl/trainer/grpo_trainer.py` & `trl/trainer/grpo_config.py`
- **对照自实现**：[`lab/grpo_losses.py`](../../lab/grpo_losses.py)（183 行纯 PyTorch 对齐版）
- **整理日期**：`2026-12-02`

---

## 1. 为什么先读 `TRL` 的 `GRPOTrainer`？

`TRL` 的 `GRPOTrainer` 是最容易单卡/小集群快速验证算法变体的参考实现：它把过去一年最关键的几个 GRPO 改进（`Dr.GRPO`、`DAPO`、`BNPO`、`CISPO`、`SAPO`、非对称 `Clip-Higher`、`group/batch/none` 优势缩放）收敛到了同一份 `compute_loss` 里。读透这 200 行左右的损失聚合与 mask 逻辑，能避免 80% 的低级实现 bug。

---

## 2. 关键配置开关与数学语义对照

| `GRPOConfig` 参数 | 主要取值 | 底层行为与数学含义 | 实战避坑要点 |
|---|---|---|---|
| `loss_type` | `"dapo"`（新版默认）<br>`"dr_grpo"`<br>`"grpo"`<br>`"bnpo"` / `"cispo"` / `"sapo"` | • `"grpo"`：先每条序列内除 `\|y_i\|`，再跨样本平均（含长度偏差）<br>• `"dapo"`：除以**全局梯度累积 batch 内全部有效 token 总数**<br>• `"dr_grpo"`：除以固定常数 `B * max_completion_length` | 跑推理/代码任务尽量避开旧 `"grpo"`，优先 `"dapo"` 或 `"dr_grpo"`；多步梯度累积时注意分母必须是**跨 micro-batch 的全局 token 总数**而非单 micro-batch 各自平均！ |
| `scale_rewards` | `"group"` / `"batch"` / `"none"` (`False`) | 控制奖励归一化分母：组内 std / 全局 batch std / 不除 std | 稀疏高难任务（如 8 过 1）用 `"group"` 易放大噪声，优先 `"none"`（Dr.GRPO）或 `"batch"` |
| `epsilon` / `epsilon_high` | 默认 `0.2` / `None`（常用 `0.28`） | 重要性比率裁剪区间 `[1 - epsilon, 1 + epsilon_high]` | 不设 `epsilon_high` 时自动退回对称裁剪；开启 `0.28` 可显著缓解低概率探索词元过早被截断导致的熵塌缩 |
| `beta` | 默认 `0.0`（纯 RLVR）或 `0.01~0.04` | 非零时启用逐 token 反向 KL 惩罚（Schulman `k3` 无偏非负估计量）并记录 `kl` 指标 | 长程开放代码/视觉审美任务建议保留小 `beta`（`0.01`）防风格/通用能力漂移；注意对 `ref_logp - logp` 做 clamp 防 `exp` 溢出 |
| `num_iterations` ($\mu$) | 默认 `1`（纯 on-policy）或 `2~4` | 同一批 rollout 数据反复更新的 inner epochs 次数 | $\mu = 1$ 时前向 `old_logp == logp`，PPO clip 不会触发；只有 $\mu > 1$ 或异步采样时 `epsilon / epsilon_high` 才真正生效 |

---

## 3. 读源码时最容易忽略的 4 个实现细节

1. **Completion Mask 截断边界**：必须只对模型实际生成的 assistant completion token 置 `1`，严格排除 prompt、padding 以及多轮场景里的环境工具输出（observation）与系统注入消息；若漏掉工具返回 mask，等于拿环境报错文本做策略梯度！
2. **梯度累积与 Token 归一化的耦合坑**：如果用 `"dapo"` 模式却在每个 micro-batch 内部各自除以 `local_tokens` 再平均，长样本多的 micro-batch 与短样本多的 micro-batch 权重仍不相等；必须先在全局累积步统计 `num_items_in_batch` 作为统一分母。
3. **Zero-Variance 组处理**：全对或全错组满足 `std == 0`，若 `centered / (std + 1e-4)` 分子本来就是 0，虽不会产生 NaN，但会白白占掉有效 batch 分母；DAPO 动态采样或有效组过滤能显著提升每步更新信噪比。
4. **`old_logprobs` 来源**：多轮或大吞吐场景用 vLLM 采样时，需核对训练侧重算的 `old_logp` 与推理侧 `rollout_logprobs` 之间的 $p_{99}(|\Delta\log p|)$，偏差过大时优先排查 chat template 重分词问题。

---

## 4. 配套本地验证

本仓 [`lab/grpo_losses.py`](../../lab/grpo_losses.py) 已把上述 6 种模式（`grpo / dr_grpo / dapo / gspo / gspo_token / cispo`）与 3 种缩放（`group / batch / none`）及 Schulman `k1/k2/k3` 浓缩为 183 行纯 PyTorch，可直接跑 [`tests/test_grpo_losses.py`](../../tests/test_grpo_losses.py) 与 [`lab/run_grpo_length_entropy_demo.py`](../../lab/run_grpo_length_entropy_demo.py) 逐项验证梯度行为。

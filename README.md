# agentic-rl-playbook

> 面向 **视觉代码（3D / 2D / CAD）与结构化文档（PPTD）长程 Agent** 的后训练算法、分布式训推系统、多轮防 Reward Hacking 奖励设计与统计评测实战手册及轻量 PyTorch 代码靶场。

> 伴生公开工程：[`3d-animation-research-notes`](https://github.com/ZhuojuLi/3d-animation-research-notes)（3D/2D/CAD 后训练研究与受控实验） · [`ppt-agent-harness`](https://github.com/ZhuojuLi/ppt-agent-harness)（PPTD 结构化文档 Agent、真实视觉越界门禁与双层 Harness） · 主页：[zhuojuli.github.io](https://zhuojuli.github.io/)

---

## 为什么构建这个仓库

在把 3D/CAD 代码生成和 PPTD 受控局部编辑从“离线轨迹蒸馏 + 全参 SFT + 确定性回归评测”推进到**在线多轮 Agentic RLVR（`verl`）**的过程中，有四块核心底座必须既推导透数学机理、读透开源框架源码，又能在最小可复现靶场上逐项验证：

```mermaid
flowchart LR
  P1["01 · 策略梯度与 RLVR 数学底座<br/>REINFORCE / PPO / DPO / GRPO<br/>Dr.GRPO / DAPO / GSPO / CISPO<br/>Schulman k3 KL · TRL 源码"]
  P2["02 · 分布式训推一体与长序列通信<br/>FSDP2 / Megatron TP·PP·CP<br/>verl 3D-HybridEngine Resharding<br/>OpenRLHF Ray · 异步陈旧度修正"]
  P3["03 · 多轮信用分配与安全沙盒<br/>ORM vs PRM · PBRS 策略不变性<br/>PhyCAD HBA 分层保序<br/>容器隔离与防 Reward Hacking"]
  P4["04 · 统计严谨性与合成课程自演化<br/>无偏 pass@k · RLVR 锐化警钟<br/>聚类成对 Bootstrap + Holm 校正<br/>失败聚类 + SPICE 文档锚定自博弈"]
  P5["05 · 工程落地路线图<br/>3D/CAD verl Repair-RL<br/>× PPTD 混合过程奖励层"]

  P1 --> P5
  P2 --> P5
  P3 --> P5
  P4 --> P5
```

---

## 文档导航（四大技术支柱 + 工程路线）

| 模块 | 核心推导与源码解剖 | 对应仓库验证实验 |
|---|---|---|
| **[01 · 策略梯度与现代推理优化数学底座](docs/01-policy-gradient-and-rlvr-math.md)** | REINFORCE 方差与基线无偏证明；PPO/GAE；DPO 隐式奖励与离线分布偏移；GRPO 长度/难度偏差；Schulman `k1/k2/k3` 无偏非负证明；Dr.GRPO、DAPO（Clip-Higher/动态采样）、GSPO/GSPO-token、CISPO；Hugging Face `TRL` `GRPOTrainer` 源码开关对照 | [`lab/grpo_losses.py`](lab/grpo_losses.py)（183 行纯 PyTorch）+ [`lab/run_grpo_length_entropy_demo.py`](lab/run_grpo_length_entropy_demo.py) 复现长度膨胀与 Clip-Higher 熵保持 |
| **[02 · 分布式训推一体与长序列通信架构](docs/02-distributed-rl-systems-and-long-context.md)** | ZeRO-3 / FSDP2 `DTensor`；Megatron 4D 并行与 Ring Attention vs DeepSpeed-Ulysses（含 Hybrid GDN `cu_seqlens` packing 避坑）；`verl`（HybridFlow）单+多控制器与 `FSDPVLLMShardingManager` 3D 权重重分片；`OpenRLHF` Ray NCCL 广播；异步 Off-Policy 陈旧度（AReaL / TIS / IcePop / TITO） | `8×H100` `verl` FSDP → vLLM NCCL 权重同步剖析与 Nsight / Perfetto 时间线火焰图协议 |
| **[03 · 多轮信用分配、奖励塑形与安全沙盒](docs/03-multi-turn-credit-reward-shaping-and-sandbox.md)** | ORM vs PRM 偏差—方差权衡；**Ng et al. (1999) 潜在函数奖励塑形（PBRS）望远镜求和不变性证明**；Step-GRPO / GiGPO / PhyCAD HBA 分层保序优势；`--network=none` / cgroups v2 / 外置只读判分器容器安全基线；Anthropic 生产 RL 黑客与接种提示 | [`lab/reward_shaping_audit.py`](lab/reward_shaping_audit.py) 验证 PBRS 封死循环刷分 + HBA 跨层保序 + `ppt-agent-harness` 5 类对抗作弊零漏检拦截 |
| **[04 · 长程评测统计严谨性与合成课程自演化](docs/04-eval-statistics-and-auto-curriculum.md)** | Codex 无偏 `pass@k` 推导与防溢出算法；`pass@1` 锐化 vs 大 $k$ `pass@k` 探索收窄（Yue et al. 2025）；仓库家族聚类成对 Bootstrap CI、精确符号翻转置换检验与 Holm-Bonferroni FWER 校正；失败聚类与 **SPICE** 文档锚定自博弈课程 | [`lab/eval_stats.py`](lab/eval_stats.py) 统计工具库 + 留出仓库修复 `pass@1 / pass@8 / pass@32` 解空间多样性诊断协议 |
| **[05 · 工程落地路线图（3D/CAD × PPTD）](docs/05-applied-roadmap-visual-code-and-pptd.md)** | 两大伴生仓库的实证基线盘点、统一四层 Agentic RL 技术底座、Phase 0–3 分阶段 Go/No-Go 探针门禁 | 衔接 CadQuery `verl` 短程 Repair-RL 与 PPTD 混合过程奖励层 |

---

## 轻量可复现代码靶场（`lab/` + `tests/`）

| 文件 | 行数 / 依赖 | 验证的核心性质 |
|---|---|---|
| [`lab/grpo_losses.py`](lab/grpo_losses.py) | 183 行 · 纯 PyTorch | `schulman_kl(k1/k2/k3)`、`compute_advantages(group/batch/none)`、`grpo / dr_grpo / dapo / gspo / gspo_token / cispo` 统一损失 |
| [`lab/run_grpo_length_entropy_demo.py`](lab/run_grpo_length_entropy_demo.py) | 纯 PyTorch | 自回归策略对照实测：复现 Vanilla GRPO 长度膨胀 vs Dr.GRPO/DAPO 抑制及 Clip-Higher 探索保留 |
| [`lab/eval_stats.py`](lab/eval_stats.py) | 零外部依赖（Python 标准库） | 无偏 `pass@k`、聚类成对 Bootstrap CI、精确/MC 成对符号翻转检验、Holm-Bonferroni 校正、锐化 vs 扩容诊断 |
| [`lab/reward_shaping_audit.py`](lab/reward_shaping_audit.py) | 零外部依赖（Python 标准库） | PBRS 望远镜求和抗环路刷分、PhyCAD HBA 严格跨层保序、PPTD 5 类对抗 Reward Hacking 零漏检审计 |

### 快速运行与实测结果

```bash
# 1) 运行统计与奖励审计单元测试（9 passed，仅需 Python 标准库 + pytest）
PYTHONPATH=. pytest -v tests/test_eval_stats.py tests/test_reward_shaping_audit.py

# 2) 运行纯 PyTorch GRPO/Dr.GRPO/DAPO/GSPO 数学不变量单元测试（7 passed，需 PyTorch）
PYTHONPATH=. python3 tests/test_grpo_losses.py

# 3) 运行自回归长度偏差与 Clip-Higher 熵保持对照实验（seed=2026，需 PyTorch）
PYTHONPATH=. python3 lab/run_grpo_length_entropy_demo.py
```

`lab/run_grpo_length_entropy_demo.py`（`seed=2026`，PyTorch `2.6.0`）实测对照输出：

| Variant | Wrong E[Len] (Init → Final) | Strategy Entropy (Init → Final) | Valid Prob | Rare-Alt Valid Prob |
|---|---:|---:|---:|---:|
| `grpo`（样本级 $1/\|y_i\|$ + 组内 `std` + 对称 `0.20`） | `6.00` → **`38.66`** *(错误回复长度膨胀 6.4×)* | `0.835` → `0.235` | `0.9962` | `0.0541` |
| `dr_grpo`（常数 $L_{\max}$ + 去 `std` + 对称 `0.20`） | `6.00` → **`16.19`** *(膨胀砍半以上)* | `0.835` → `0.246` | `0.9982` | `0.0621` |
| `dapo`（全局 token 均值 + 动态过滤 + `Clip-Higher 0.28`） | `6.00` → **`16.42`** | `0.835` → **`0.264`** *(最高熵保留)* | **`0.9996`** | **`0.0730`** *(较 GRPO `+34.9%`)* |

---

## 诚实边界说明

- **本仓库已运行验证的内容**：全部 4 个核心数学与系统模块的推导笔记、16 项离线单元测试（含 PyTorch 梯度/无偏性/HBA 保序/PBRS 不变性/无偏 `pass@k` 与 Holm 校正），以及自回归合成环境下的 GRPO vs Dr.GRPO vs DAPO 长度与熵漂移对照实验。
- **尚未在本仓库运行的大规模 GPU 实验**：`8×H100` 上真实 `verl` 多轮 CadQuery RLVR 训练与 Nsight 火焰图采集、`ppt-agent-harness` 真模型在线 PRM 更新、以及 `192 H100-hour` 留出仓库修复 `pass@1/8/32` 曲线均已按 Go/No-Go 门禁规格化为可执行实验协议，待对应算力窗口启动后以实测数据回填，绝不预支未跑通的结论。

## License

Apache-2.0（见 [LICENSE](LICENSE)）。

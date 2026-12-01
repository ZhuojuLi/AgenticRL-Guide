# 05 · 工程落地路线图：从确定性验证环境到在线 Agentic RL（3D/CAD × PPTD）

> 本文汇总两大姊妹公开仓库（[`3d-animation-research-notes`](https://github.com/ZhuojuLi/3d-animation-research-notes) 与 [`ppt-agent-harness`](https://github.com/ZhuojuLi/ppt-agent-harness)）已沉淀的确定性验证与后训练工程资产，拆解从“离线蒸馏/SFT 与评测回放”跃迁到“在线多轮策略梯度（`verl` RLVR）与防 Hacking 混合过程奖励”的统一技术演进路线。

---

## 1. 统一技术范式：两条工程线共享同一套 Agentic RL 底座

视觉代码生成（3D Three.js / Blender / 2D Web / CadQuery）与结构化文档编辑（PPTD）看似分属两个应用领域，但在后训练算法与系统工程上抽象为**完全同构的四层架构**：

```mermaid
flowchart TB
  subgraph ENV["Layer 1 · 可验证隔离沙盒 (Verifiable Sandbox)"]
    E1["3D / CAD: OCCT BRepCheck + 干涉 0mm³ + --probe + 无头渲染"]
    E2["PPTD: 元素级 IR 往返 + LibreOffice/Poppler 真实像素越界与遮挡"]
  end

  subgraph REW["Layer 2 · 分层保序与防 Hacking 奖励层 (Anti-Hacking Reward)"]
    R1["硬门禁优先定层 L0–L3（零 VLM 调用，物理隔离防篡改）"]
    R2["步级势能差 PBRS（Δ违例 + 未授权区域零扰动，杜绝删字/循环刷分）"]
    R3["仅 L3 幸存样本触发异族 VLM 有界 Rubric 居中秩（α=0.25，不击穿硬顺序）"]
  end

  subgraph OPT["Layer 3 · 策略优化与分布式训推 (verl / FSDP2 + vLLM)"]
    O1["短程 Repair-RL (≤8–12 轮, ≤64K) · Dr.GRPO / DAPO Clip-Higher / GSPO-token"]
    O2["TITO 词元直通 + IcePop / TIS 训推对齐 + 10% 通用锚点防行为遗忘"]
  end

  subgraph EVAL["Layer 4 · 严格统计评测与自演化课程 (Eval & Curriculum)"]
    V1["无偏 pass@1/8/32 + 聚类成对 Bootstrap + Holm 校正 + 策略熵监控"]
    V2["失败轨迹聚类 + SPICE 式信息不对称自演化难例池"]
  end

  ENV --> REW --> OPT --> EVAL
  EVAL -->|"能力边界新题 / 失败回归用例"| ENV
```

---

## 2. 两大伴生仓库的现状基线与演进切口

| 伴生公开仓库 | 已沉淀的工程与实证基线（事实核验口径） | 当前能力边界 | 下一阶段高价值演进切口 |
|---|---|---|---|
| **[`3d-animation-research-notes`](https://github.com/ZhuojuLi/3d-animation-research-notes)**<br>*(191 份公开研究笔记、42 篇单篇精读与受控实验报告)* | • Blender / Three.js / 2D Web / CadQuery 分层任务规格与防作弊验收规范；<br>• 9B 受控实证（`4×H100`）：`256K Native + HCPF-Lite` 全参 SFT + 零样本 `Static YaRN 1.5×` 在吞吐（`+52.6%`）、显存与 `>256K` NLL 上全面反杀硬训 `384K`；<br>• 揭示 Hybrid GDN 架构全参不可被 LoRA 替代机理（NLL 降幅 `+40%`）；<br>• 实证 `0%` 通用数据触发 `agent_swe_tool` 塌缩至 `0/8`，`10%` 五域通用锚点填尾隙 `0` 增量 pack 恢复至 `8/8`（总通过 `67.5% → 77.5%`）；<br>• 严格证伪有界 Loss 加权与 `reasoning_effort=medium` 降超时直觉。 | 已实测落地以教师轨迹蒸馏、长程全参 SFT 与配对消融为主；已完成分层保序 `Stage 3 Repair-RL`（`GSPO-token` + 三道 48h 准入探针）的算法与工程设计，但尚未在 `verl` 上大规模跑通模型自我探索的多轮在线策略梯度循环。 | 以 **CadQuery 短程修复（`≤8–12` 轮）** 为先导，将 OCCT 拓扑/干涉/连通性/`--probe` 封装为高速无头沙盒 RLVR 奖励（仅 `ok==True` 幸存件补渲染），在 `verl` 上先通 P1–P3 探针再实测多轮在线 **Dr.GRPO / DAPO / GSPO**，并监控 `pass@1/8/32` 与策略熵。 |
| **[`ppt-agent-harness`](https://github.com/ZhuojuLi/ppt-agent-harness)**<br>*(全开源可复现代码、658 项离线测试)* | • 内层编辑 Agent + **PPTD 元素级结构化双向渲染引擎**与外层 Evidence Harness 彻底解耦；<br>• 支持新建、扩页、缩页、换主题、脏稿重塑与元素级局部编辑；<br>• PDF/页面图真实渲染视觉越界、遮挡与容器归属硬门禁；<br>• 固定回归集、并发 A/B `replay.py` 评测与三组件 PPT-RSI 实验基线（`500 + 158` 项离线单测 + 创建链冻结守卫）。 | 外层门禁与三组件 RSI 目前聚焦于评测回归与离线架构验证（尚未在盲测集跑完真模型自动搜索），尚未转化为驱动模型权重更新的步级过程奖励与在线策略优化信号。 | 构建 **“步级 PBRS 确定性门禁差值 + 未授权区域保真（防删字/误改 hack）+ 仅过硬检触发的终局有界 VLM Rubric”** 混合奖励层；先跑通 5 类对抗性作弊零漏检审计，再接入离线 PRM / Best-of-N 与多轮局部编辑 RL。 |

---

## 3. 分阶段可执行里程碑（先验证探针，再放量算力）

| 阶段 | 载体与算力预算 | 核心交付物 | Go / No-Go 硬门禁 |
|---|---|---|---|
| **Phase 0 · 算法与统计底座** *(本仓库已完成)* | CPU / 单卡 | `lab/grpo_losses.py`（<200 行纯 PyTorch GRPO/Dr.GRPO/DAPO/GSPO/CISPO）、`lab/eval_stats.py`、`lab/reward_shaping_audit.py` 与全量 `pytest` | 全部数学不变量单测通过；复现 GRPO 长度膨胀与 Dr.GRPO/DAPO 修正曲线 |
| **Phase 1 · 奖励抗黑客与信号密度探针** | CPU + 推理卡（~10–24h） | ① `ppt-agent-harness` 5 类对抗作弊样本审计；② CadQuery 短程修复题池 P1 信号密度探针（$G=8$）与 P2 异族裁判扰动探针 | 对抗作弊拦截率 `100%`；CadQuery 非死组率 `≥ 60%`、沙盒 `infra_error < 5%`；异族裁判识别退化件 `≥ 85%` |
| **Phase 2 · `verl` 8×H100 通信剖析与 30 步微型 RLVR** | `8×H100`（~24–48h） | `FSDPVLLMShardingManager` NCCL 重分片火焰图；CadQuery 30 步微型多轮 Dr.GRPO / DAPO / GSPO 实测曲线 | 权重同步占比 `< 5%`；训推 `p99(|Δlogp|) < 0.10`；策略熵降 `< 30%`；确定性层级 $L$ 均值单调上升 |
| **Phase 3 · 留出集 `pass@1/8/32` 统计审计与课程闭环** | 留出评测集 | `Base vs SFT vs RL` 的 `pass@1/8/32` 曲线、聚类成对 Bootstrap 95% CI、Holm 校正 $p$ 值与失败簇自动课程生成 | `pass@1` 显著提升（Holm 校正 $p < 0.05$）且 `pass@32` 未出现严重探索塌缩 |

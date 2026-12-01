# 实战手记：把 Agentic RL 嫁接到视觉代码（3D/CAD）与结构化文档（PPTD）环境

> 这篇手记记录的是我在做两个具体工程方向——[`3d-animation-research-notes`](https://github.com/ZhuojuLi/3d-animation-research-notes)（3D/2D/CAD 视觉代码后训练）与 [`ppt-agent-harness`](https://github.com/ZhuojuLi/ppt-agent-harness)（PPTD 文档生成与局部编辑）——时，对“如何从离线 SFT / 确定性回归评测平稳过渡到在线多轮 RL”的真实思考、已验证边界与后续实验草图。

---

## 1. 两条线背后共同的 RL 抽象

表面上看，写 Blender / Three.js / CadQuery 代码和编辑存量 PPT 是两类完全不同的任务；但一旦把它们放进 MDP 视角，会发现两者撞上的几乎是**同一套瓶颈**：

```mermaid
flowchart TB
  subgraph ENV["1 · 确定性可验证沙盒"]
    E1["3D / CAD: OCCT 拓扑/干涉 0mm³ + --probe 参数响应 + 无头渲染"]
    E2["PPTD: 元素级 IR 往返 + LibreOffice/Poppler 真实页面图越界与遮挡"]
  end

  subgraph REW["2 · 硬门禁优先的分层与势能奖励"]
    R1["硬门禁定层 L0–L3（0 次 VLM 调用，物理隔离防篡改）"]
    R2["步级 PBRS 势能差（Δ违例 + 未授权区域保真，封死删字/环路刷分）"]
    R3["仅 L3 幸存件触发异族 VLM 有界居中秩（α=0.25，不击穿硬顺序）"]
  end

  subgraph OPT["3 · 短程在线策略优化"]
    O1["短程 Repair-RL（≤8–12 轮）· Dr.GRPO / DAPO / GSPO-token"]
    O2["TITO 词元直通 + IcePop / TIS 训推对齐 + 通用锚点防行为遗忘"]
  end

  subgraph EVAL["4 · 统计审计与课程回流"]
    V1["无偏 pass@1/8/32 + 聚类成对 Bootstrap + Holm 校正 + 熵监控"]
    V2["失败签名聚类 + SPICE 式信息不对称难例构造"]
  end

  ENV --> REW --> OPT --> EVAL
  EVAL -->|"能力边界新题 / 失败用例"| ENV
```

---

## 2. 从已有 SFT 实证里学到的几条“开 RL 前必守的底线”

在真正把卡烧进在线 RL 之前，前期的受控 SFT 消融已经帮我们排掉了几个大雷（详细记录见 [`3d-animation-research-notes`](https://github.com/ZhuojuLi/3d-animation-research-notes) 的 `exp-24h-20261129` 与 `exp-9b-loss-weight` 报告）：

1. **底座长度与调参方式先验真，再谈 RL**：
   - 在 `4×H100` 上的 `Qwen3.5-9B` 严格同监督 token 预算对照中，`256K Native + HCPF-Lite` 全参 SFT + 推理期零样本挂载 `Static YaRN 1.5×`，在吞吐（`+52.6%`）、显存（`-20.25 GiB`）和 `>256K` 验证 NLL 上全面反超直接 `384K` 训练；
   - Hybrid GDN（75% GatedDeltaNet）模型上，全参 SFT 的验证 NLL 降幅比 LoRA 高 `+40%`（耗时仅多 `7.8%`），因为 LoRA 改不动递归衰减核心参数 `A_log / dt_bias / conv1d`。
2. **离线 NLL 会撒谎，“隐蔽行为遗忘”必须靠 Live 任务拦**：
   - `0%` 通用数据训出的 3 组模型虽然通用验证集 NLL 都低于 Base，但在 40 题 Live 生成里 `agent_swe_tool` 全部塌缩至 `0/8`；
   - 核验 GDN `cu_seqlens` 多文档隔离无泄漏后，把 `10%` 五域通用锚点塞进打包尾隙（**`0` 增量 pack**），既保留了 `99.6%` 3D NLL 收益，又把 `agent_swe_tool` 拉回 `8/8`、通用总通过率反超 Base `+10.0 pp`。这也和 `BlenderFORGE` 论文里“不混通用锚点跑多轮 3D RL 反跌 `-3.0 pp`”的发现完全吻合。
3. **验证器有漏洞时开在线 RL = 免费培养 Reward Hacker**：
   - 审查现行检查器时抓出了典型漏洞：如 `cad_inspect.py` 布尔求交 `!IsDone()` 静默 `continue` 放行、`verify_xhs_output.cjs` 未冻结 `rAF` 时钟、2D 检查脚本遗留 `data-allow-clip` 豁免等；
   - 这些在离线 SFT 里只是偶发噪声，但在几百步在线 RL 里会被策略迅速放大成 90%+ 的作弊率——所以必须**先修验证器 + 跑对抗作弊测试，再开在线训练**。
4. **敢于把阴性结果留档，不把直觉当结论**：
   - 9B 有界样本 Loss 加权 Mini-A/B 未显示收益（NLL `+0.0014`，真实技术通过 `0/12 vs 0/12`）；`reasoning_effort=medium` 同样被证伪无法根治 `core20` 超时（单轮 `<think>` 仍飙至 `100K` 字符）。把无效直觉早早证伪，才能把算力集中在真正有效的变量上。

---

## 3. 接下来两块优先落地的实验切口

### 切口 A：CadQuery 短程修复（`≤8–12` 轮）上的 `verl` 在线 RLVR
- **为什么不直接从零跑 384K 长程 3D RL？** 算力账算得很清楚：单条 384K 多图 KV 显存巨大、渲染慢、死组率高；而 **CadQuery 短程局部修复** 用 `--no-render` 可以秒级跑完 OCCT 拓扑合法性、装配零干涉 `0.0 mm³`、单连通与 `--probe` 参数响应，仅对 `ok==True` 的幸存件补渲染。
- **执行顺序**：先跑 48h 三道准入探针（P1 信号密度 `≥60%`、P2 异族裁判抗退化 `≥85%`、P3 30 步 `p99(|Δlogp|) < 0.1` + 熵降 `<30%`），同时在 `8×H100` 上采集 `verl` `FSDPVLLMShardingManager` 权重重分片火焰图。

### 切口 B：PPTD 局部编辑的“硬门禁 PBRS + 有界 VLM”混合奖励层
- **为什么不做“每步渲染 + 每步 VLM 打分”？** 延迟太高且极易被策略钻空子（删字消越界、缩到 6pt 隐身、改坏非目标区域、故意弄坏再修刷分）。
- **两层解耦**：
  1. 步级只用**零 VLM 成本的确定性势能差 PBRS**（越界/遮挡/未授权支持集扰动 delta）；
  2. 终局用 **HBA 分层保序**（`α=0.25`），仅硬门禁全过（$L=3$）才进异族 VLM 审美打分。
- **当前进度**：5 类对抗作弊拦截逻辑与 PBRS 望远镜求和性质已在 [`lab/reward_shaping_audit.py`](../../lab/reward_shaping_audit.py) 完成离线单测验证；下一步将直接接入 [`ppt-agent-harness`](https://github.com/ZhuojuLi/ppt-agent-harness) 的真实 PPTX 渲染回归集。

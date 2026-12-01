# 论文精读卡片：PhyCAD — 严格跨层保序的分层平衡优势 HBA（arXiv:2611.09401）

- **标题**：*PhyCAD: Physics-Aware Text-to-CAD Generation via Hierarchical Reinforcement Learning*
- **作者 / 机构**：Yuxin Cui, Weijie Zheng, Zhengyang Li, Han Wang, Wenjie Feng, Qiyu Kang（USTC）
- **发布时间与链接**：2026-11 · [arXiv:2611.09401](https://arxiv.org/abs/2611.09401) · 代码：[PhysAGI/PhyCAD](https://github.com/PhysAGI/PhyCAD)
- **所属支柱**：`03-多轮信用与防Hacking` · **阅读状态**：`精读 + Python 单测验证` · **整理日期**：`2026-11-27`（2026-12-02 迁入本仓）

---

## 1. 一句话核心问题与结论

> 在带硬物理/几何约束的可验证代码生成（CadQuery + 有限元 CAE）中，把硬约束与连续质量目标**平面线性相加**喂给 GRPO，策略会靠削薄零件刷轻量化分去补偿断裂惩罚，导致联合可行率比 SFT 还**倒退 `-2.96 pp`**！**PhyCAD** 提出 **Hierarchical Balanced Advantage（HBA）**，用极简不等式 $\lambda_L > 2\lambda_w$ 从数学上死锁跨层严格保序，让 3B/4B 模型联合可行率翻倍并大幅反超闭源旗舰直出。

---

## 2. 核心公式与跨层保序证明

1. **四层离散验证状态 $L_i \in \{0, 1, 2, 3\}$**：
   - $L=0$：CAD 代码构建/导出失败；
   - $L=1$：CAD 合法但包围盒/拓扑几何不达标；
   - $L=2$：几何达标但 CAE 失败或应力/位移物理超限（且单项满足上限即封顶 `1.0`，禁止用超标富裕度去替另一项超限凑分）；
   - $L=3$：全部硬约束通过，在层内优化轻量化与安全裕度（安全裕度达 `10%` 即封顶）。
2. **层内居中并列秩 `PeerRank`**：在同一层集合 $\mathcal{I}_\ell$ 内对子目标求居中排名 $\widetilde{A}_i \in [-1, 1]$（绝对分差 $<10^{-3}$ 判为平局共享均值秩，层内求和恒为 $0$）。
3. **HBA 总优势（Eq. 3–5）**：
   $$A_i = \lambda_L\left(L_i - \bar{L}\right) + \lambda_w \widetilde{A}_i$$
   **严格跨层保序证明**：对任意 $L_i > L_j$（故 $L_i - L_j \ge 1$），因 $|\widetilde{A}_i|, |\widetilde{A}_j| \le 1 \implies \widetilde{A}_i - \widetilde{A}_j \ge -2$，有：
   $$A_i - A_j = \lambda_L(L_i - L_j) + \lambda_w(\widetilde{A}_i - \widetilde{A}_j) \ge \lambda_L - 2\lambda_w$$
   当取 **$\lambda_L = 1.0,\; \lambda_w = 0.25$** 时，任意高层候选恒严格高于低层至少 **`+0.50`**，同时组内严格零均值！损失端直接配合 DAPO token-level 批均损失 + `KL β = 0.01`。

---

## 3. 关键消融数据（`3,373` 道逆向 CAD-CAE 测试题）

| 模型 / 策略 | Valid CAD ↑ | BBox ↑ | Physics ↑ | **Joint Feasibility ↑** |
|---|---:|---:|---:|---:|
| `Qwen2.5-3B` SFT 基线 | `90.07%` | `65.16%` | `25.32%` | `21.76%` |
| `Qwen2.5-3B` **Non-hierarchical Flat GRPO** | `98.40%` | `60.90%` | `23.40%` | **`18.80%` (`-2.96 pp` 倒退！)** |
| `Qwen2.5-3B` **Direct HBA-GRPO** | `98.55%` | `88.50%` | `40.94%` | **`39.49%` (`+17.73 pp`)** |
| `Qwen3-4B` Zero / SFT / **HBA-GRPO** | `18.56 / 94.25 / 99.14%` | `11.41 / 77.73 / 91.25%` | `1.22 / 39.19 / 57.40%` | `0.74 / 36.64 / 55.71%` |

---

## 4. 避坑警示：绝不能把 `GDPO` 直接叠在 `HBA` 上

- 本仓 [`lab/reward_shaping_audit.py`](../../../lab/reward_shaping_audit.py) 已实现并单测验证 HBA 保序与零均值性质；
- **关键耦合坑**：若把多目标各自除标准差白化的 `GDPO`（可将层内分拉到 $\pm 2.6$）直接叠在 HBA 上，会立刻击穿 $\lambda_L > 2\lambda_w$ 保序边界，让“残次但某软分极高”的样本反超硬门禁全过样本。这套原则同样适用于“确定性版式门禁 + VLM 审美软分”的 PPTD / 3D 混合奖励。

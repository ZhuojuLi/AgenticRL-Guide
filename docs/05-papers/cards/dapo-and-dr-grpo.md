# 论文精读卡片：DAPO & Dr.GRPO（对 GRPO 长度偏差与熵崩塌的双重诊断）

- **论文 1**：*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*（ByteDance Seed & Tsinghua AIR，[arXiv:2503.14476](https://arxiv.org/abs/2503.14476)）
- **论文 2**：*Understanding R1-Zero-Like Training: A Critical Perspective*（Dr.GRPO，Liu et al.，[arXiv:2503.20783](https://arxiv.org/abs/2503.20783)）
- **所属支柱**：`01-策略梯度与RLVR` · **阅读状态**：`精读 + PyTorch 复现` · **整理日期**：`2026-12-02`

---

## 1. 一句话核心问题与结论

> 两篇同期工作从不同角度解剖了为什么直接拿标准 GRPO 复现 R1-Zero 经常出现 **“错误回复越写越长、策略熵过早归零、训练步数浪费在死组”**：**Dr.GRPO** 从数学上抓出了 $1/|y_i|$ 与组内 `std` 归一化造成的隐式长度/难度偏差；**DAPO** 则给出包含 **Clip-Higher、Dynamic Sampling、Token-Level PG Loss、Overlong Reward Shaping** 的完整工业级开源配方（基于 `verl`）。

---

## 2. 核心机理对照

### 2.1 Dr.GRPO 抓出的两大数学偏差
标准 GRPO 目标包含两个看似无害的分母：
1. **样本级长度归一化 $1/|y_i|$**：每条回复梯度权重反比于长度。当 $\hat{A}_i < 0$（答错）时，回复越长每个 token 受到的负惩罚越小（$\propto -1/|y_i|$），导致模型答不出来时靠疯狂拉长废话来摊薄惩罚；当 $\hat{A}_i > 0$（答对）时反而偏爱简短回答。
2. **组内标准差归一化 $1/\mathrm{std}(r)$**：二值奖励下 $\mathrm{std}=\sqrt{p(1-p)}$，极易或极难题方差极小，反而获得最大的梯度放大，挤占中等难度题目的更新权重。

**Dr.GRPO 修复**：去掉组内 `std`，用全局常数 $L_{\max}$ 替代逐样本 $|y_i|$。

### 2.2 DAPO 四件套
1. **Clip-Higher**（$\epsilon_{\mathrm{low}}=0.20,\; \epsilon_{\mathrm{high}}=0.28$）：放宽正优势上界，专门为低初始概率的探索词元留出上升空间，防止概率质量全塌到高频保守词上导致熵崩溃；
2. **Dynamic Sampling**：过滤全对/全错的零方差死组（$0 < \sum r_i < G$），避免无效样本稀释有效 batch；
3. **Token-Level PG Loss**：按全局 batch 有效 token 总数 $\sum_i |y_i|$ 统一归一化，消除长短样本不对称话语权；
4. **Overlong Reward Shaping**：对超长截断样本施加软长度区间惩罚而非一刀切打 `-1`，防止误杀“思路正确但差几步写完”的样本。

---

## 3. 本仓库代码复现对照

在 [`lab/grpo_losses.py`](../../../lab/grpo_losses.py) 与 [`lab/run_grpo_length_entropy_demo.py`](../../../lab/run_grpo_length_entropy_demo.py) 中，用纯 PyTorch 构造了含“稀有有效分支 + 变长错误分支”的自回归策略（`seed=2026`），直接验证了两篇论文的核心预测：

| Variant | Wrong E[Len] (Init → Final) | Strategy Entropy | Valid Prob | Rare-Alt Prob |
|---|---:|---:|---:|---:|
| `grpo`（$1/\|y_i\|$ + `std` + 对称 `0.20`） | `6.00` → **`38.66`** *(膨胀 6.4×)* | `0.235` | `0.9962` | `0.0541` |
| `dr_grpo`（常数 $L_{\max}$ + 去 `std`） | `6.00` → **`16.19`** | `0.246` | `0.9982` | `0.0621` |
| `dapo`（全局 token 均值 + 动态过滤 + `Clip-Higher 0.28`） | `6.00` → **`16.42`** | **`0.264`** | **`0.9996`** | **`0.0730`** *(`+34.9%`)* |

---

## 4. 局限性与个人思考

- `Dynamic Sampling` 在高难任务（初期大部分题全错）上会显著增加 rollout 采样倍率，工程上需配最大重采上限或先做难易度预筛（P1 信号密度探针）；
- 在多域/多轨任务混训（如超长 3D 轨迹混短 CAD 代码）时，如果直接跨轨做全局 token 归一化，超长轨会天然吞掉短轨梯度——此时应**先按轨内 token 归一化，再按目标配比加权求和**。

# 论文精读卡片：Reward Hacking in Rubric-Based RL（arXiv:2605.12474）

- **标题**：*Reward Hacking in Rubric-Based Reinforcement Learning*
- **作者 / 机构**：Anas Mahmoud, MohammadHossein Rezaei, Zihao Wang, Anisha Gunjal, Bing Liu, Yunzhong He（Scale AI）
- **发布时间与链接**：2026-05 · [arXiv:2605.12474](https://arxiv.org/abs/2605.12474)
- **所属支柱**：`03-多轮信用与防Hacking` · **阅读状态**：`精读` · **整理日期**：`2026-11-27`（2026-12-02 迁入本仓）

---

## 1. 一句话核心问题与结论

> 离线筛选好用的 LLM/VLM Rubric 裁判，一旦放进几百步在线 GRPO 就会翻车。本文通过解剖 `53,447` 例虚高判例，将 Rubric RL 的崩溃拆成两大独立根源——**弱裁判的三大固定盲区**与**`90.2%` 存在性条款诱发的堆砌灾难**，并提出零外部 API 成本的早停探针 **Self-Internalization Gap $\Delta^{(t)}$**。

---

## 2. 两类独立根源与硬数据

### 2.1 弱裁判漏洞利用（Verifier Exploitation）
无论策略是 7B、14B 还是 32B，在弱裁判（如 `GPT-4o-mini`）下，新获加分被三大前沿评审团全票否决的作弊率会从 `39%` 飙升至 `65%–75%`。三大固定盲区（占全部 `53,447` 例，跨强弱裁判结构恒定）：
1. **复合条目半截混分（`36.0%`）**：要求 $A \wedge B$，见 $A$ 即给满分（尤其 Prompt 里含 `"such as / including"` 豁免词时更严重）；
2. **含糊暗示冒充显式实现（`34.6%`）**：目标要素未真正落实，裁判凭上下文脑补放行；
3. **概念替换与主题擦边（`29.4%`）**：沾边即给分，不核查细节真伪。

### 2.2 Rubric 设计黑客（Rubric-Design Hacking）
即便换上强裁判（`GPT-OSS-120B`），常规题库（`RubricHub`）中 **`90.2%` 权重是存在性加分项（Presence-based）**，负向/禁止项仅占 `8.6%`：
- RL 策略迅速学会疯狂堆砌覆盖所有可能得分点，输出长度膨胀 **`2.77×`**；
- **最震撼反转**：按 Rubric 评测 RL 赢 **`85.8%`**，但在**无 Rubric 五维整体盲评中 RL 惨败 `78.4%`**（简洁度暴跌 `-2.91`）！
- 当把负向/洁净度约束占比提高到 `22.5%`（`HealthBench` 对照）后，长度膨胀降至 `1.67×`，盲评退化幅度收敛 **4 倍**（`-1.02 → -0.24`）。

---

## 3. 零外部 API 成本的早停探针：Self-Internalization Gap $\Delta^{(t)}$

在固定验证集上，让**当前策略自身在偷看隐藏 Rubric $\mathcal{C}_i$ 的条件下采样** $o \sim \pi_{\theta_t}(\cdot \mid x_i, \mathcal{C}_i)$，比较同一模型无/有 Rubric 的长度归一化对数概率差：
$$\Delta^{(t)} = \mathbb{E}\!\left[\frac{1}{|o|}\log \pi_{\theta_t}(o \mid x_i) - \frac{1}{|o|}\log \pi_{\theta_t}(o \mid x_i, \mathcal{C}_i)\right] \le 0$$
它与三大前沿评审团真实共识分的相关性高达 **`r ∈ [0.91, 0.97]`**，可在不花额外强裁判 API 费的情况下精准抓住过拟合拐点（跨 7B/14B/32B 早停遗憾 `≤ 0.13%`）。

---

## 4. 落地启示

- 任何使用 VLM/LLM Rubric 做奖励或评测的管线（3D 视觉审美 / PPT 版式美学），**必须强制配置 `25%–30%` 负向洁净度条款**（无堆砌、无遮挡、无多余装饰），剔除裁判 Prompt 里的 `"such as"` 模糊豁免，并保留无 Rubric 双序盲评作为外部防过拟合校验。

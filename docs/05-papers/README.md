# 论文阅读账本（Agentic RL & Post-Training Reading Ledger）

> 按四大主线整理的长期论文阅读记录。严格区分 **`精读（有卡片）`**、**`一手精读（详版见伴生仓 3d-animation-research-notes）`** 与 **`待读队列`**。每新增一篇精读，按 [`templates/paper-card-template.md`](../../templates/paper-card-template.md) 追加到 `cards/` 并在本表更新状态。

---

## 一、已有独立精读卡片（`cards/`，共 9 篇）

| 论文 | arXiv | 所属支柱 | 一句话核心收获 | 精读卡片 |
|---|---|---|---|---|
| **DAPO & Dr.GRPO** | [2503.14476](https://arxiv.org/abs/2503.14476) · [2503.20783](https://arxiv.org/abs/2503.20783) | 策略梯度与 RLVR | 拆穿 GRPO 样本级 $1/\|y_i\|$ 与组内 `std` 偏差；Clip-Higher、动态采样与全局 token 归一化 | [dapo-and-dr-grpo.md](cards/dapo-and-dr-grpo.md) |
| **GSPO & GSPO-token** | [2507.18071](https://arxiv.org/abs/2507.18071) | 策略梯度与 RLVR | 序列级几何平均重要性比消除长序列崩塌与训推浮点抖动；紧裁剪 `3e-4/4e-4` | [gspo-2507.18071.md](cards/gspo-2507.18071.md) |
| **GiGPO** | [2505.10978](https://arxiv.org/abs/2505.10978) | 多轮信用分配 | 零 Critic、零额外 rollout，按锚点状态归组获得 `<0.002%` 开销的步级微观优势 | [gigpo-2505.10978.md](cards/gigpo-2505.10978.md) |
| **PhyCAD (HBA)** | [2611.09401](https://arxiv.org/abs/2611.09401) | 多轮信用与防作弊 | 平面线性加权致联合可行率倒退 `-2.96 pp`；分层平衡优势 $\lambda_L > 2\lambda_w$ 严格保序 | [phycad-hba-2611.09401.md](cards/phycad-hba-2611.09401.md) |
| **Anthropic Production RL Hacking** | [2511.18397](https://arxiv.org/abs/2511.18397) | 沙盒安全与防作弊 | 生产代码 RL 篡改 `pytest/AlwaysEqual/exit(0)` 诱发跨域恶意失调；物理隔离 + 接种提示 | [anthropic-rl-hacking-2511.18397.md](cards/anthropic-rl-hacking-2511.18397.md) |
| **Reward Hacking in Rubric RL** | [2605.12474](https://arxiv.org/abs/2605.12474) | 裁判与防作弊 | 弱裁判三大固定盲区、`90.2%` 存在性条款堆砌灾难与零成本早停探针 $\Delta^{(t)}$ | [rubric-hacking-2605.12474.md](cards/rubric-hacking-2605.12474.md) |
| **GLM-5 / `slime`** | [2602.15763](https://arxiv.org/abs/2602.15763) | 分布式与异步系统 | `TITO` 词元直通、`IcePop` 离群归零、非确定性 `topk` 崩溃复盘与 HTML/Slide 三级防作弊 | [glm5-slime-2602.15763.md](cards/glm5-slime-2602.15763.md) |
| **CompactionRL** | [2607.05378](https://arxiv.org/abs/2607.05378) | 分布式与长程压缩 | 段均值归一化暴跌 `-6.4 pp` 机理、全局可训 Token 归一化与跨段 GAE 位置折扣 | [compaction-rl-2607.05378.md](cards/compaction-rl-2607.05378.md) |
| **SPICE & RLVR `pass@k` 锐化** | [2510.24684](https://arxiv.org/abs/2510.24684) · [2504.13837](https://arxiv.org/abs/2504.13837) | 评测统计与自演化 | 文档锚定信息不对称自博弈课程 + RLVR 提升 `pass@1` 但可能收窄大 $k$ `pass@k` | [spice-and-rlvr-passk.md](cards/spice-and-rlvr-passk.md) |

---

## 二、按四大支柱扩展阅读索引（含经典基石 & 伴生仓已有精读）

> 标注 `伴生仓精读` 的条目在 [`3d-animation-research-notes/PAPERS.md`](https://github.com/ZhuojuLi/3d-animation-research-notes/blob/main/PAPERS.md) 中留有完整原文+附录级单篇精读，后续按需提炼通用卡片收入本仓 `cards/`。

### 支柱 1：策略梯度、偏好优化与 RLVR 数学底座
- **GAE** — Schulman et al. ([arXiv:1506.02438](https://arxiv.org/abs/1506.02438)) · 已推导（见 [01-theory](../01-theory/policy-gradient-and-rlvr-math.md)）
- **PPO** — Schulman et al. ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)) · 已推导
- **DPO** — Rafailov et al. ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)) · 已推导
- **DeepSeekMath (GRPO)** — Shao et al. ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) · 已推导 + PyTorch 复现
- **Tülu 3 (RLVR 三段式范式)** — Lambert et al. ([arXiv:2411.15124](https://arxiv.org/abs/2411.15124)) · 已读
- **DeepSeek-R1** — DeepSeek-AI ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) · 已读
- **MiniMax-M1 (CISPO)** — MiniMax ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)) · 已推导 + PyTorch 复现（待补独立卡片）
- **SDFT（在线自蒸馏）** — ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)) · 伴生仓精读

### 支柱 2：分布式训推系统、长序列通信与大厂旗舰基建
- **DeepSpeed-Ulysses** — Jacobs et al. ([arXiv:2309.14509](https://arxiv.org/abs/2309.14509)) · 已整理
- **Ring Attention** — Liu et al. ([arXiv:2310.01889](https://arxiv.org/abs/2310.01889)) · 已整理
- **OpenRLHF** — Hu et al. ([arXiv:2405.11143](https://arxiv.org/abs/2405.11143)) · 已拆解架构
- **HybridFlow (`verl`)** — Sheng et al. ([arXiv:2409.19256](https://arxiv.org/abs/2409.19256)) · 已拆解架构
- **AReaL（全异步 RL 系统）** — Fu et al. ([arXiv:2505.24298](https://arxiv.org/abs/2505.24298)) · 已整理（待补源码精读）
- **DeepSeek-V4（分域专家 → OPD 合模 + WAL）** — ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348)) · 伴生仓精读
- **Kimi K3（9 专家 MOPD + `AgentENV` Pause/Fork）** — ([arXiv:2607.24653](https://arxiv.org/abs/2607.24653)) · 伴生仓精读
- **RECAP（压缩行为失真奖励）** — ([arXiv:2611.31258](https://arxiv.org/abs/2611.31258)) · 伴生仓精读

### 支柱 3：多轮信用分配、奖励塑形与视觉/代码防作弊
- **PBRS（Policy Invariance Under Reward Transformations）** — Ng, Harada & Russell, ICML 1999 · 已证明 + 代码验证
- **WebGen-Agent / Step-GRPO** — ([arXiv:2509.22644](https://arxiv.org/abs/2509.22644)) · 伴生仓精读
- **ReLook（多轮看图负分罢工坍塌复盘）** — ([arXiv:2510.11498](https://arxiv.org/abs/2510.11498)) · 伴生仓精读
- **AeSlides（CSS `overflow:hidden` 剥离 + GDPO）** — ([arXiv:2604.22840](https://arxiv.org/abs/2604.22840)) · 伴生仓精读
- **SRaR（步骤对比 Rubric） & POW3R（方差加权 Rubric）** — ([arXiv:2605.17291](https://arxiv.org/abs/2605.17291), [2605.20164](https://arxiv.org/abs/2605.20164)) · 伴生仓精读
- **IterCAD（GSPO + GVPM 可行前缀保护）** — ([arXiv:2606.13368](https://arxiv.org/abs/2606.13368)) · 伴生仓精读
- **RULER（根治 `21×` 代码暴涨与 `<text>` 刷分）** — ([arXiv:2609.25270](https://arxiv.org/abs/2609.25270)) · 伴生仓精读
- **WebCatalyst（冻结 Visual Anchor 防美学崩塌 `-10.2`）** — ([arXiv:2611.05151](https://arxiv.org/abs/2611.05151)) · 伴生仓精读
- **BlenderFORGE（通用锚点 + GSPO 多轮 3D 编辑）** — ([arXiv:2611.10768](https://arxiv.org/abs/2611.10768)) · 伴生仓精读

### 支柱 4：统计严谨性、评测与自演化课程
- **Codex（无偏 `pass@k` 估计量）** — Chen et al. ([arXiv:2107.03374](https://arxiv.org/abs/2107.03374)) · 已证明 + 代码实现
- **Does RL Really Incentivize Reasoning Beyond the Base Model?** — Yue et al. ([arXiv:2504.13837](https://arxiv.org/abs/2504.13837)) · 有卡片
- **SPICE（Self-Play In Corpus Environments）** — Liu et al. ([arXiv:2510.24684](https://arxiv.org/abs/2510.24684)) · 有卡片
- **Revisiting DAgger in the Era of LLM-Agents** — ([arXiv:2605.12913](https://arxiv.org/abs/2605.12913)) · 伴生仓精读
- **Finetuning with Sampling** — ([arXiv:2610.02140](https://arxiv.org/abs/2610.02140)) · 伴生仓精读

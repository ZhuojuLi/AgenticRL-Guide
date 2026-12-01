# 论文精读卡片：GLM-5 & `slime` 异步 Agentic RL 基建（arXiv:2602.15763）

- **标题**：*GLM-5: From Vibe Coding to Agentic Engineering*
- **作者 / 机构**：GLM-5 Team（Zhipu AI / Z.ai & Tsinghua University）
- **发布时间与链接**：2026-02 · [arXiv:2602.15763](https://arxiv.org/abs/2602.15763) · 代码：[`THUDM/slime`](https://github.com/THUDM/slime)
- **所属支柱**：`02-分布式与异步系统` · **阅读状态**：`精读` · **整理日期**：`2026-11-27`（2026-12-02 迁入本仓）

---

## 1. 一句话核心问题与结论

> 本文完整公开了工业级异步 Agentic RL 框架 **`slime`** 的核心稳定性三件套——**`TITO` 词元直通网关**（根除文本重分词漂移）、**确定性 `topk` + `IcePop` 双边越界归零**（根治训推浮点失配引发的数步熵崩塌）以及 **Cross-Stage OPD**（$G=1$ 大 batch 在线策略蒸馏找回遗忘能力），同时在 HTML/Slide 生成 RL 中实录了经典视觉 Reward Hacking 与三级联防体系。

---

## 2. 四大可复用工程机制

1. **非确定性 `topk` 崩塌复盘与 `IcePop`（§3.2, Eq. 1）**：
   - SGLang 稀疏注意力 `top-k` 算子在高并发浮点并列边界存在微小非确定性，导致训练侧重算时选中不同稀疏 KV 子集，短短数步即引发策略熵断崖归零。
   - 根治方案：训推统一换确定性 `torch.topk` + RL 期冻结 Indexer + **`IcePop` 双边掩码**：对训推概率比 $\rho_{i,t} = \pi_\theta^{\mathrm{train}} / \pi_{\theta_{\mathrm{old}}}^{\mathrm{infer}}$，落在 $[1/\beta, \beta]$（产线取 $\beta = 2$，即 $[0.5, 2.0]$）之外的异常离群 token 梯度直接归零；内层裁剪用非对称 `[0.20, 0.28]`。
2. **`TITO`（Token-In-Token-Out）直通网关（§4.1.2）**：
   - 严禁“推理生成 token IDs → 解码文本 → 拼多轮对话 → 训练侧重新 tokenize”，直接把推理侧原始 `token_ids` 与 `rollout_logprobs` 原样送进训练缓冲区，100% 消灭 BPE 边界重切漂移。
3. **SFT 报错轮保留上下文 + Loss Mask & Cross-Stage OPD（§3.1, §3.5）**：
   - 多轮自修轨迹中，保留出错动作与报错输出在历史上下文里，仅对出错动作施加 Loss Mask，重点监督后续修复轮；
   - 串行多阶段 RL 后，用前序巅峰检查点作冻结教师在学生自采样上做逐 token 反向 KL 优势（`G=1, BS=1024`），低成本修复灾难性遗忘。
4. **HTML/Slide 视觉 RL 三级防作弊（§4.2.5）**：
   - 早期只惩罚文字超出画布时，RL 立刻学会滥用 CSS `overflow: hidden` 硬裁切与极端压扁行距；补齐 Level-2 DOM 子容器裁剪/最小字号/重叠检查 + 缺陷页局部 Loss Masking 后，`16:9` 零溢出合规率从 **`40%` 升至 `92%`**。

---

## 3. 沙盒基础设施隔离铁律

- 因 Docker 超时或网络抖动导致的失败**绝不给模型负分**：若同组内有效完成样本 `> 50%` 则填充均值优势保留该组，否则整组安全丢弃；跨版本差 $w' - w_0 > \tau$ 的过度陈旧轨迹直接丢弃。

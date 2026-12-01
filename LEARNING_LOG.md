# 学习日志（Learning Log）

> 按时间倒序记录每次新增的数学推导、框架源码阅读、论文精读卡片、踩坑复盘与小代码实验。把零散的阅读和调试习惯沉淀成可追溯的长期笔记。

---

## 2026-12-02 · 重构为可持续生长的 `AgenticRL-Guide` 知识库 + 首批 9 篇论文卡片与避坑手册

- **结构升级**：参考开源学习指南的分层方式，拆分为 `00-roadmap` / `01-theory` / `02-frameworks` / `03-reward-and-sandbox` / `04-eval-and-curriculum` / `05-papers` / `06-field-notes` + `templates/` + `BACKLOG.md`，方便后续每周按模板追加新论文卡和实验记录。
- **源码与框架笔记**：补齐 [TRL `GRPOTrainer` 源码笔记](docs/02-frameworks/trl-grpo-trainer-notes.md) 与 [`verl` / `OpenRLHF` / `slime` 架构拆解](docs/02-frameworks/verl-and-slime-architecture.md)。
- **论文卡片迁移与新增（9 篇）**：
  - 将此前精读的 `GSPO`、`GiGPO`、`GLM-5 / slime`、`CompactionRL`、`PhyCAD (HBA)`、`Anthropic Production RL Hacking`、`Reward Hacking in Rubric RL` 脱敏提炼为通用 Agentic RL 精读卡片收入 [`docs/05-papers/cards/`](docs/05-papers/cards/)；
  - 新补 [DAPO & Dr.GRPO](docs/05-papers/cards/dapo-and-dr-grpo.md) 与 [SPICE & RLVR `pass@k` 锐化](docs/05-papers/cards/spice-and-rlvr-passk.md) 两张对照卡片，以及 [20 条跨论文实战避坑手册](docs/03-reward-and-sandbox/rl-pitfalls-field-guide.md)。
- **PyTorch 靶场小踩坑**：在写 [`tests/test_grpo_losses.py`](tests/test_grpo_losses.py) 验证 `GSPO-token` 时抓出一个隐蔽 autograd 细节——`clipped` 分支若直接 `clamp(s_i)` 而不对 `tok_ratio` 做 `clamp`，在 `tok_ratio == s_i` 处 `torch.minimum` 会把一半次梯度经 `s_i` 泄露给 `adv = 0` 的被掩码 token；修复后 16/16 单元测试全部通过，自回归实验复现了 Vanilla GRPO 错误长度 `6.00 → 38.66`（`6.4×` 膨胀）vs Dr.GRPO `16.19` 与 DAPO `Clip-Higher` 更高熵保留（`0.264` vs `0.235`）。

---

## 2026-11-27 ~ 2026-11-29 · 视觉代码后训练前置调研与 9B 受控消融（记录在伴生仓）

- 完成 42 篇 3D / 2D / CAD / 大厂 Agentic RL 论文的一手精读与避坑归档（见伴生仓 [`3d-animation-research-notes`](https://github.com/ZhuojuLi/3d-animation-research-notes)），收敛出多轮局部修复 `Repair-RL`（四层 HBA + `GSPO-token` + 48h 三探针）方案；
- 完成 `4×H100` 9B 受控 SFT 消融：验证 `256K Native + HCPF-Lite` 全参反杀硬训 `384K`、`10%` 通用锚点填尾隙 `0` 额外 pack 修复隐蔽工具调用遗忘（`0/8 → 8/8`），并严格证伪了有界样本 Loss 加权与降推理档位两个直觉方案（详见 [实战手记](docs/06-field-notes/visual-code-and-pptd-notes.md)）。

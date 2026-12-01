# AgenticRL-Guide

<div align="center">
  <img src="https://img.shields.io/badge/Agentic%20RL-学习指南与实验记录-2563eb?style=for-the-badge" alt="Agentic RL Study Guide">
  <img src="https://img.shields.io/badge/PyTorch-Lab%20%26%2016%20Tests-059669?style=for-the-badge" alt="PyTorch Lab">
  <img src="https://img.shields.io/badge/Status-持续更新中-d97706?style=for-the-badge" alt="Living Repo">
  <img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=for-the-badge" alt="Apache-2.0">

  <h3>从策略梯度数学底座，到多轮可验证环境与分布式训推一体</h3>
  <p>一份持续更新的 <strong>Agentic RL &amp; Post-Training</strong> 开源学习笔记、论文精读账本、开源框架源码拆解与轻量 PyTorch 靶场。</p>
</div>

---

## 关于这个仓库

在做 3D/CAD 视觉代码后训练与文档 Agent 的过程中，越往深水区走越发现：把 Agentic RL 真正弄懂，不能只靠零散刷论文或调高层配置——必须把**优化目标数学、分布式训推系统、多轮奖励防作弊、统计严谨评测**四条线串起来，一边读经典论文和框架源码，一边用最小可复现代码把每个反直觉现象亲手跑出来验证。

所以建了这个长期维护的学习记录仓，记录每一步推导、读源码时的笔记、踩过的坑和待验证的实验清单：

- **只写推导透、验证过的笔记**：不搬运泛泛科普，公式、超参尺度和结论边界都标清楚；
- **代码尽量最小化可复现**：核心算法和统计检验写成零依赖 / 纯 PyTorch 轻量脚本，配套单元测试随时回归；
- **长期按节奏迭代**：最新进展记在 [LEARNING_LOG.md](LEARNING_LOG.md)，接下来要读的论文和要跑的 GPU 实验列在 [BACKLOG.md](BACKLOG.md)。

> 伴生实战仓库：[`3d-animation-research-notes`](https://github.com/ZhuojuLi/3d-animation-research-notes)（3D/2D/CAD 后训练研究与受控实验） · [`ppt-agent-harness`](https://github.com/ZhuojuLi/ppt-agent-harness)（PPTD 结构化文档 Agent 与真实渲染硬门禁） · 个人主页：[zhuojuli.github.io](https://zhuojuli.github.io/)

---

## 按模块直达

| 模块 | 主题 | 当前已沉淀内容 | 入口 |
|---|---|---|---|
| **00 · 学习路径** | Roadmap | 四阶段学习地图、5 条主题自检标准与模块对照表 | [learning-path.md](docs/00-roadmap/learning-path.md) |
| **01 · 数学底座** | Theory | REINFORCE、PPO/GAE、DPO、GRPO、Schulman `k1/k2/k3`、Dr.GRPO、DAPO、GSPO、CISPO 推导 | [policy-gradient-and-rlvr-math.md](docs/01-theory/policy-gradient-and-rlvr-math.md) |
| **02 · 框架与系统** | Frameworks | FSDP2 / Megatron CP、`TRL GRPOTrainer` 源码笔记、`verl` 3D-HybridEngine vs `OpenRLHF` vs `slime` | [distributed-rl-systems.md](docs/02-frameworks/distributed-rl-systems.md) · [TRL 笔记](docs/02-frameworks/trl-grpo-trainer-notes.md) · [verl / slime](docs/02-frameworks/verl-and-slime-architecture.md) |
| **03 · 奖励与沙盒** | Reward & Safety | ORM vs PRM、PBRS 策略不变性证明、容器隔离规范、**20 条跨论文实战避坑清单** | [credit-assignment-pbrs-sandbox.md](docs/03-reward-and-sandbox/credit-assignment-pbrs-sandbox.md) · [20 条避坑手册](docs/03-reward-and-sandbox/rl-pitfalls-field-guide.md) |
| **04 · 评测与课程** | Eval & Curriculum | 无偏 `pass@k`、RLVR 锐化警钟、聚类成对 Bootstrap / Holm 校正、失败聚类与 SPICE 自博弈 | [eval-statistics-and-curriculum.md](docs/04-eval-and-curriculum/eval-statistics-and-curriculum.md) |
| **05 · 论文账本** | Papers | ~35 篇经典与前沿 RL 索引 + **9 篇独立精读卡片**（持续追加） | [论文总账本](docs/05-papers/README.md) · [cards/](docs/05-papers/cards/) |
| **06 · 实战手记** | Field Notes | 把 RL 方法接到 3D/CAD 视觉代码与 PPTD 局部编辑里的思考、SFT 前置教训与实验切口 | [visual-code-and-pptd-notes.md](docs/06-field-notes/visual-code-and-pptd-notes.md) |
| **Lab · 代码靶场** | Code & Tests | 183 行纯 PyTorch GRPO 家族实现、自回归长度/熵实验、统计与 PBRS/HBA 审计库（16 项单测） | [lab/](lab/) · [tests/](tests/) |

[查看完整文档目录 →](docs/README.md) · [查看学习日志 →](LEARNING_LOG.md) · [查看待读与待跑队列 →](BACKLOG.md)

---

## 知识结构一览

```mermaid
flowchart LR
  P0["00 · 学习路径"] --> P1["01 · 策略梯度与 RLVR 数学<br/>GRPO / Dr.GRPO / DAPO / GSPO / CISPO"]
  P1 --> P3["03 · 多轮信用与安全沙盒<br/>PBRS / HBA / GiGPO / 20条避坑"]
  P1 --> P2["02 · 分布式与框架源码<br/>FSDP2 / CP / TRL / verl / slime"]
  P3 --> P4["04 · 统计评测与合成课程<br/>无偏 pass@k / Bootstrap / SPICE"]
  P2 --> P6["06 · 工程实战手记<br/>3D/CAD × PPTD"]
  P4 --> P6
  P5["05 · 论文精读账本<br/>9 篇卡片 + 持续更新"] -.-> P1
  P5 -.-> P2
  P5 -.-> P3
  P5 -.-> P4
```

---

## 轻量代码靶场快速运行

仓库内的小实验均可在单机快速复现，不依赖外部闭源 API：

```bash
# 1) 统计检验与 PBRS / HBA / 对抗审计单元测试（9 passed，零外部依赖）
PYTHONPATH=. pytest -v tests/test_eval_stats.py tests/test_reward_shaping_audit.py

# 2) 纯 PyTorch GRPO / Dr.GRPO / DAPO / GSPO-token 梯度与无偏性单测（7 passed，需 PyTorch）
PYTHONPATH=. python3 tests/test_grpo_losses.py

# 3) 自回归策略对照：复现 Vanilla GRPO 长度膨胀 vs Dr.GRPO / DAPO 纠偏与熵保持
PYTHONPATH=. python3 lab/run_grpo_length_entropy_demo.py
```

`lab/run_grpo_length_entropy_demo.py`（PyTorch `2.6.0`，`seed=2026`）本地实测输出：

| Variant | Wrong E[Len] (Init → Final) | Strategy Entropy (Init → Final) | Valid Prob | Rare-Alt Valid Prob |
|---|---:|---:|---:|---:|
| `grpo`（样本级 $1/\|y_i\|$ + 组内 `std` + 对称 `0.20`） | `6.00` → **`38.66`** *(膨胀 6.4×)* | `0.835` → `0.235` | `0.9962` | `0.0541` |
| `dr_grpo`（常数 $L_{\max}$ + 去 `std` + 对称 `0.20`） | `6.00` → **`16.19`** *(膨胀砍半以上)* | `0.835` → `0.246` | `0.9982` | `0.0621` |
| `dapo`（全局 token 均值 + 动态过滤 + `Clip-Higher 0.28`） | `6.00` → **`16.42`** | `0.835` → **`0.264`** *(最高熵保留)* | **`0.9996`** | **`0.0730`** *(较 GRPO `+34.9%`)* |

---

## 仓库目录与持续维护方式

```text
AgenticRL-Guide/
├── README.md                 # 总入口与模块导航
├── LEARNING_LOG.md           # 按日期持续追加的学习与实验日志
├── BACKLOG.md                # 待读论文、待啃源码、待跑 GPU 实验清单
├── docs/
│   ├── 00-roadmap/           # 学习路径与自检标准
│   ├── 01-theory/            # 策略梯度与 RLVR 数学推导
│   ├── 02-frameworks/        # 分布式架构 + TRL / verl / OpenRLHF / slime 源码笔记
│   ├── 03-reward-and-sandbox/# 信用分配、PBRS、安全沙盒与 20 条避坑手册
│   ├── 04-eval-and-curriculum/# 无偏 pass@k、配对统计检验与自演化课程
│   ├── 05-papers/            # 论文总账本 + cards/ 独立精读卡片
│   └── 06-field-notes/       # 结合 3D/CAD 与 PPTD 场景的实战手记
├── lab/                      # 纯 PyTorch 与标准库可复现小实验
├── tests/                    # 对应代码靶场的 16 项单元测试
└── templates/                # 论文卡 / 源码笔记 / 实验记录轻量模板
```

### 当前边界说明
- **已完成并本地验证**：上述 7 个文档模块、9 篇论文精读卡片、20 条跨论文避坑清单、16 项离线单元测试，以及合成自回归环境下的 GRPO/Dr.GRPO/DAPO 对照实测。
- **排在 `BACKLOG.md` 待回填的实机项**：`8×H100` 上 `verl` FSDP→vLLM 权重同步火焰图、CadQuery 短程多轮 RLVR 曲线、`ppt-agent-harness` 真实渲染对抗集实跑，以及留出代码修复 `pass@1/8/32` 曲线——跑完一项回填一项，不提前预支未验证结果。

## License

Apache-2.0（见 [LICENSE](LICENSE)）。

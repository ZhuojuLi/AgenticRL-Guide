# AgenticRL-Guide

[![CI](https://github.com/ZhuojuLi/AgenticRL-Guide/actions/workflows/ci.yml/badge.svg)](https://github.com/ZhuojuLi/AgenticRL-Guide/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Minimal reproducible CPU lab for multi-turn Agent SFT and RLVR post-training: policy-gradient losses, 6-arm correctness-gated NLL weighting ablations, atomic transaction windowing, reward-hacking audits, and evaluation statistics.

| Variant | Wrong E[Len] (Init -> Final) | Strategy Entropy (Init -> Final) | Valid Prob | Rare-Alt Prob |
|---|---:|---:|---:|---:|
| `grpo` | 6.00 -> **38.66** | 0.835 -> 0.235 | 0.9962 | 0.0541 |
| `dr_grpo` | 6.00 -> **16.19** | 0.835 -> 0.246 | 0.9982 | 0.0621 |
| `dapo` | 6.00 -> **16.42** | 0.835 -> 0.264 | 0.9996 | 0.0730 |

### Quickstart
```bash
pip install -e ".[torch,dev]"
pytest -q
python lab/sft/weighted_sft_toy.py --seeds 0,1,2,3,4
```

## Why This Lab

Post-training bugs rarely raise exceptions: `1/|y_i|` normalization inflates wrong responses, ungated NLL SFT memorizes noisy tool turns, and naive chunking breaks `tool_call <-> tool_receipt` pairs. Each mechanism is a deterministic CPU module backed by `50` unit tests.

## Architecture

- **`lab/rl/`**: [`grpo_losses.py`](lab/rl/grpo_losses.py) (Schulman `k1/k2/k3` KL, `GRPO`, `Dr.GRPO`, `DAPO`, `GSPO`, `GSPO-token`, `CISPO`) · [`run_grpo_length_entropy_demo.py`](lab/rl/run_grpo_length_entropy_demo.py) (`seed=2026`) · [`reward_shaping_audit.py`](lab/rl/reward_shaping_audit.py) (`PBRS`, `HBA`, anti-hacking gates) · [`eval_stats.py`](lab/rl/eval_stats.py) (`pass@k`, paired bootstrap/sign-flip, Holm-Bonferroni, `k=16` MCQ filter, `D^2` TV).
- **`lab/sft/`**: [`weighted_sft_toy.py`](lab/sft/weighted_sft_toy.py) (`0.62M` / `623,232`-param causal Transformer, 6-arm × 5-seed NLL ablation) · [`windowing_toy.py`](lab/sft/windowing_toy.py) (atomic transaction windowing with prefix `loss_mask=0`).
- **`lab/toy_simulations/`** (*Illustrative simulation based on assumed probabilities — not empirical benchmarks*): [`post_sft_rl_2026_demo.py`](lab/toy_simulations/post_sft_rl_2026_demo.py) · [`kl_and_subspace_sim.py`](lab/toy_simulations/kl_and_subspace_sim.py) · [`moe_tim_and_rubric_lab.py`](lab/toy_simulations/moe_tim_and_rubric_lab.py).
- **`notes/`**: [`01` RLVR](notes/01-policy-gradient-and-rlvr-math.md) · [`02` MoE & OPD](notes/02-low-rank-moe-rl-and-opd.md) · [`03` Systems](notes/03-distributed-rl-systems.md) · [`04` MoE TIM](notes/04-moe-inference-training-mismatch.md) · [`05` PBRS](notes/05-pbrs-and-reward-hacking-prevention.md) · [`06` Eval](notes/06-evaluation-statistics-and-curriculum.md) · [`07` SFT Weighting & Windowing](notes/07-sft-trace-quality-and-weighting.md).

## Verified CPU Results

### 1. 6-Arm Correctness-Gated NLL Ablation (`python lab/sft/weighted_sft_toy.py --seeds 0,1,2,3,4`)
`0.62M`-parameter (`623,232` params) causal Transformer across `5` seeds (`0..4`, `mean ± std`, disjoint prompts):

| SFT Weighting Regime | Routine Acc | Rare Complex Acc | Turn-2 Recovery Acc | Error-Turn Emission |
|---|---:|---:|---:|---:|
| `uniform_ce` | 90.4 ± 12.6% | **44.0 ± 30.3%** | 82.6 ± 9.9% | **21.8 ± 20.1%** |
| `naive_mild_nll` | 19.5 ± 12.4% | **19.7 ± 18.6%** | 74.1 ± 8.2% | **71.2 ± 19.5%** |
| `naive_high_nll` | 0.0 ± 0.0% | **2.8 ± 3.1%** | 62.2 ± 8.1% | **94.0 ± 5.6%** |
| `error_mask_only` | 100.0 ± 0.0% | **94.2 ± 5.6%** | 95.4 ± 5.3% | **0.0 ± 0.0%** |
| `gated_mild_nll` | 100.0 ± 0.0% | **95.1 ± 3.9%** | 95.8 ± 3.1% | **0.0 ± 0.0%** |
| `gated_aggressive_nll` | 99.6 ± 0.3% | **89.3 ± 7.1%** | 94.8 ± 4.6% | **0.0 ± 0.0%** |

Controlled findings: (1) **Error-turn gating (`w_err = 0.0`) is the primary causal driver** (`0.0%` error emission, `+50.2 pp` rare-valid lift); (2) **Aggressive NLL upweighting (`w_max = 3.5`) is counterproductive** (`-4.9 pp` rare-valid accuracy and higher seed variance vs pure gating); (3) **Mild bounded NLL (`w in [0.5, 1.5]`, `tau = 0.6`) gives a modest marginal lift** (`95.1 ± 3.9%`) with lower variance.

### 2. Atomic Transaction Windowing (`python lab/sft/windowing_toy.py --seed 0`)
`40` long multi-turn tool trajectories (`103,927` supervisable tokens, `W=2048`, `overlap=512`):

| Windowing Strategy | Windows | Exact-1x Supervised | Duplicated (>=2x) | Broken Tool Pairs |
|---|---:|---:|---:|---:|
| `naive_token_chunking` | 347 | **73.36%** (76246/103927) | 27681 | **506** |
| `unmasked_msg_overlap` | 355 | **83.96%** (87252/103927) | 16675 | **382** |
| `atomic_overlap_mask0` | 312 | **100.00%** (103927/103927) | 0 | **0** |

## Limitations

- `lab/toy_simulations/`: *Illustrative simulation based on assumed probabilities — not empirical benchmarks*.
- `lab/rl/` & `lab/sft/` verify invariants on compact synthetic tasks; production gains require external benchmarks.

## License

MIT License. Copyright (c) 2026 Zhuoju Li.

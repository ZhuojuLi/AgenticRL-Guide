# 04 · MoE Training-Inference Mismatch (TIM) & Stability Stack

> Analyzes why sparse Mixture-of-Experts (MoE) policies destabilize during online RL when rollout and training engines diverge numerically, and derives the layered mitigation stack—Score Centering, Rollout Routing Replay (`R3`), Router Drift Control (`RDC`), IcePop trust-region masking, and static-table memory management. Executable reference implementations live in [`lab/toy_simulations/moe_tim_and_rubric_lab.py`](../lab/toy_simulations/moe_tim_and_rubric_lab.py).

---

## 1. Root Cause of Sparse MoE Training-Inference Mismatch (TIM)

In fine-grained sparse MoE models (e.g., 128–256 routed experts with top-8 activation per token), small floating-point discrepancies between the rollout engine (`SGLang` / `vLLM` PagedAttention, batch-dependent reductions, KV quantization) and the trainer (`FSDP2` / `Megatron` FlashAttention) flip top-$k$ router boundaries on `~5%--12%` of tokens even at **identical weights** ($\tau = 0$).

Over long multi-turn sequences ($T = 8\text{K}--64\text{K}$), these discontinuities produce two compounding pathologies:
1. **Non-zero reward-independent gradient drift**: When the actual sampling distribution $q$ differs slightly from the trainer's forward distribution $p_\theta$, the expected policy score $\mathbb{E}_{y \sim q}[\nabla_\theta \log p_\theta(y)]$ is no longer zero! For a categorical softmax head with logits $z$:
   $$\nabla_z \log p_\theta(y) = e_y - p_\theta \implies \mathbb{E}_{y \sim q}\!\left[\nabla_z \log p_\theta(y)\right] = q - p_\theta \ne 0$$
   This biases gradients systematically toward engine discrepancy artifacts even under zero or constant reward.
2. **Heavy-tailed importance ratios**: Expert flips induce sharp spikes in $\rho_t = \frac{p_\theta(y_t)}{q(y_t)}$, causing standard one-sided or soft clipping to inject high-variance updates.

---

## 2. The Five-Layer MoE TIM Mitigation Stack

| Layer | Mechanism | Core Formulation | Operational Scope |
|---|---|---|---|
| **1. Exact Drift Cancellation** | **Score Centering**<br>(`arXiv:2609.20807`) | Subtract sampler-expected score:<br>$\tilde{g}_t = \nabla_\theta \log p_\theta(y_t) - \mathbb{E}_{v \sim q}[\nabla_\theta \log p_\theta(v)]$ | Exact no-op when $p_\theta = q$; guarantees $\mathbb{E}_{y \sim q}[\tilde{g}_t] = 0$ when $p_\theta \ne q$; orthogonal to IS clipping |
| **2. Zero-Lag Route Alignment** | **Rollout Routing Replay (`R3`)**<br>(`arXiv:2510.11370`) | Record selected top-$k$ expert IDs during rollout and replay the exact expert mask in trainer forward | Cuts step-0 train-infer KL by `~5x` in synchronous / low-lag MoE RL |
| **3. Async Staleness Filtering** | **Router Drift Control (`RDC`)**<br>(`arXiv:2610.21682`) | Measure sequence routing disagreement $D_{\mathrm{route}} = 1 - \frac{|E_{\mathrm{roll}} \cap E_{\mathrm{train}}|}{k}$; mask stale trajectories exceeding $\tau_{\mathrm{div}}$ | Prevents biased gradients when off-policy lag makes forced `R3` replay stale |
| **4. Trust-Region Ratio Masking** | **IcePop** (`arXiv:2512.23075`) & **CIS** (`arXiv:2609.32444`) | Zero out tokens whose importance ratio $\rho_t \notin [\rho_{\min}, \rho_{\max}]$ (e.g., $[0.5, 2.0]$) rather than clamping to a nonzero boundary | Eliminates extreme TIM outliers that survive sequence-level averaging |
| **5. Sequence-Level Ratio Smoothing** | **GSPO / SAPO**<br>(`arXiv:2507.18071`, `arXiv:2511.20347`) | Geometric sequence ratio $s_i(\theta) = (\pi_\theta / \pi_{\mathrm{old}})^{1/|y_i|}$ or soft asymmetric temperature gating | Dampens single-token jitter across long multi-turn tool episodes |

### Top-$k$ + Tail-Ratio Approximation for Score Centering
Production inference servers typically return sampler probabilities $q(v)$ only on a top-$k$ head set $H \subset \mathcal{V}$ rather than the full `150K--250K` vocabulary. Modeling tail probabilities proportionally to $p_\theta$ via:

$$\rho_{\mathrm{tail}} = \frac{1 - \sum_{v \in H} q(v)}{\max\!\big(1 - \sum_{v \in H} p_\theta(v),\; \varepsilon\big)}, \qquad \hat{q}(v) = \begin{cases} q(v), & v \in H \\ \rho_{\mathrm{tail}}\,p_\theta(v), & v \notin H \end{cases}$$

yields the centered softmax gradient $\tilde{g} = e_y - \hat{q}$, canceling head drift identically while keeping $\sum_v \hat{q}(v) = 1$ (verified in `score_centering_softmax_gradient` inside [`lab/toy_simulations/moe_tim_and_rubric_lab.py`](../lab/toy_simulations/moe_tim_and_rubric_lab.py)).

---

## 3. Architectural & Precision Rules for Hybrid MoE RL

1. **Disable Pre-Training Router Load-Balancing Loss (`router_aux_loss_coef = 0.0`)**:
   - Pre-trained MoE checkpoints often ship with `router_aux_loss_coef > 0` (e.g. `1e-3`). Leaving auxiliary load balancing active during RL injects competing gradients that fight task specialization and amplify router boundary churn (`arXiv:2510.23027`, `arXiv:2610.21682`). Monitor expert routing entropy offline instead.
2. **Symmetric Precision on Recurrent States & KV Caches**:
   - On hybrid architectures combining linear/recurrent attention (e.g., Gated DeltaNet / SSM layers) with sparse or full attention, keep recurrent state caches in **FP32** (`< 0.1 GiB/seq` overhead) and disable asymmetric low-bit KV round-trip quantization during RL rollouts so step-0 train-infer KL stays below `1e-3`.
3. **Freeze Static Lookup Tables & Shared Backbone Modules**:
   - Large conditional N-gram lookup tables (`PLE` / `Engram`, `arXiv:2601.07372`), vision encoders, and shared all-token experts should remain frozen and **excluded from per-step NCCL weight broadcasts**—either pinned in host RAM or permanently row-sharded (`Shard(0)` `DTensor`) to avoid FSDP2 unshard OOMs and cut weight-sync payload by `35%--45%`.
4. **Shift Infrastructure Budget Toward Sandboxes (`Little's Law`)**:
   - Because sparse MoE active parameter counts (`~3B` active out of `30B--35B` total) decode `3x--4x` faster than dense `27B--32B` models, system bottlenecks shift rapidly from GPU token generation to **CPU container sandboxes and reward verifiers**. Sustaining $R_{\mathrm{tok}}$ tok/s across episodes of average length $L$ and sandbox latency $T_{\mathrm{env}}$ requires $N_{\mathrm{inflight}} \ge \frac{R_{\mathrm{tok}} \cdot T_{\mathrm{env}}}{L}$ concurrent sandbox workers.

---

## 4. Pre-Flight Step-0 Parity Gate

Before launching multi-node MoE RL, run a 16-trajectory step-0 parity check through both the rollout engine and trainer forward pass at identical weights:
- Verify **exact bitwise `token_id` parity** (`TITO` check; zero template re-tokenization).
- Verify **`mean |log p_train - log p_infer| < 0.015`**, **`p99 |Delta log p| < 0.08`**, and **step-0 `k3` KL `< 0.001`** with `R3` enabled.
- Verify frozen static tables (`visual.*`, `ple.*`, `mtp.*`) are skipped in weight-update broadcasts with zero host-RAM growth across steps.

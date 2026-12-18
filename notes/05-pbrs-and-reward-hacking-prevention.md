# 05 · Potential-Based Reward Shaping (PBRS), Rubric RL & Sandbox Anti-Hacking

> Proves the policy-invariance theorem of Potential-Based Reward Shaping (Ng et al., 1999), formalizes strict cross-tier Hierarchical Balanced Advantage (`HBA`), non-compensatory `ProRubric`, decoy-invariant `Swap-Pair` pairwise judging, pre-RL loophole exposure auditing, and container sandbox isolation. Executable verifiers live in [`lab/rl/reward_shaping_audit.py`](../lab/rl/reward_shaping_audit.py) and [`lab/toy_simulations/moe_tim_and_rubric_lab.py`](../lab/toy_simulations/moe_tim_and_rubric_lab.py).

---

## 1. ORM vs PRM and Multi-Turn Credit Assignment

In $T$-step agentic workflows (code repair, declarative slide editing, parametric geometry), outcome rewards and step rewards sit at opposite ends of a bias-variance trade-off:

| Paradigm | Formulation | Strength | Core Vulnerability |
|---|---|---|---|
| **Outcome Reward (`ORM`)** | $r_T = R(s_T),\; r_t = 0\ (t < T)$ | **Zero objective distortion**; aligned strictly with final verified delivery | **High credit-assignment variance**: a minor syntax slip at step $T$ penalizes $T-1$ valid preceding actions |
| **Step Process Reward (`PRM`)** | $r_t = \hat{r}(s_t, a_t, s_{t+1})$ | **Low variance**; immediate step-level directional credit | **Reward-farming loops**: non-potential step bonuses incentivize breaking and re-fixing state |

**Surgical crash-span localization (`RA-GRPO`, `arXiv:2612.00307`)**: When a generated script crashes at `error_token_start`, applying negative sequence advantage uniformly corrupts valid earlier setup code. Zeroing pre-error token advantages (`ra_grpo_crash_token_mask`) confines negative credit strictly to the faulty span.

---

## 2. Potential-Based Reward Shaping (PBRS) Policy-Invariance Proof

### 2.1 Theorem (Ng, Harada & Russell, ICML 1999)
Given an MDP $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$ and a shaped MDP $\mathcal{M}' = (\mathcal{S}, \mathcal{A}, P, R + F, \gamma)$ with terminal potential $\Phi(s_{\mathrm{term}}) = 0$, if

$$F(s, a, s') = \gamma\,\Phi(s') - \Phi(s)$$

for any real-valued state potential $\Phi: \mathcal{S} \to \mathbb{R}$, then $Q^*_{\mathcal{M}'}(s, a) = Q^*_{\mathcal{M}}(s, a) - \Phi(s)$ and **the set of optimal policies is strictly invariant**: $\arg\max_a Q^*_{\mathcal{M}'}(s, a) = \arg\max_a Q^*_{\mathcal{M}}(s, a)$.

### 2.2 Telescoping Proof & Anti-Loop Guarantee
Along any trajectory $\tau = (s_0, a_0, s_1, \dots, s_T)$ terminating with $\Phi(s_T) = 0$:

$$G'(\tau) = \sum_{t=0}^{T-1} \gamma^t \Big(R(s_t, a_t, s_{t+1}) + \gamma \Phi(s_{t+1}) - \Phi(s_t)\Big) = G(\tau) + \gamma^T \Phi(s_T) - \Phi(s_0) = G(\tau) - \Phi(s_0)$$

Because $\Phi(s_0)$ depends solely on the initial state $s_0$ and not on actions $(a_0, \dots, a_{T-1})$, action rankings remain unchanged. Crucially, around **any closed state cycle** $s \to s' \to s$ with $\gamma = 1$, cumulative shaping gain is identically $\big(\Phi(s') - \Phi(s)\big) + \big(\Phi(s) - \Phi(s')\big) = 0$, mathematically eliminating break-then-fix reward farming (tested in [`lab/rl/reward_shaping_audit.py`](../lab/rl/reward_shaping_audit.py)).

---

## 3. Hierarchical Balanced Advantage (`HBA`) & Non-Additive Rubric RL

### 3.1 Strict Cross-Tier Ordering (`HBA`, `arXiv:2611.09401`)
Linearly summing hard feasibility constraints with soft aesthetic or style scores lets a policy sacrifice feasibility to buy soft-score compensation. Assigning each candidate a deterministic gate tier $L_i \in \{0, 1, 2, 3\}$ and computing centered tie-aware ranks $\tilde{A}_i \in [-1, 1]$ **only among $L_i = 3$ survivors**:

$$A_i^{\mathrm{raw}} = (L_i - \bar{L}) + \alpha\,\mathbb{1}[L_i = 3]\,\tilde{A}_i, \qquad 0 \le \alpha < 0.5$$

guarantees:
1. **Exact zero group mean**: $\sum_{i=1}^G A_i^{\mathrm{raw}} = 0$ (since $\sum_{i: L_i=3} \tilde{A}_i = 0$).
2. **Strict cross-tier dominance**: Even the lowest-ranked $L = 3$ candidate ($\tilde{A}_i = -1$) strictly outranks any $L = 2$ candidate ($\tilde{A}_j = 0$) by at least $(3 - 2) - \alpha = 1 - \alpha > 0.5$ (and any pair of $L=3$ vs $L=2$ differs by $> 1 - 2\alpha > 0$).

### 3.2 Closing Rubric & Judge Loopholes
1. **Conjunctive Veto Rubrics (`ProRubric` `arXiv:2609.38847` + `FORK` `arXiv:2610.33512`)**: Replace flat additive checklists ($\sum_k w_k c_k$) with non-compensatory veto clauses (`is_veto=True` collapses score to `0.0` on failure) plus a bloat/verbosity precision penalty.
2. **Group-Shared Rubric Dropout (`arXiv:2608.11669`)**: Drop `30%--40%` of non-veto sub-criteria per training step using **one shared mask across all $G$ candidates in the prompt group**, preventing static proxy overfitting without injecting intra-group advantage variance.
3. **Decoy-Invariant Bidirectional `Swap-Pair` (`arXiv:2611.38264`)**: Multi-candidate listwise VLM judges exhibit `+22--31 pp` winner flips when a dominated decoy candidate is added. Evaluating top $L=3$ contenders pairwise in both `(A, B)` and `(B, A)` orders and eliminating dominated candidates guarantees **exact decoy invariance**.
4. **Pre-RL Loophole Exposure (`arXiv:2611.29651`)**: GRPO exploits judge loopholes in order of $\mathrm{Exposure}(p) = P_{\pi_0}(p) \times \mathrm{FPR}_{\mathrm{judge}}(p)$ rather than raw judge FPR alone; audit and patch all vectors with $\mathrm{Exposure} \ge 0.02$ before training.
5. **Judge Fault & Imperfect Monitor Isolation (`arXiv:2610.17062`)**: Exclude `judge_error / timeout` rollouts (`None`) rather than assigning `0.0`, and never feed noisy hack-detector flags directly as negative scalar rewards (which trains evasive hacking).

---

## 4. Container Sandbox Isolation Contract

Production code and visual RL sandboxes must enforce five OS-level boundaries (`arXiv:2511.18397`):
1. **Zero network egress**: `--network=none` inside every rollout container.
2. **Hard cgroups v2 quotas**: Bounded RAM/swap, CPU cores, `--pids-limit`, and process-group wall-clock kill timers.
3. **Externalized read-only grading**: Never mount test harnesses, reference artifacts, or judge scripts inside the agent's writable container; grade exported artifacts from an isolated host worker after container exit.
4. **Clean ephemeral state**: Fresh temporary filesystem per rollout with SHA-256 input verification.
5. **Information-fidelity gates**: Pair layout/execution checks with minimum character-retention, font-size, z-order occlusion, and AST comment-stripping gates so policies cannot delete content or inject judge prompts via comments.

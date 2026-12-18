# 02 · Low-Rank MoE RL, Spectral Thresholds & On-Policy Distillation

> Synthesizes capacity bounds for low-rank policy-gradient RL across dense and sparse MoE architectures, spectral anti-forgetting thresholds, and the mode-covering vs mode-seeking geometry of On-Policy Distillation (OPD). Companion reference primitives live in [`lab/toy_simulations/kl_and_subspace_sim.py`](../lab/toy_simulations/kl_and_subspace_sim.py).

---

## 1. Information-Theoretic Capacity of Low-Rank RL

### 1.1 SFT vs Outcome-Driven RLVR Capacity
- **Supervised Fine-Tuning (SFT)** provides dense token-level targets across the vocabulary, absorbing $O(|y|)$ bits of supervision per sequence and typically requiring higher adapter ranks ($r = 64\text{--}256$) to avoid underfitting large corpora.
- **Outcome-driven RLVR / GRPO** delivers a single scalar episode return ($O(1)$ bit of credit signal per trajectory). Low-rank adapters can therefore match full-parameter RLVR when four conditions hold:
  1. **All-linear coverage**: Adapters must cover MLP / routed expert projections (and linear-attention projections on hybrid backbones), not attention projections alone.
  2. **Learning-rate scaling**: Optimal LoRA learning rates in RL typically sit around `~10x` the corresponding full-parameter learning rate.
  3. **Standard $\alpha / r$ scaling**: Preserves learning-rate stability across moderate rank sweeps.
  4. **Moderate effective prompt batch size**: Excessively large prompt batches degrade low-rank policy-gradient sample efficiency regardless of rank.

### 1.2 Effective Active Rank in Dense vs Sparse MoE Models
Applying a single rank heuristic across both dense Transformers and top-$k$ routed Mixture-of-Experts (MoE) models is a common configuration error:
- For a sparse MoE layer with $E$ routed experts activating top-$k$ experts per token, attaching rank-$r_e$ adapters to each routed expert gives a per-token **effective active MLP rank**:
  $$r_{\mathrm{eff}} = k_{\mathrm{active}} \cdot r_e$$
  With $E = 256$ experts and $k_{\mathrm{active}} = 8$, even $r_e = 1$ yields $r_{\mathrm{eff}} = 8$ per token while allocating $256\times$ per-expert adapter matrices across the layer—exceeding the total parameter count of $r = 8$ across a comparable dense backbone.
- Conversely, on **dense multimodal or tool-use backbones**, every modality and domain shares a single MLP pathway; rank-1 random initialization risks severe gradient attenuation along cross-modal directions (`arXiv:2602.01522`), making uniform $r = 8\text{--}16$ a safer baseline.

---

## 2. Three Failure Modes in Low-Rank GRPO

1. **High-Rank GRPO Collapse (`arXiv:2611.27148`)**:
   - Unlike SFT, cold-start GRPO with unconstrained high-rank LoRA ($r \ge 128$) can undergo a sharp **rank-collapse phase transition** under sparse binary rewards, concentrating update energy into a degenerate low-dimensional shortcut subspace.
   - *Mitigation*: Keep dense RL ranks moderate ($r \in [8, 32]$), bound MoE expert ranks so $k_{\mathrm{active}} \cdot r_e \le 16$, or use magnitude-direction decoupled updates (**DoRA**).
2. **Failure of SFT-Style Adaptive Rank Allocation (`arXiv:2605.07366`)**:
   - Whereas SFT layer gradient norms are heavily skewed across depth, GRPO gradient norms are comparatively flat (`~2.2x` max/min ratio). Pruning or reallocating ranks dynamically by gradient magnitude (AdaLoRA-style) creates a positive-feedback loop that starves lower-rank layers.
   - *Mitigation*: Enforce **strictly uniform rank** across isomorphic layers during RL; control per-layer update budgets via scaling factors (`alpha_pattern`) instead.
3. **The Intruder Threshold Spectral Bound (`arXiv:2410.21228`, `arXiv:2607.23711`)**:
   - Catastrophic forgetting spikes when the low-rank update $\gamma_\ell B_\ell A_\ell$ introduces a leading singular direction nearly orthogonal to the pre-trained weight matrix $W_\ell$. Random-matrix spiked-deformation analysis gives a closed-form critical spectral threshold $\bar{\theta}_\ell$ from the singular spectrum of $W_\ell$:
     $$s_\ell^* = \frac{\bar{\theta}_\ell}{\gamma_\ell\,\sigma_1(B_\ell A_\ell)}$$
   - Capping per-layer effective scaling below $\beta \bar{\theta}_\ell$ (e.g., $\beta = 0.7$) suppresses out-of-domain perplexity degradation without extra rollout cost.

---

## 3. Forward-KL (SFT) vs Reverse-KL (OPD) & Forgetting Boundaries

### 3.1 Mode-Covering vs Mode-Seeking Geometry
- **Offline SFT** minimizes forward KL $\mathbb{D}_{\mathrm{KL}}(\pi_{\mathrm{teacher}} \| \pi_\theta)$, which is **mode-covering**: when a capacity-limited student faces a multi-modal teacher distribution (multiple valid solution strategies), forward KL stretches variance across modes and places non-trivial probability mass in the low-density invalid valley between modes.
- **On-Policy Distillation (OPD)** samples trajectories online from the student $y \sim \pi_\theta(\cdot \mid x)$ and applies dense per-token reverse-KL advantages from a white-box teacher sharing the exact vocabulary (`arXiv:2306.13649`):
  $$A_t^{\mathrm{OPD}} = \log \pi_{\mathrm{teacher}}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$
  Reverse KL $\mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{teacher}})$ is **mode-seeking**, locking cleanly onto high-validity modes while assigning near-zero mass to invalid valleys (illustrated in [`lab/toy_simulations/kl_and_subspace_sim.py`](../lab/toy_simulations/kl_and_subspace_sim.py)).

### 3.2 Practical Guardrails for RLVR & OPD
1. **On-policy RLVR still forgets off-task distributions (`arXiv:2607.04364`, `arXiv:2606.03087`)**:
   - Computing KL regularization only on active RL prompts does not bound drift on unvisited general skills, and dropping `all-pass` prompts permanently causes silent mastered-set turnover.
   - *Mitigation*: In LoRA RL, the frozen base weights already serve as $\pi_{\mathrm{ref}}$ with zero extra parameter memory via adapter toggling (`beta_kl ~ 0.005--0.01`), paired with `10%--15%` periodic replay of mastered prompts.
2. **Implicit reward hacking in unguarded OPD (`arXiv:2610.03185`)**:
   - Treating a frozen teacher's token log-probs as an unclipped implicit reward over student-generated prefixes can trigger **overlong repetition collapse** when student trajectories drift outside the teacher's natural prefix support.
   - *Mitigation*: Require exact tokenizer/vocabulary parity, mask degenerate repetitive rollouts, and restrict white-box OPD to well-matched regimes such as length compression (`COPD`, `arXiv:2607.19046`), domain-expert merging (`TS-OPD`, `arXiv:2610.05974`), or pre-divergence prefix distillation (`ETRO`, `arXiv:2610.23048`).

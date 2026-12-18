# 06 · Evaluation Statistics, Diversity Diagnostics & Curriculum Curation

> Derives the minimum-variance unbiased `pass@k` estimator, RLVR distribution-sharpening diagnostics, cluster-paired inference with Holm-Bonferroni FWER control, order-invariant multi-label failure attribution, `k=16` binomial MCQ chance filtering, and `D^2` coreset Total Variation bounds. All estimators are implemented in [`lab/rl/eval_stats.py`](../lab/rl/eval_stats.py).

---

## 1. Unbiased `pass@k` Estimator and Numerical Stability

### 1.1 Jensen Bias of the Naive Plugin Estimator
Given $n$ independent rollouts on a task with $c$ verified passes ($0 \le c \le n$), substituting the empirical rate $\hat{p} = c / n$ into $f(p) = 1 - (1 - p)^k$ is strictly **downward-biased** for $k \ge 2$ because $f(p)$ is strictly concave on $(0, 1)$:

$$\mathbb{E}\!\left[1 - (1 - \hat{p})^k\right] < 1 - (1 - p)^k$$

### 1.2 Rao-Blackwell Unbiased Estimator (Chen et al., `arXiv:2107.03374`)
Conditioning on the sufficient statistic $C = c$, the probability that a uniform subset of size $k$ drawn without replacement from the $n$ trials contains at least one pass is:

$$\widehat{\mathrm{pass@}k}(n, c) = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} = 1 - \prod_{i = n - c + 1}^{n} \left(1 - \frac{k}{i}\right) \qquad (= 1 \text{ when } n - c < k)$$

By exchangeability of the $n$ trials, $\mathbb{E}[I_{\text{first } k \text{ pass}} \mid C] = \widehat{\mathrm{pass@}k}(n, C)$, so the law of total expectation yields $\mathbb{E}[\widehat{\mathrm{pass@}k}(n, C)] = \mathrm{pass@}k$ identically. Computing the product $\prod_{i=n-c+1}^n (1 - k/i)$ directly in floating point avoids factorial overflow at large $n$ ($n > 170$).

---

## 2. `pass@1` Exploitation vs `pass@k` Exploration Narrowing

Empirical large-$k$ studies (`arXiv:2504.13837`) show that outcome-only RLVR can sharply raise `pass@1` while **lowering `pass@32` or `pass@64`** relative to the starting SFT or base checkpoint—concentrating probability mass onto already-reachable trajectories (distribution sharpening) rather than expanding the reachable solution support.

Track the narrowing diagnostic (`diagnose_sharpening_vs_expansion` in [`lab/rl/eval_stats.py`](../lab/rl/eval_stats.py)) alongside policy entropy $H(\pi_\theta)$:

$$\Delta_{\mathrm{narrow}}(k) = \big(\mathrm{pass@}k_{\mathrm{RL}} - \mathrm{pass@}k_{\mathrm{SFT}}\big) - \big(\mathrm{pass@}1_{\mathrm{RL}} - \mathrm{pass@}1_{\mathrm{SFT}}\big)$$

paired with the disjoint Venn counts (`rl_only_solved`, `sft_only_solved`, `both_solved`). Strongly negative $\Delta_{\mathrm{narrow}}(k)$ combined with rising `sft_only_solved` signals over-sharpening and calls for `Clip-Higher`, nonzero KL anchoring, or teacher distillation to replenish support.

---

## 3. Cluster-Paired Statistical Testing & FWER Control

Agent benchmarks (40–200 tasks) frequently group multiple tasks under shared repository families or environment templates. Treating items as independent i.i.d. draws inflates false-positive promotion rates. Use a four-stage paired pipeline:

1. **Within-item pairing**: Compute paired differences $\bar{\Delta}_j = Y^{(A)}_j - Y^{(B)}_j$ on identical items and random seeds to cancel item-difficulty variance.
2. **Equal-weight cluster aggregation (`cluster_deltas`)**: Average $\bar{\Delta}_j$ within each independent cluster $c \in \{1, \dots, C\}$ so one large repository cannot dominate the benchmark mean: $d_c = \frac{1}{|I_c|}\sum_{j \in I_c} \bar{\Delta}_j$.
3. **Paired sign-flip randomization test & cluster bootstrap CI**:
   - Under $H_0: \mathbb{E}[d_c] = 0$ with symmetric exchangeability, enumerate all $2^C$ sign flips $s_c \in \{-1, +1\}$ exactly when $C \le 16$ (`paired_sign_flip_pvalue`), or run $B \ge 20{,}000$ Monte Carlo permutations for larger $C$.
   - Resample clusters with replacement (`paired_cluster_bootstrap_ci`) for 95% confidence intervals.
4. **Holm-Bonferroni step-down adjustment (`holm_bonferroni`)**: Across $m$ primary contrasts sorted $p_{(1)} \le \dots \le p_{(m)}$, compute $\tilde{p}_{(i)} = \min\!\big(1,\, \max_{1 \le j \le i} (m - j + 1)\,p_{(j)}\big)$, controlling family-wise error rate $\mathrm{FWER} \le \alpha$ with strictly greater power than naive Bonferroni.

---

## 4. Three Statistical Guardrails for Data Routing & Attribution

### 4.1 Zero-Drift Multi-Label Capability Attribution (`arXiv:2611.13140`)
Over half of multi-step reasoning failures exhibit **co-occurring failure causes**. First-match single-label `if/elif` cascades shift category shares by `30--50 pp` merely from reversing the evaluation order of categories (`single_vs_multilabel_order_drift_pp`). Evaluating orthogonal binary capability predicates $c_k(x) \in \{0, 1\}$ independently in parallel guarantees **`0.00 pp`** permutation drift.

### 4.2 Exact `k=16` Binomial Chance Filter for Multiple-Choice Tasks
Admitting 4-option multiple-choice items into an RLVR frontier pool via `Pass@4 >= 1` accepts pure blind guessing at rate:

$$P_{X \sim \mathrm{Bin}(4, 0.25)}(X \ge 1) = 1 - \left(\frac{3}{4}\right)^4 = 68.36\%$$

Convert computable items to open-form short answers wherever possible; for irreducible $M$-option items, expand to $n = 16$ rollouts and require $P_{X \sim \mathrm{Bin}(16, 1/M)}(X \ge c) < 0.10$ (`mcq_min_passes_above_chance(16, 4, 0.10) == 7`, $p = 0.0796 < 0.10$).

### 4.3 `D^2` Coreset Total Variation Fidelity Gate
When subsampling training corpora via $D^2$ ($k$-means++) diversity pruning in embedding space, enforce marginal distribution fidelity across domain, language, and difficulty strata using exact Total Variation distance (`total_variation_distance`):

$$\mathrm{TV}(P, Q) = \frac{1}{2}\sum_{v \in \mathcal{V}} \left|P(v) - Q(v)\right| < 0.05$$

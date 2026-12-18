# 07 · Multi-Turn SFT Trace Quality, Windowing & Correctness-Gated Weighting

> Formalizes token NLL, entropy, Excess Loss, atomic transaction windowing with context-only prefix masking, and correctness-gated NLL weighting for multi-turn agent SFT. Accompanied by two runnable CPU demos: [`lab/sft/weighted_sft_toy.py`](../lab/sft/weighted_sft_toy.py) and [`lab/sft/windowing_toy.py`](../lab/sft/windowing_toy.py).

---

## 1. Why Raw Top-NLL / Top-PPL Selection Fails on Agent Trajectories

Given per-token negative log-likelihood $\ell_t = -\ln p_\theta(y_t \mid x, y_{<t})$ (in nats) over supervised assistant positions $M = \{t : m_t = 1\}$, sequence mean NLL is $\overline{\ell} = \frac{1}{|M|}\sum_{t \in M} \ell_t$ and perplexity is $\mathrm{PPL} = \exp(\overline{\ell})$. Always aggregate and residualize in **linear NLL space**, never by averaging exponentiated step perplexities.

Naively ranking or upweighting multi-turn trajectories by raw NLL introduces three systematic distortions:
1. **Severe length & step-count confounding**: Longer answers and later turns accumulate rich in-context history (file contents, compiler diagnostics), driving mean token NLL sharply downward with length (`Spearman` correlation typically $-0.45$ to $-0.70$). Uncalibrated top-PPL cuts overwhelmingly select ultra-short completions and truncate thorough multi-step derivations.
2. **Error-turn inflation vs recovery-turn suppression**: Assistant turns that emit malformed arguments, hallucinated paths, or failing commands exhibit **higher NLL** than clean turns, whereas the subsequent recovery turn—guided explicitly by the error traceback in its context—often has **lower NLL**. Ungated high-NLL upweighting amplifies broken actions and random hashes/UUIDs!
3. **Protocol boilerplate dilution**: Deterministic tool serialization wrappers (JSON/XML tags, fixed delimiters) account for `20%--50%` of assistant tokens at near-zero NLL ($\ell_t \approx 0.03$), diluting high-information `tool_args` decisions ($\ell_t \approx 0.30\text{--}1.50$) by an order of magnitude unless partitioned separately.

---

## 2. Surprisal × Entropy Diagnostic Matrix & Dual-Pass Prefill

### 2.1 Token Entropy and the 2×2 Selection Matrix
Pair token surprisal $\ell_t$ with full-vocabulary Shannon entropy $H(p_t) = -\sum_{v \in \mathcal{V}} p_t(v)\ln p_t(v)$ (reduced in-place on the prefill server rather than approximated from truncated `top_logprobs`):

| | **Low Entropy $H(p_t)$** (confident prior) | **High Entropy $H(p_t)$** (decision fork) |
|---|---|---|
| **Low NLL $\ell_t$** | **Quadrant I · Mastered / Redundant**: Downsample heavily; keep `15%--20%` clean anchor quota | **Quadrant II · Weak-Confidence Match**: Stabilizes decision boundaries |
| **High NLL $\ell_t$** | **Quadrant III · Confident Conflict**: $H(p_t) < \tau_H \land (\ell_t - H(p_t)) > \tau_c$. Splits into *mislabeled/error turns* vs *high-value prior corrections* — never auto-upweight without verification | **Quadrant IV · Learnable Frontier (ZPD)**: Highest marginal SFT value when verified clean |

### 2.2 Reasoning-Conditioned vs Reasoning-Masked Dual Prefill ($\Delta_{\mathrm{think}}$)
When assistant turns contain explicit reasoning blocks (`<think>`), conditioning on `<think>` spoilers the upcoming tool call and collapses action NLL (`0.05--0.15`). Running a second prefill pass on candidate trajectories with `<think>` masked measures true action difficulty and **reasoning utility**:

$$\Delta_{\mathrm{think}}(a_k) = \mathrm{NLL}_{\text{no-think}}(a_k) - \mathrm{NLL}_{\text{with-think}}(a_k)$$

Turns with $\Delta_{\mathrm{think}} \gg 0$ contain genuinely informative reasoning; turns with $\Delta_{\mathrm{think}} < 0$ indicate misleading or contradictory chains of thought and should be filtered.

### 2.3 Learnability Separation via Excess Loss (`RHO-Loss`)
To separate learnable complex skills from irreducible noise (random hashes, corrupted outputs), subtract a stronger same-vocabulary reference model's token NLL (`arXiv:2206.02016`, `arXiv:2404.07965`):

$$\mathrm{ExcessLoss}_t = \ell_{\theta_{\mathrm{student}}}(y_t \mid c_{<t}) - \ell_{\theta_{\mathrm{ref}}}(y_t \mid c_{<t})$$

Irreducible noise yields high NLL under *both* models ($\mathrm{ExcessLoss}_t \approx 0$), whereas learnable complex skills yield high student NLL and low reference NLL ($\mathrm{ExcessLoss}_t \gg 0$).

---

## 3. Atomic Transaction Windowing + Context-Only Overlap (`windowing_toy.py`)

When multi-turn trajectories exceed the training context window $W$, naive fixed-token chunking slices straight through `assistant(tool_call) <-> tool(receipt)` pairs, while unmasked sliding overlap double-counts early turns.

**Atomic Transaction Windowing** ([`lab/sft/windowing_toy.py`](../lab/sft/windowing_toy.py)) enforces three structural invariants:
1. **Indivisible tool transactions**: Bind every `assistant` message issuing `tool_call_ids = (id_1, ..., id_m)` (including parallel calls) with all $m$ matching `tool` receipt messages into one atomic `TransactionUnit`. If a single verbose receipt exceeds budget, fold only the unsupervised receipt body (`head + tail`) while keeping 100% of assistant tokens intact.
2. **Context-only prefix overlap (`loss_mask = 0`)**: Carry trailing complete `TransactionUnit`s (plus pinned initial task prompt) into window $w > 0$ strictly with `loss_mask = 0`, while advancing active `TransactionUnit`s form an exact disjoint partition across windows.
3. **Monotonic native mask preservation**: Natively masked error turns (`supervisable = False`) remain `loss_mask = 0` in every window and are never reactivated.

Verified across 40 synthetic long trajectories (`103,927` supervisable tokens, `W = 2048`, `overlap = 512`, `seed = 0`):
- **Exact-1x supervised conservation**: **`100.00%`** (`103,927 / 103,927`; `0` dropped, `0` duplicated, vs `73.36%` for naive token chunking).
- **Broken `tool_call <-> tool_receipt` pairs**: **`0`** (vs `506` for naive token chunking and `382` for message-boundary overlap).

---

## 4. 6-Arm Controlled Ablation: Error-Turn Gating vs Bounded NLL Weighting (`weighted_sft_toy.py`)

Instead of dropping an entire multi-turn trajectory when Turn $t$ hits a tool error—which discards the valuable Turn $t+1$ error-recovery demonstration—**Correctness-Gated NLL Weighting** ([`lab/sft/weighted_sft_toy.py`](../lab/sft/weighted_sft_toy.py)) separates deterministic receipt gating from bounded NLL reweighting:

1. **Deterministic receipt gate**: Any turn whose receipt indicates execution/tool failure (`is_error_turn = True`) is locked strictly to **`w_i = 0.0`** (never revived by $w_{\min}$), while remaining in the causal prefix (`loss_mask = 0`) so subsequent verified recovery turns stay grounded in the real error observation.
2. **Format-stripped stabilized NLL multiplier**: On verified clean turns (`is_error_turn = False`), compute detached mean NLL over payload tokens (excluding deterministic call delimiters) with noise-floor stabilization $\tau \ge 0$ so weights relax smoothly toward $1.0$ once clean payload NLL converges:
   $$\tilde{w}_i = \mathrm{clip}\!\left(\left(\frac{\mathrm{NLL}_i^{\mathrm{payload}} + \tau}{\overline{\mathrm{NLL}}_{\mathrm{clean}} + \tau}\right)^\gamma,\; w_{\min},\; w_{\max}\right)$$
3. **Exact token-mass renormalization**: Rescale weights over eligible clean tokens $M_{\mathrm{clean}}$ so effective gradient scale matches standard SFT within $10^{-6}$:
   $$w_t = \tilde{w}_{\mathrm{turn}(t)} \cdot \frac{|M_{\mathrm{clean}}|}{\sum_{u \in M_{\mathrm{clean}}} \tilde{w}_{\mathrm{turn}(u)}}, \qquad \sum_{t \in M_{\mathrm{clean}}} w_t = |M_{\mathrm{clean}}|$$

### 2×3 Factorial Multi-Seed Results (`0.62M` / `623,232` params, `seeds = 0,1,2,3,4`)

Verified on pure CPU (`CUDA_VISIBLE_DEVICES="" python lab/sft/weighted_sft_toy.py --seeds 0,1,2,3,4`, `0.62M`-parameter / `623,232`-parameter Pre-LN causal Transformer, disjoint train/test prompt splits, sample `mean ± std` across 5 seeds):

| SFT Weighting Regime | Routine Acc | Rare Complex Acc | Turn-2 Recovery Acc | Error-Turn Emission |
|---|---:|---:|---:|---:|
| `uniform_ce` | 90.4 ± 12.6% | **44.0 ± 30.3%** | 82.6 ± 9.9% | **21.8 ± 20.1%** |
| `naive_mild_nll` | 19.5 ± 12.4% | **19.7 ± 18.6%** | 74.1 ± 8.2% | **71.2 ± 19.5%** |
| `naive_high_nll` | 0.0 ± 0.0% | **2.8 ± 3.1%** | 62.2 ± 8.1% | **94.0 ± 5.6%** |
| `error_mask_only` | 100.0 ± 0.0% | **94.2 ± 5.6%** | 95.4 ± 5.3% | **0.0 ± 0.0%** |
| `gated_mild_nll` | 100.0 ± 0.0% | **95.1 ± 3.9%** | 95.8 ± 3.1% | **0.0 ± 0.0%** |
| `gated_aggressive_nll` | 99.6 ± 0.3% | **89.3 ± 7.1%** | 94.8 ± 4.6% | **0.0 ± 0.0%** |

Controlled falsification takeaways:
1. **Error-turn gating (`w_err = 0.0`) is the primary causal driver**: Adding `error_mask_only` alone eliminates error emission (`21.8% -> 0.0%`), lifts Routine Acc to `100.0%`, and jumps Rare Complex Acc by **`+50.2 pp`** (`44.0 ± 30.3% -> 94.2 ± 5.6%`) while keeping Turn-1 errors in context for Turn-2 recovery (`95.4 ± 5.3%`).
2. **Aggressive NLL upweighting (`w_max = 3.5, gamma = 1.6`) is counterproductive**: Even with error turns gated out, `gated_aggressive_nll` degrades Rare Complex Acc by **`-4.9 pp`** (`94.2% -> 89.3%`) and increases cross-seed std dev (`5.6% -> 7.1%`) by overfitting noisy mini-batch tail fluctuations.
3. **Mild bounded NLL weighting (`w in [0.5, 1.5], tau = 0.6`) yields a modest positive marginal gain**: `gated_mild_nll` improves Rare Complex Acc to **`95.1 ± 3.9%`** and Turn-2 Recovery Acc to **`95.8 ± 3.1%`** while tightening cross-seed variance.

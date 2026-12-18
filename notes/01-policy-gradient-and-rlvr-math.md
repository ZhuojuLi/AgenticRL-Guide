# 01 · Policy Gradient & RLVR Mathematical Foundations

> Derives the policy-gradient progression from REINFORCE, PPO, and DPO to GRPO, Dr.GRPO, DAPO, GSPO, and CISPO, accompanied by runnable PyTorch reference code in [`lab/rl/grpo_losses.py`](../lab/rl/grpo_losses.py) and [`lab/rl/run_grpo_length_entropy_demo.py`](../lab/rl/run_grpo_length_entropy_demo.py).

---

## 1. REINFORCE: Variance Sources and Unbiased Baseline Proof

Let an autoregressive policy $\pi_\theta(y \mid x) = \prod_{t=1}^{|y|} \pi_\theta(y_t \mid x, y_{<t})$ maximize expected reward $J(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}[R(x, y)]$. By the log-derivative identity:

$$\nabla_\theta J(\theta) = \mathbb{E}_{x, y \sim \pi_\theta}\!\left[R(x, y)\,\nabla_\theta \log \pi_\theta(y \mid x)\right] = \mathbb{E}_{x, y \sim \pi_\theta}\!\left[\sum_{t=1}^{|y|} R(x, y)\,\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right]$$

### 1.1 Why Vanilla REINFORCE Suffers High Variance on Long Sequences
1. **Shared scalar return across thousands of tokens**: Every token receives the same trajectory scalar $R(x, y)$, so gradient variance scales at least linearly with sequence length $T$.
2. **Non-negative reward offset**: When $R(x, y) \in \{0, 1\}$, correct trajectories push probability up while wrong trajectories contribute zero gradient rather than explicitly pushing probability down.

### 1.2 Exact Unbiasedness of State-Only Baselines
For any scalar baseline $b(x)$ independent of the sampled action sequence $y$:

$$\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[b(x)\,\nabla_\theta \log \pi_\theta(y \mid x)\right] = b(x)\sum_y \pi_\theta(y \mid x)\frac{\nabla_\theta \pi_\theta(y \mid x)}{\pi_\theta(y \mid x)} = b(x)\,\nabla_\theta \sum_y \pi_\theta(y \mid x) = b(x)\,\nabla_\theta 1 = 0$$

Hence $g_b = (R(x, y) - b(x))\nabla_\theta \log \pi_\theta(y \mid x)$ is strictly unbiased. Letting $\psi(y) = \|\nabla_\theta \log \pi_\theta(y \mid x)\|_2^2$, minimizing $\mathrm{Var}(g_b)$ yields the minimum-variance baseline:

$$b^*(x) = \frac{\mathbb{E}_{y \sim \pi_\theta}[R(x,y)\,\psi(y)]}{\mathbb{E}_{y \sim \pi_\theta}[\psi(y)]}$$

In practice, group-relative methods approximate $b^*(x)$ using the prompt-group mean $\bar{R}(x) = \frac{1}{G}\sum_{j=1}^G R_j$. Note that Leave-One-Out (`RLOO`) uses $b_{-i}(x) = \frac{1}{G-1}\sum_{j \ne i} R_j$, which satisfies $R_i - \bar{R} = \frac{G-1}{G}(R_i - b_{-i})$—identical up to the deterministic constant $\frac{G-1}{G}$.

---

## 2. PPO: Generalized Advantage Estimation (GAE) and Clipped Surrogate

### 2.1 Generalized Advantage Estimation (Schulman et al., `arXiv:1506.02438`)
With TD residual $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$, GAE takes an exponentially weighted sum over $k$-step estimators:

$$\hat{A}_t^{\mathrm{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-1-t} (\gamma \lambda)^l \delta_{t+l}$$

- $\lambda = 0$: single-step TD $\delta_t$ (low variance, high critic-bias sensitivity);
- $\lambda = 1$: Monte Carlo return minus baseline $\sum_{l=0}^{T-1-t} \gamma^l r_{t+l} - V_\phi(s_t)$ (unbiased, higher variance).

### 2.2 Clipped Surrogate Objective (`arXiv:1707.06347`)
With per-token importance ratio $\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid x, y_{i,<t})}$:

$$\mathcal{L}^{\mathrm{CLIP}}(\theta) = -\mathbb{E}\!\left[\min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \mathrm{clip}\big(\rho_{i,t}(\theta),\, 1-\epsilon_{\mathrm{low}},\, 1+\epsilon_{\mathrm{high}}\big)\hat{A}_{i,t}\Big)\right]$$

- When $\hat{A}_{i,t} > 0$, gradients vanish once $\rho_{i,t} > 1 + \epsilon_{\mathrm{high}}$, bounding positive probability jumps per update.
- When $\hat{A}_{i,t} < 0$, gradients vanish once $\rho_{i,t} < 1 - \epsilon_{\mathrm{low}}$, preventing destructive probability collapse on single negative samples.

---

## 3. DPO: Closed-Form Implicit Reward and Off-Policy Limitations

Starting from the KL-regularized objective $\max_{\pi_\theta} \mathbb{E}[r(x, y)] - \beta\,\mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$, the optimal policy satisfies $r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x)$. Substituting into the Bradley-Terry preference likelihood cancels the partition function $\log Z(x)$ (`arXiv:2305.18290`):

$$\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]$$

**Why offline DPO underperforms on-policy RLVR on multi-turn agent tasks**:
1. **Likelihood displacement**: Maximizing the margin on static pairs $(y_w, y_l)$ can simultaneously reduce absolute likelihood on both $y_w$ and $y_l$, leaking probability mass onto unseen out-of-distribution completions.
2. **Compounding state shift**: Once an agent executes a slightly altered tool call at turn $t$, the subsequent environment observation $o_t$ leaves the static offline dataset support.

---

## 4. GRPO, Schulman `k3` KL, and Normalization Biases

### 4.1 Vanilla GRPO (`arXiv:2402.03300`, `arXiv:2501.12948`)
Eliminating the critic network, GRPO samples $G$ completions $\{y_i\}_{i=1}^G$ per prompt $x$ and normalizes group rewards:

$$\hat{A}_i = \frac{r_i - \mathrm{mean}(\{r_j\}_{j=1}^G)}{\mathrm{std}(\{r_j\}_{j=1}^G) + \varepsilon_{\mathrm{std}}}$$

$$\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{x, \{y_i\}}\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\left(\min\!\big(\rho_{i,t}\hat{A}_i,\, \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\big) - \beta\,\mathbb{D}_{\mathrm{KL}}^{\mathrm{k3}}(\pi_\theta \| \pi_{\mathrm{ref}})\right)\right]$$

### 4.2 Schulman `k1 / k2 / k3` KL Estimators
Let $r = \frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)}$ so $\log r = \log \pi_{\mathrm{ref}}(y) - \log \pi_\theta(y)$:

| Estimator | Formula | Unbiased | Non-Negative | Variance |
|---|---|---|---|---|
| **`k1`** | $-\log r = \log \pi_\theta - \log \pi_{\mathrm{ref}}$ | Yes | No | High |
| **`k2`** | $\frac{1}{2}(\log r)^2$ | No (second-order local approx) | Yes | Low |
| **`k3`** | $(r - 1) - \log r = e^{\log r} - 1 - \log r$ | **Yes** | **Yes ($\ge 0$ pointwise)** | Low (control variate) |

**Proof for `k3`**:
- *Unbiasedness*: $\mathbb{E}_{y \sim \pi_\theta}[r - 1] = \sum_y \pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - 1 = 0$, so $\mathbb{E}_{\pi_\theta}[(r - 1) - \log r] = \mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$.
- *Pointwise non-negativity*: Since $e^u \ge 1 + u$ for all $u \in \mathbb{R}$ with equality iff $u = 0$, setting $u = \log r$ gives $(r - 1) - \log r \ge 0$. In float32/bfloat16, clamp $\log r \in [-20, 20]$ before `expm1` to prevent overflow.

### 4.3 Two Optimization Biases Fixed by Dr.GRPO (`arXiv:2503.20783`)
1. **Response-level $1/|y_i|$ length bias**: Dividing each completion by its own length $|y_i|$ weights every token by $\hat{A}_i / |y_i|$. For wrong completions ($\hat{A}_i < 0$), longer responses incur smaller per-token penalties, incentivizing the policy to **inflate wrong-completion length** to dilute negative gradients.
2. **Question-level $\mathrm{std}$ difficulty bias**: Under binary rewards $r \in \{0, 1\}$, $\mathrm{std} = \sqrt{p(1-p)}$ approaches zero on near-trivial ($p \to 1$) or near-impossible ($p \to 0$) prompts, disproportionately amplifying extreme-difficulty prompts over informative frontier prompts ($p \approx 0.5$).

**Dr.GRPO fix**: Omit group-std division (`scale_rewards="none"`) and normalize by a global constant $G \cdot L_{\max}$:

$$\mathcal{L}_{\mathrm{Dr.GRPO}}(\theta) = -\frac{1}{G \cdot L_{\max}}\sum_{i=1}^G \sum_{t=1}^{|y_i|} \min\!\Big(\rho_{i,t}\,(r_i - \bar{r}),\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\mathrm{low}}, 1+\epsilon_{\mathrm{high}})\,(r_i - \bar{r})\Big)$$

---

## 5. DAPO, GSPO, and CISPO

- **DAPO (`arXiv:2503.14476`)**:
  1. *Clip-Higher*: Asymmetric bounds $[1 - 0.20, 1 + 0.28]$ allow low-probability exploratory tokens ($p \approx 0.01$) to grow during multi-epoch updates, curbing premature entropy collapse.
  2. *Dynamic Sampling*: Filters zero-variance prompt groups ($0$ or $G$ passes) so active batches maintain full effective gradient rank.
  3. *Token-Level Normalization*: Normalizes over total active tokens $\sum_{i=1}^G |y_i|$ across the batch.
- **GSPO & GSPO-token (`arXiv:2507.18071`)**: Replaces noisy per-token ratios on long trajectories and MoE models with the geometric sequence ratio $s_i(\theta) = \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t})}\right)$ (using tightened sequence-scale clip bounds $\epsilon \sim 3\times 10^{-4}$). `GSPO-token` routes per-token advantages via stop-gradient decoupling $s_{i,t}(\theta) = \mathrm{sg}[s_i(\theta)] \cdot \frac{\pi_\theta(y_{i,t})}{\mathrm{sg}[\pi_\theta(y_{i,t})]}$.
- **CISPO (`arXiv:2506.13585`)**: Applies stop-gradient clipped IS weights $-\mathrm{sg}[\mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\mathrm{low}}, 1+\epsilon_{\mathrm{high}})]\,\hat{A}_{i,t}\log \pi_\theta(y_{i,t})$ so out-of-band tokens retain bounded gradient flow rather than hard zeroing.

---

## 6. Reproducible Verification (`lab/rl/run_grpo_length_entropy_demo.py`)

Running `CUDA_VISIBLE_DEVICES="" python lab/rl/run_grpo_length_entropy_demo.py` (`seed=2026`) trains an autoregressive policy with a 3-way strategy head (`common_valid`, `rare_valid`, `wrong_branch`) and a geometric continuation head on `wrong_branch`:

| Variant | Wrong E[Len] (Init -> Final) | Strategy Entropy (Init -> Final) | Valid Prob | Rare-Alt Prob |
|---|---:|---:|---:|---:|
| `grpo` | 6.00 -> **38.66** | 0.835 -> 0.235 | 0.9962 | 0.0541 |
| `dr_grpo` | 6.00 -> **16.19** | 0.835 -> 0.246 | 0.9982 | 0.0621 |
| `dapo` | 6.00 -> **16.42** | 0.835 -> 0.264 | 0.9996 | 0.0730 |

Vanilla GRPO inflates expected wrong-branch length from `6.00` to `38.66` (`6.4x`), whereas Dr.GRPO and DAPO cut this artifact by more than half (`16.19` and `16.42`), and DAPO's asymmetric `eps_high=0.28` preserves `+34.9%` higher probability on the rare valid branch (`0.0730` vs `0.0541`).

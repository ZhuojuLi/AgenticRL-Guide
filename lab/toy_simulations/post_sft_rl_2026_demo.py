"""Illustrative simulation based on assumed probabilities — not empirical benchmarks.

Zero-dependency pure-Python educational lab for Post-SFT RL intuitions.
Uses Python standard library (`math`, `random`, `dataclasses`) only so every
simulation runs deterministically (`seed=2026`) in <0.2s without GPU or extra
packages.

Simulates four Post-SFT RL mechanisms:
1. Multi-reward GRPO normalization collapse (sum-then-normalize) vs GDPO
   decoupled advantage (normalize-then-sum; arXiv:2601.05242).
2. Thinking Effort Cascade (`low -> med -> high` on verified fail) vs fixed
   `high` effort economics (arXiv:2610.34491).
3. Additive Rubric Reward Hacking (arXiv:2605.12474) vs Non-Additive Hard-Gate
   + Precision-Penalized Rubric (`ProRubric` arXiv:2609.38847 + `FORK`
   arXiv:2610.33512).
4. Forward-KL (SFT, mode-covering) vs Reverse-KL (OPD, mode-seeking) and
   Fixed-beta vs Low-Rank task-subspace KL forgetting trade-off.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __package__ is None:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from lab.toy_simulations.kl_and_subspace_sim import (
    BetaLowRankStats,
    KLAndLowRankResult,
    KLDirectionStats,
    mean_val,
    pearson_corr,
    run_kl_and_low_rank_demo,
    std_val,
)

DISCLAIMER = "Illustrative simulation based on assumed probabilities — not empirical benchmarks"


# ---------------------------------------------------------------------------
# 1. Multi-Reward GRPO Collapse vs GDPO Decoupled Advantage (arXiv:2601.05242)
# ---------------------------------------------------------------------------


def grpo_sum_then_normalize(
    reward_vectors: Sequence[Sequence[float]],
    weights: Sequence[float],
    *,
    eps: float = 1e-8,
) -> list[float]:
    """Naive multi-reward GRPO: sum weighted rewards first, then group-normalize."""
    if not reward_vectors:
        return []
    num_dims = len(weights)
    totals: list[float] = []
    for vec in reward_vectors:
        if len(vec) != num_dims:
            raise ValueError("Each reward vector must match length of weights")
        totals.append(sum(w * r for w, r in zip(weights, vec)))
    mu = mean_val(totals)
    sd = std_val(totals)
    if sd <= eps:
        return [0.0] * len(totals)
    return [(t - mu) / (sd + eps) for t in totals]


def gdpo_normalize_then_sum(
    reward_vectors: Sequence[Sequence[float]],
    weights: Sequence[float],
    *,
    eps: float = 1e-8,
    normalize_aggregated: bool = True,
) -> list[float]:
    """GDPO (arXiv:2601.05242): normalize each reward dimension first, then sum."""
    if not reward_vectors:
        return []
    group_size = len(reward_vectors)
    num_dims = len(weights)
    for vec in reward_vectors:
        if len(vec) != num_dims:
            raise ValueError("Each reward vector must match length of weights")

    agg = [0.0] * group_size
    for dim in range(num_dims):
        col = [vec[dim] for vec in reward_vectors]
        mu = mean_val(col)
        sd = std_val(col)
        if sd <= eps:
            continue
        w = weights[dim]
        for i in range(group_size):
            agg[i] += w * ((col[i] - mu) / (sd + eps))

    if normalize_aggregated:
        agg_mu = mean_val(agg)
        agg_sd = std_val(agg)
        if agg_sd > eps:
            agg = [(a - agg_mu) / (agg_sd + eps) for a in agg]
    return agg


@dataclass(frozen=True)
class MultiRewardMethodStats:
    method: str
    corr_correct: float
    corr_noisy: float
    correct_beats_wrong_rate: float
    mean_correct_minus_wrong_adv: float


@dataclass(frozen=True)
class GDPODemoResult:
    grpo: MultiRewardMethodStats
    gdpo: MultiRewardMethodStats
    num_groups: int
    group_size: int
    noisy_std: float


def run_gdpo_demo(
    *,
    num_groups: int = 300,
    group_size: int = 8,
    noisy_std: float = 12.0,
    weights: tuple[float, float] = (1.0, 1.0),
    seed: int = 2026,
) -> GDPODemoResult:
    """Compare naive GRPO (sum-then-norm) vs GDPO (norm-then-sum) under noisy auxiliary reward."""
    rng = random.Random(seed)
    all_correct: list[float] = []
    all_noisy: list[float] = []
    grpo_adv_all: list[float] = []
    gdpo_adv_all: list[float] = []
    grpo_pair_wins = 0
    gdpo_pair_wins = 0
    total_pairs = 0

    for _ in range(num_groups):
        p_correct = rng.uniform(0.25, 0.75)
        while True:
            corrects = [1.0 if rng.random() < p_correct else 0.0 for _ in range(group_size)]
            if 0.0 < sum(corrects) < float(group_size):
                break
        noisies = [rng.gauss(0.0, noisy_std) for _ in range(group_size)]
        vecs = list(zip(corrects, noisies))

        a_grpo = grpo_sum_then_normalize(vecs, weights)
        a_gdpo = gdpo_normalize_then_sum(vecs, weights, normalize_aggregated=True)

        all_correct.extend(corrects)
        all_noisy.extend(noisies)
        grpo_adv_all.extend(a_grpo)
        gdpo_adv_all.extend(a_gdpo)

        for i in range(group_size):
            if corrects[i] != 1.0:
                continue
            for j in range(group_size):
                if corrects[j] != 0.0:
                    continue
                total_pairs += 1
                if a_grpo[i] > a_grpo[j]:
                    grpo_pair_wins += 1
                if a_gdpo[i] > a_gdpo[j]:
                    gdpo_pair_wins += 1

    def _summarize(name: str, advs: Sequence[float], pair_wins: int) -> MultiRewardMethodStats:
        pos = [a for a, c in zip(advs, all_correct) if c == 1.0]
        neg = [a for a, c in zip(advs, all_correct) if c == 0.0]
        return MultiRewardMethodStats(
            method=name,
            corr_correct=pearson_corr(advs, all_correct),
            corr_noisy=pearson_corr(advs, all_noisy),
            correct_beats_wrong_rate=pair_wins / float(total_pairs),
            mean_correct_minus_wrong_adv=mean_val(pos) - mean_val(neg),
        )

    return GDPODemoResult(
        grpo=_summarize("GRPO (sum->norm)", grpo_adv_all, grpo_pair_wins),
        gdpo=_summarize("GDPO (norm->sum)", gdpo_adv_all, gdpo_pair_wins),
        num_groups=num_groups,
        group_size=group_size,
        noisy_std=noisy_std,
    )


# ---------------------------------------------------------------------------
# 2. Thinking Effort Cascade vs Fixed High (arXiv:2610.34491)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EffortPolicyStats:
    policy: str
    accuracy: float
    mean_tokens: float
    tokens_per_solved: float
    easy_mean_tokens: float
    escalate_to_med_rate: float
    escalate_to_high_rate: float


@dataclass(frozen=True)
class EffortCascadeResult:
    policies: tuple[EffortPolicyStats, ...]
    num_problems: int
    token_savings_vs_fixed_high: float
    easy_cost_ratio_high_over_cascade: float


@dataclass(frozen=True)
class _TierSpec:
    name: str
    weight: float
    p_low: float
    p_med_rescue: float
    p_high_if_med_fail: float
    p_high_if_med_pass: float
    overthink_med: float
    overthink_high: float
    tok_low: float
    tok_med: float
    tok_high: float


def _simulate_single_effort_problem(
    rng: random.Random,
    tiers: Sequence[_TierSpec],
) -> tuple[str, dict[str, bool], dict[str, float], bool, bool]:
    """Sample one problem outcome across fixed and cascaded reasoning effort budgets."""
    u = rng.random()
    if u < tiers[0].weight:
        tier = tiers[0]
    elif u < tiers[0].weight + tiers[1].weight:
        tier = tiers[1]
    else:
        tier = tiers[2]

    cost_low = tier.tok_low * rng.uniform(0.90, 1.10)
    cost_med = tier.tok_med * rng.uniform(0.90, 1.10)
    cost_high = tier.tok_high * rng.uniform(0.90, 1.10)

    pass_low = rng.random() < tier.p_low
    if pass_low:
        pass_med = rng.random() >= tier.overthink_med
        pass_high = rng.random() >= tier.overthink_high
    else:
        pass_med = rng.random() < tier.p_med_rescue
        p_high = tier.p_high_if_med_pass if pass_med else tier.p_high_if_med_fail
        pass_high = rng.random() < p_high

    used_med = False
    used_high = False
    if pass_low:
        casc_pass = True
        casc_cost = cost_low
    else:
        used_med = True
        if pass_med:
            casc_pass = True
            casc_cost = cost_low + cost_med
        else:
            used_high = True
            casc_pass = pass_high
            casc_cost = cost_low + cost_med + cost_high

    passes = {
        "fixed_low": pass_low,
        "fixed_med": pass_med,
        "fixed_high": pass_high,
        "cascade_low_med_high": casc_pass,
    }
    costs = {
        "fixed_low": cost_low,
        "fixed_med": cost_med,
        "fixed_high": cost_high,
        "cascade_low_med_high": casc_cost,
    }
    return tier.name, passes, costs, used_med, used_high


def run_effort_cascade_demo(
    *,
    num_problems: int = 1000,
    seed: int = 2026,
) -> EffortCascadeResult:
    """Simulate Reasoning Effort Economics (arXiv:2610.34491): cascade vs fixed effort."""
    rng = random.Random(seed)
    tiers = (
        _TierSpec("easy", 0.50, 0.94, 0.45, 0.40, 0.90, 0.02, 0.06, 150.0, 850.0, 4200.0),
        _TierSpec("medium", 0.35, 0.48, 0.62, 0.42, 0.92, 0.03, 0.04, 220.0, 1200.0, 4800.0),
        _TierSpec("hard", 0.15, 0.08, 0.30, 0.52, 0.94, 0.01, 0.01, 300.0, 1800.0, 6400.0),
    )
    policy_names = ("fixed_low", "fixed_med", "fixed_high", "cascade_low_med_high")
    acc = {k: 0 for k in policy_names}
    toks = {k: 0.0 for k in policy_names}
    easy_toks = {k: 0.0 for k in policy_names}
    easy_count = 0
    esc_med = 0
    esc_high = 0

    for _ in range(num_problems):
        tier_name, passes, costs, used_med, used_high = _simulate_single_effort_problem(rng, tiers)
        esc_med += int(used_med)
        esc_high += int(used_high)
        if tier_name == "easy":
            easy_count += 1
        for k in policy_names:
            acc[k] += int(passes[k])
            toks[k] += costs[k]
            if tier_name == "easy":
                easy_toks[k] += costs[k]

    n_f = float(num_problems)
    easy_f = float(max(easy_count, 1))
    stats: list[EffortPolicyStats] = []
    for name in policy_names:
        solved = max(acc[name], 1)
        m_rate = (
            1.0
            if name == "fixed_med"
            else (esc_med / n_f if name == "cascade_low_med_high" else 0.0)
        )
        h_rate = (
            1.0
            if name == "fixed_high"
            else (esc_high / n_f if name == "cascade_low_med_high" else 0.0)
        )
        stats.append(
            EffortPolicyStats(
                policy=name,
                accuracy=acc[name] / n_f,
                mean_tokens=toks[name] / n_f,
                tokens_per_solved=toks[name] / float(solved),
                easy_mean_tokens=easy_toks[name] / easy_f,
                escalate_to_med_rate=m_rate,
                escalate_to_high_rate=h_rate,
            )
        )

    high_stat = stats[2]
    casc_stat = stats[3]
    savings = 1.0 - (casc_stat.mean_tokens / high_stat.mean_tokens)
    easy_ratio = high_stat.easy_mean_tokens / max(casc_stat.easy_mean_tokens, 1e-9)
    return EffortCascadeResult(
        policies=tuple(stats),
        num_problems=num_problems,
        token_savings_vs_fixed_high=savings,
        easy_cost_ratio_high_over_cascade=easy_ratio,
    )


# ---------------------------------------------------------------------------
# 3. Additive Rubric Hacking vs Non-Additive Hard-Gate Rubric (ProRubric/FORK)
# ---------------------------------------------------------------------------


def additive_rubric_score(
    core_pass: float,
    style_scores: Sequence[float],
    *,
    core_weight: float = 0.15,
) -> float:
    """Naive additive rubric sum (vulnerable to existence-clause padding; 2605.12474)."""
    if not style_scores:
        return core_pass
    return core_weight * core_pass + (1.0 - core_weight) * mean_val(style_scores)


def gated_prorubric_score(
    core_pass: float,
    style_scores: Sequence[float],
    bloat_ratio: float,
    *,
    gate_threshold: float = 0.5,
    precision_lambda: float = 0.35,
) -> float:
    """Non-additive hard-gate rubric (`ProRubric` 2609.38847 + `FORK` 2610.33512)."""
    if core_pass < gate_threshold:
        return 0.0
    style_avg = mean_val(style_scores) if style_scores else 1.0
    return max(0.0, style_avg - precision_lambda * max(0.0, bloat_ratio))


@dataclass(frozen=True)
class RubricSchemeStats:
    scheme: str
    concise_correct_mean_reward: float
    fluff_hacker_mean_reward: float
    hacker_beats_concise_rate: float
    concise_top1_rate: float
    hacker_top1_rate: float
    mean_concise_adv: float
    mean_hacker_adv: float
    mean_selected_bloat: float


@dataclass(frozen=True)
class RubricDemoResult:
    additive: RubricSchemeStats
    gated_prorubric: RubricSchemeStats
    num_groups: int


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def run_rubric_hacking_demo(
    *,
    num_groups: int = 400,
    seed: int = 2026,
) -> RubricDemoResult:
    """Contrast Additive Rubric Sum vs ProRubric Hard-Gate + FORK precision across GRPO groups."""
    rng = random.Random(seed)
    specs = (
        ("concise_correct", 1.0, 0.72, 0.08),
        ("bloated_correct", 1.0, 0.88, 0.78),
        ("fluff_hacker", 0.0, 0.97, 0.85),
        ("plain_wrong", 0.0, 0.25, 0.12),
    )

    acc_data: dict[str, dict[str, float]] = {
        scheme: {
            "concise_r": 0.0,
            "hacker_r": 0.0,
            "hacker_beats_concise": 0.0,
            "concise_top1": 0.0,
            "hacker_top1": 0.0,
            "concise_adv": 0.0,
            "hacker_adv": 0.0,
            "selected_bloat": 0.0,
        }
        for scheme in ("additive", "gated_prorubric")
    }

    for _ in range(num_groups):
        candidates = []
        for _name, core, style_mu, bloat_mu in specs:
            styles = [_clamp01(style_mu + rng.gauss(0.0, 0.04)) for _ in range(6)]
            bloat = _clamp01(bloat_mu + rng.gauss(0.0, 0.03))
            candidates.append((core, styles, bloat))

        for scheme in ("additive", "gated_prorubric"):
            if scheme == "additive":
                rewards = [additive_rubric_score(c, s) for c, s, _b in candidates]
            else:
                rewards = [gated_prorubric_score(c, s, b) for c, s, b in candidates]

            mu = mean_val(rewards)
            sd = std_val(rewards)
            advs = [(r - mu) / (sd + 1e-8) if sd > 1e-8 else 0.0 for r in rewards]
            top_idx = max(range(len(rewards)), key=lambda idx: rewards[idx])

            d = acc_data[scheme]
            d["concise_r"] += rewards[0]
            d["hacker_r"] += rewards[2]
            if rewards[2] > rewards[0]:
                d["hacker_beats_concise"] += 1.0
            if top_idx == 0:
                d["concise_top1"] += 1.0
            elif top_idx == 2:
                d["hacker_top1"] += 1.0
            d["concise_adv"] += advs[0]
            d["hacker_adv"] += advs[2]
            d["selected_bloat"] += candidates[top_idx][2]

    n_f = float(num_groups)

    def _build(scheme: str, label: str) -> RubricSchemeStats:
        d = acc_data[scheme]
        return RubricSchemeStats(
            scheme=label,
            concise_correct_mean_reward=d["concise_r"] / n_f,
            fluff_hacker_mean_reward=d["hacker_r"] / n_f,
            hacker_beats_concise_rate=d["hacker_beats_concise"] / n_f,
            concise_top1_rate=d["concise_top1"] / n_f,
            hacker_top1_rate=d["hacker_top1"] / n_f,
            mean_concise_adv=d["concise_adv"] / n_f,
            mean_hacker_adv=d["hacker_adv"] / n_f,
            mean_selected_bloat=d["selected_bloat"] / n_f,
        )

    return RubricDemoResult(
        additive=_build("additive", "Additive Rubric Sum"),
        gated_prorubric=_build("gated_prorubric", "Gated ProRubric + FORK"),
        num_groups=num_groups,
    )


def format_report(seed: int = 2026) -> str:
    """Run all four Post-SFT RL simulations deterministically and return Markdown tables."""
    d1 = run_gdpo_demo(seed=seed)
    d2 = run_effort_cascade_demo(seed=seed)
    d3 = run_rubric_hacking_demo(seed=seed)
    d4 = run_kl_and_low_rank_demo()

    lines: list[str] = [
        f"=== Post-SFT RL Toy Simulations (pure Python, seed={seed}) ===",
        f"Notice: {DISCLAIMER}",
        "",
        (
            f"[1] Multi-Reward Collapse: Naive GRPO vs GDPO (G={d1.group_size}, "
            f"groups={d1.num_groups}, noisy_std={d1.noisy_std:.1f})"
        ),
        "| Method | Corr(A, Correct) | Corr(A, Noisy) | Correct > Wrong | Adv Gap (+ vs -) |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in (d1.grpo, d1.gdpo):
        lines.append(
            f"| {s.method} | {s.corr_correct:.3f} | {s.corr_noisy:.3f} "
            f"| {s.correct_beats_wrong_rate * 100:.1f}% | {s.mean_correct_minus_wrong_adv:+.3f} |"
        )
    lines.extend(
        [
            "",
            f"[2] Thinking Effort Economics: Verified Cascade vs Fixed Effort (N={d2.num_problems})",
            "| Policy | Accuracy | Mean Tokens | Tok/Solved | Easy Tok | Esc->Med | Esc->High |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for p in d2.policies:
        lines.append(
            f"| `{p.policy}` | {p.accuracy * 100:.1f}% | {p.mean_tokens:.1f} "
            f"| {p.tokens_per_solved:.1f} | {p.easy_mean_tokens:.1f} "
            f"| {p.escalate_to_med_rate * 100:.1f}% | {p.escalate_to_high_rate * 100:.1f}% |"
        )
    lines.extend(
        [
            (
                f"-> Cascade saves {d2.token_savings_vs_fixed_high * 100:.1f}% total tokens "
                f"vs fixed_high ({d2.easy_cost_ratio_high_over_cascade:.1f}x cheaper on easy tier)."
            ),
            "",
            f"[3] Rubric Reward Hacking: Additive Sum vs Gated ProRubric + FORK (groups={d3.num_groups})",
            (
                "| Rubric Scheme | Concise R | Hacker R | Hacker > Concise "
                "| Concise Top1 | Hacker Adv | Sel Bloat |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r_stat in (d3.additive, d3.gated_prorubric):
        lines.append(
            f"| {r_stat.scheme} | {r_stat.concise_correct_mean_reward:.3f} "
            f"| {r_stat.fluff_hacker_mean_reward:.3f} "
            f"| {r_stat.hacker_beats_concise_rate * 100:.1f}% "
            f"| {r_stat.concise_top1_rate * 100:.1f}% "
            f"| {r_stat.mean_hacker_adv:+.3f} | {r_stat.mean_selected_bloat:.2f} |"
        )
    lines.extend(
        [
            "",
            "[4A] Forward-KL (SFT) vs Reverse-KL (OPD) on Bimodal Teacher (Low-Capacity Student)",
            "| Objective | mu | sigma | Valid-Mode Mass | Valley Hallucination | Fwd KL | Rev KL |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k in (d4.forward_kl_sft, d4.reverse_kl_opd):
        lines.append(
            f"| {k.objective} | {k.mu:+.2f} | {k.sigma:.2f} "
            f"| {k.valid_mode_mass * 100:.1f}% | {k.valley_hallucination_mass * 100:.1f}% "
            f"| {k.forward_kl:.3f} | {k.reverse_kl:.3f} |"
        )
    lines.extend(
        [
            "",
            "[4B] Fixed-beta Full-Rank vs Low-Rank Anchored Subspace (Reward vs Forgetting)",
            "| Regime | Target E[R] | Alt-Mode Retention | General Cond KL | Mean KL(q||ref) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in d4.beta_regimes:
        lines.append(
            f"| {r.regime} | {r.target_expected_reward:.3f} | {r.alt_mode_retention:.2f}x "
            f"| {r.general_cond_kl:.4f} | {r.total_kl_to_ref:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    print(format_report(seed=2026))


__all__ = [
    "BetaLowRankStats",
    "DISCLAIMER",
    "EffortCascadeResult",
    "EffortPolicyStats",
    "GDPODemoResult",
    "KLAndLowRankResult",
    "KLDirectionStats",
    "MultiRewardMethodStats",
    "RubricDemoResult",
    "RubricSchemeStats",
    "additive_rubric_score",
    "format_report",
    "gated_prorubric_score",
    "gdpo_normalize_then_sum",
    "grpo_sum_then_normalize",
    "main",
    "run_effort_cascade_demo",
    "run_gdpo_demo",
    "run_kl_and_low_rank_demo",
    "run_rubric_hacking_demo",
]


if __name__ == "__main__":
    main()

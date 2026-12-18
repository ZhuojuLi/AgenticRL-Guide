"""Statistical rigor utilities for long-horizon coding & RLVR evaluations.

Implements:
- Numerically stable unbiased pass@k estimator (Chen et al., 2021).
- Cluster-aware paired bootstrap confidence intervals (equal weight per repo family).
- Exact (small C) or Monte Carlo paired sign-flip permutation test.
- Holm-Bonferroni FWER adjustment for multiple primary contrasts.
- Exploration-vs-exploitation narrowing diagnostic across pass@1 / pass@k.
- Exact binomial MCQ chance-guessing filter (k=16 vs Pass@4 68.4% random-guess trap).
- Single-label cascade vs parallel multi-label order-permutation drift audit (arXiv:2611.13140).
- Total Variation (TV) distance bound check for D^2 diversity coreset curation.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Unbiased estimator 1 - C(n - c, k) / C(n, k) without factorial overflow."""
    if n <= 0 or k <= 0 or k > n:
        raise ValueError(f"Require 0 < k <= n, got n={n}, k={k}")
    if c < 0 or c > n:
        raise ValueError(f"Require 0 <= c <= n, got n={n}, c={c}")
    if n - c < k:
        return 1.0
    fail_prob = 1.0
    for i in range(n - c + 1, n + 1):
        fail_prob *= 1.0 - (k / float(i))
    return 1.0 - fail_prob


def dataset_pass_at_k(
    counts: Sequence[tuple[int, int]],
    ks: Sequence[int],
) -> dict[int, float]:
    """Compute mean unbiased pass@k across a list of (n, c) per-problem pairs."""
    if not counts:
        raise ValueError("counts must be non-empty")
    out: dict[int, float] = {}
    for k in ks:
        vals = [pass_at_k_unbiased(n, c, k) for n, c in counts]
        out[k] = sum(vals) / len(vals)
    return out


def cluster_deltas(
    item_deltas: Mapping[str, float],
    item_to_cluster: Mapping[str, str],
) -> dict[str, float]:
    """Aggregate paired within-item deltas with equal weight per cluster (e.g. repo family)."""
    buckets: dict[str, list[float]] = {}
    for item_id, delta in item_deltas.items():
        if item_id not in item_to_cluster:
            raise KeyError(f"Missing cluster mapping for item_id={item_id}")
        buckets.setdefault(item_to_cluster[item_id], []).append(float(delta))
    return {cid: sum(vals) / len(vals) for cid, vals in sorted(buckets.items())}


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    ci_low: float
    ci_high: float
    n_clusters: int
    n_resamples: int


def paired_cluster_bootstrap_ci(
    cluster_diffs: Sequence[float],
    *,
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> BootstrapCI:
    """Paired percentile bootstrap CI over independent clusters (e.g. repo families)."""
    diffs = [float(x) for x in cluster_diffs]
    n = len(diffs)
    if n == 0:
        raise ValueError("cluster_diffs must be non-empty")
    rng = random.Random(seed)
    obs = sum(diffs) / n
    samples = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()
    low_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    high_idx = max(0, min(n_resamples - 1, int(math.floor((1.0 - alpha / 2.0) * n_resamples))))
    return BootstrapCI(
        mean=obs,
        ci_low=samples[low_idx],
        ci_high=samples[high_idx],
        n_clusters=n,
        n_resamples=n_resamples,
    )


def paired_sign_flip_pvalue(
    cluster_diffs: Sequence[float],
    *,
    alternative: str = "two-sided",
    max_exact_clusters: int = 16,
    n_permutations: int = 20_000,
    seed: int = 42,
) -> float:
    """Paired sign-flip randomization test (exact when C <= max_exact_clusters)."""
    diffs = [float(x) for x in cluster_diffs]
    n = len(diffs)
    if n == 0:
        raise ValueError("cluster_diffs must be non-empty")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"Unsupported alternative: {alternative}")

    obs = sum(diffs) / n
    eps = 1e-12

    def is_extreme(val: float) -> bool:
        if alternative == "greater":
            return val >= obs - eps
        if alternative == "less":
            return val <= obs + eps
        return abs(val) >= abs(obs) - eps

    if n <= max_exact_clusters:
        total = 1 << n
        extreme = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            stat = sum(s * d for s, d in zip(signs, diffs)) / n
            if is_extreme(stat):
                extreme += 1
        return extreme / float(total)

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        stat = sum((1.0 if rng.getrandbits(1) else -1.0) * d for d in diffs) / n
        if is_extreme(stat):
            extreme += 1
    return (extreme + 1.0) / float(n_permutations + 1)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if p < 0.0 or p > 1.0:
            raise ValueError(f"p-value out of [0, 1]: {p}")
        candidate = (m - rank) * p
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


@dataclass(frozen=True)
class DiversityDiagnostic:
    sft_pass_at_1: float
    rl_pass_at_1: float
    sft_pass_at_k: float
    rl_pass_at_k: float
    narrowing_delta: float
    rl_only_solved: int
    sft_only_solved: int
    both_solved: int


def diagnose_sharpening_vs_expansion(
    sft_counts: Iterable[tuple[int, int]],
    rl_counts: Iterable[tuple[int, int]],
    k: int = 32,
) -> DiversityDiagnostic:
    """Compare SFT vs RL pass@1 and pass@k to detect distribution sharpening."""
    sft_list = list(sft_counts)
    rl_list = list(rl_counts)
    if len(sft_list) != len(rl_list) or not sft_list:
        raise ValueError("sft_counts and rl_counts must have equal non-zero length")
    s1 = dataset_pass_at_k(sft_list, [1, k])
    r1 = dataset_pass_at_k(rl_list, [1, k])
    rl_only = sum(1 for (_, cs), (_, cr) in zip(sft_list, rl_list) if cs == 0 and cr > 0)
    sft_only = sum(1 for (_, cs), (_, cr) in zip(sft_list, rl_list) if cs > 0 and cr == 0)
    both = sum(1 for (_, cs), (_, cr) in zip(sft_list, rl_list) if cs > 0 and cr > 0)
    narrowing = (r1[k] - s1[k]) - (r1[1] - s1[1])
    return DiversityDiagnostic(
        sft_pass_at_1=s1[1],
        rl_pass_at_1=r1[1],
        sft_pass_at_k=s1[k],
        rl_pass_at_k=r1[k],
        narrowing_delta=narrowing,
        rl_only_solved=rl_only,
        sft_only_solved=sft_only,
        both_solved=both,
    )


def mcq_binomial_chance_pvalue(n: int, c: int, num_options: int = 4) -> float:
    """Exact upper-tail p-value P(X >= c) under null H_0: X ~ Binomial(n, 1 / num_options)."""
    if n <= 0 or num_options <= 1:
        raise ValueError(
            f"Require n > 0 and num_options > 1, got n={n}, num_options={num_options}"
        )
    if c <= 0:
        return 1.0
    if c > n:
        return 0.0
    p0 = 1.0 / float(num_options)
    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    tail = 0.0
    for k in range(c, n + 1):
        log_pmf = (
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * log_p
            + (n - k) * log_q
        )
        tail += math.exp(log_pmf)
    return min(1.0, max(0.0, tail))


def mcq_min_passes_above_chance(n: int = 16, num_options: int = 4, alpha: float = 0.10) -> int:
    """Smallest pass count c in {1..n} rejecting blind guessing at level alpha (strict p < alpha)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    for c in range(1, n + 1):
        if mcq_binomial_chance_pvalue(n, c, num_options=num_options) < alpha:
            return c
    return n + 1


def single_vs_multilabel_order_drift_pp(
    item_active_axes: Sequence[Sequence[str]],
    axis_order: Sequence[str],
) -> tuple[float, float]:
    """Return (single_label_max_drift_pp, multi_label_max_drift_pp) across reversed axis_order.

    Demonstrates arXiv:2611.13140: when failure causes co-occur on the same item, first-match
    single-label cascades shift bucket shares dramatically under order reversal, while parallel
    multi-label shares have 0.0 drift.
    """
    items = [set(ax) for ax in item_active_axes if ax]
    order = list(axis_order)
    if not items or not order:
        raise ValueError("item_active_axes and axis_order must be non-empty")
    rev_order = list(reversed(order))
    total = float(len(items))

    def _single_shares(ord_axes: Sequence[str]) -> dict[str, float]:
        counts = {a: 0 for a in ord_axes}
        for active in items:
            for a in ord_axes:
                if a in active:
                    counts[a] += 1
                    break
        return {a: 100.0 * counts[a] / total for a in ord_axes}

    def _multi_shares(ord_axes: Sequence[str]) -> dict[str, float]:
        return {a: 100.0 * sum(1 for active in items if a in active) / total for a in ord_axes}

    s_fwd, s_rev = _single_shares(order), _single_shares(rev_order)
    m_fwd, m_rev = _multi_shares(order), _multi_shares(rev_order)
    single_drift = max(abs(s_fwd[a] - s_rev[a]) for a in order)
    multi_drift = max(abs(m_fwd[a] - m_rev[a]) for a in order)
    return single_drift, multi_drift


def total_variation_distance(
    full_counts: Mapping[str, float],
    sample_counts: Mapping[str, float],
) -> float:
    """Compute exact Total Variation distance 0.5 * sum_x |P(x) - Q(x)| for coreset fidelity."""
    tot_p = float(sum(full_counts.values()))
    tot_q = float(sum(sample_counts.values()))
    if tot_p <= 0.0 or tot_q <= 0.0:
        raise ValueError("Both count distributions must have positive total mass")
    keys = set(full_counts.keys()) | set(sample_counts.keys())
    return 0.5 * sum(
        abs(float(full_counts.get(k, 0.0)) / tot_p - float(sample_counts.get(k, 0.0)) / tot_q)
        for k in keys
    )

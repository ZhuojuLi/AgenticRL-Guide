"""Statistical rigor utilities for long-horizon coding & RLVR evaluations.

Implements:
- Numerically stable unbiased pass@k estimator (Chen et al., 2021).
- Cluster-aware paired bootstrap confidence intervals (equal weight per repo family).
- Exact (small C) or Monte Carlo paired sign-flip permutation test.
- Holm-Bonferroni FWER adjustment for multiple primary contrasts.
- Exploration-vs-exploitation narrowing diagnostic across pass@1 / pass@k.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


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
    counts: Sequence[Tuple[int, int]],
    ks: Sequence[int],
) -> Dict[int, float]:
    """Compute mean unbiased pass@k across a list of (n, c) per-problem pairs."""
    if not counts:
        raise ValueError("counts must be non-empty")
    out: Dict[int, float] = {}
    for k in ks:
        vals = [pass_at_k_unbiased(n, c, k) for n, c in counts]
        out[k] = sum(vals) / len(vals)
    return out


def cluster_deltas(
    item_deltas: Mapping[str, float],
    item_to_cluster: Mapping[str, str],
) -> Dict[str, float]:
    """Aggregate paired within-item deltas with equal weight per cluster (e.g. repo family)."""
    buckets: Dict[str, List[float]] = {}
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


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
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
    sft_counts: Iterable[Tuple[int, int]],
    rl_counts: Iterable[Tuple[int, int]],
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

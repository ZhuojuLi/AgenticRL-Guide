"""Unit tests for statistical rigor utilities in lab/rl/eval_stats.py."""

from __future__ import annotations

import random

import pytest

from lab.rl.eval_stats import (
    cluster_deltas,
    dataset_pass_at_k,
    diagnose_sharpening_vs_expansion,
    holm_bonferroni,
    mcq_binomial_chance_pvalue,
    mcq_min_passes_above_chance,
    paired_cluster_bootstrap_ci,
    paired_sign_flip_pvalue,
    pass_at_k_unbiased,
    single_vs_multilabel_order_drift_pp,
    total_variation_distance,
)


def test_pass_at_k_exact_combinatorics_and_large_n_stability() -> None:
    # Exact check: n=5, c=2, k=2 -> 1 - C(3,2)/C(5,2) = 1 - 3/10 = 0.7
    assert pass_at_k_unbiased(5, 2, 2) == pytest.approx(0.7)
    assert pass_at_k_unbiased(10, 0, 5) == 0.0
    assert pass_at_k_unbiased(10, 6, 5) == 1.0  # n - c = 4 < k = 5
    # Large n where math.comb / float factorial would overflow: must stay finite in [0, 1]
    val = pass_at_k_unbiased(500, 10, 32)
    assert 0.0 < val < 1.0


def test_pass_at_k_unbiased_via_monte_carlo() -> None:
    rng = random.Random(123)
    p = 0.25
    n, k = 16, 4
    true_pass_k = 1.0 - (1.0 - p) ** k
    trials = 40_000
    est_sum = 0.0
    naive_sum = 0.0
    for _ in range(trials):
        c = sum(1 for _ in range(n) if rng.random() < p)
        est_sum += pass_at_k_unbiased(n, c, k)
        naive_sum += 1.0 - (1.0 - c / n) ** k
    unbiased_mean = est_sum / trials
    naive_mean = naive_sum / trials
    assert abs(unbiased_mean - true_pass_k) < 0.005
    # Naive plugin estimator strictly underestimates due to Jensen's inequality.
    assert naive_mean < true_pass_k - 0.01


def test_cluster_deltas_equal_weight_per_repo_family() -> None:
    item_deltas = {"r1_a": 0.0, "r1_b": 0.0, "r1_c": 0.0, "r2_a": 1.0}
    mapping = {"r1_a": "repo1", "r1_b": "repo1", "r1_c": "repo1", "r2_a": "repo2"}
    cd = cluster_deltas(item_deltas, mapping)
    assert cd == {"repo1": 0.0, "repo2": 1.0}
    # Equal weight per repo family gives 0.5 rather than item-weighted 0.25.
    assert sum(cd.values()) / len(cd) == pytest.approx(0.5)


def test_paired_sign_flip_exact_and_bootstrap_ci() -> None:
    # 8 strictly positive clusters -> exact two-sided p = 2 / 2^8 = 1/128, greater p = 1/256
    diffs = [0.10, 0.12, 0.08, 0.15, 0.09, 0.11, 0.14, 0.07]
    assert paired_sign_flip_pvalue(diffs, alternative="greater") == pytest.approx(1.0 / 256.0)
    assert paired_sign_flip_pvalue(diffs, alternative="two-sided") == pytest.approx(2.0 / 256.0)

    ci = paired_cluster_bootstrap_ci(diffs, alpha=0.05, n_resamples=4000, seed=7)
    assert ci.ci_low > 0.0
    assert ci.ci_low <= ci.mean <= ci.ci_high


def test_holm_bonferroni_monotonicity_and_order_preservation() -> None:
    raw = [0.04, 0.01, 0.20]
    # Sorted: 0.01 (*3 = 0.03), 0.04 (*2 = 0.08), 0.20 (*1 = 0.20)
    adj = holm_bonferroni(raw)
    assert adj == pytest.approx([0.08, 0.03, 0.20])

    # Step-down max enforcement: 0.02 (*2 = 0.04), 0.03 (*1 = 0.03 -> clamped up to 0.04)
    assert holm_bonferroni([0.03, 0.02]) == pytest.approx([0.04, 0.04])


def test_sharpening_vs_expansion_diagnostic() -> None:
    # SFT solves 4 problems with low rate (3/32 each); RL sharpens 3 of them (28/32) but loses 4th.
    sft = [(32, 3), (32, 3), (32, 3), (32, 3)]
    rl = [(32, 28), (32, 28), (32, 28), (32, 0)]
    diag = diagnose_sharpening_vs_expansion(sft, rl, k=32)
    assert diag.rl_pass_at_1 > diag.sft_pass_at_1
    assert diag.rl_pass_at_k < diag.sft_pass_at_k
    assert diag.narrowing_delta < 0.0
    assert diag.sft_only_solved == 1
    assert diag.rl_only_solved == 0
    assert dataset_pass_at_k(rl, [1, 32])[32] == pytest.approx(0.75)


def test_mcq_k16_binomial_chance_filter_blocks_pass4_random_guesses() -> None:
    # 4-option MCQ with n=4, c>=1 admits 1 - (3/4)^4 = 68.359375% of pure random guesses.
    p_pass4_guess = mcq_binomial_chance_pvalue(n=4, c=1, num_options=4)
    assert p_pass4_guess == pytest.approx(1.0 - 0.75**4)
    assert p_pass4_guess > 0.68

    # At n=16, alpha=0.10, minimum pass count strictly rejecting p0=0.25 is c=7.
    assert mcq_min_passes_above_chance(n=16, num_options=4, alpha=0.10) == 7
    assert mcq_binomial_chance_pvalue(16, 6, num_options=4) > 0.10
    assert mcq_binomial_chance_pvalue(16, 7, num_options=4) < 0.10


def test_single_vs_multilabel_order_drift_invariance() -> None:
    # 50% of failing items co-occur across C1 and C4 (arXiv:2611.13140 regime)
    axes = ["C1", "C2", "C3", "C4", "C5", "C6"]
    items = [["C1", "C4"]] * 50 + [["C3"]] * 30 + [["C5"]] * 20
    single_drift, multi_drift = single_vs_multilabel_order_drift_pp(items, axes)
    assert single_drift == pytest.approx(50.0)
    assert multi_drift == 0.0


def test_total_variation_distance_bounds_and_identity() -> None:
    p = {"physics": 400, "math": 350, "chem_bio": 250}
    q_same = {"physics": 40, "math": 35, "chem_bio": 25}
    q_shifted = {"physics": 43, "math": 34, "chem_bio": 23}
    assert total_variation_distance(p, q_same) == pytest.approx(0.0)
    # |0.43-0.40| + |0.34-0.35| + |0.23-0.25| = 0.06 -> TV = 0.03 < 0.043 gate
    assert total_variation_distance(p, q_shifted) == pytest.approx(0.03)
    assert total_variation_distance({"a": 10}, {"b": 10}) == pytest.approx(1.0)

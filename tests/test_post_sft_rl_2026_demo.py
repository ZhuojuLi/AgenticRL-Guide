"""Unit tests for the pure-Python Post-SFT RL toy simulation (`lab/toy_simulations/`)."""

from __future__ import annotations

import math

import pytest

from lab.toy_simulations.post_sft_rl_2026_demo import (
    DISCLAIMER,
    additive_rubric_score,
    format_report,
    gated_prorubric_score,
    gdpo_normalize_then_sum,
    grpo_sum_then_normalize,
    run_effort_cascade_demo,
    run_gdpo_demo,
    run_kl_and_low_rank_demo,
    run_rubric_hacking_demo,
)


def test_gdpo_prevents_high_variance_reward_from_drowning_binary_correctness() -> None:
    """GDPO restores balanced correctness correlation and pairwise ranking over naive GRPO."""
    res = run_gdpo_demo(num_groups=300, group_size=8, noisy_std=12.0, seed=2026)

    assert res.grpo.corr_correct < 0.15
    assert res.grpo.corr_noisy > 0.88
    assert res.grpo.correct_beats_wrong_rate < 0.58

    assert res.gdpo.corr_correct > 0.58
    assert res.gdpo.corr_noisy > 0.58
    assert abs(res.gdpo.corr_correct - res.gdpo.corr_noisy) < 0.08
    assert res.gdpo.correct_beats_wrong_rate > 0.88
    assert res.gdpo.mean_correct_minus_wrong_adv > 1.15


def test_gdpo_handles_zero_variance_dimension_and_validates_shapes() -> None:
    """Zero-variance reward dimensions must contribute 0.0 without NaN or division errors."""
    vecs = [(1.0, 5.0), (0.0, 5.0), (1.0, 5.0), (0.0, 5.0)]
    adv_grpo = grpo_sum_then_normalize(vecs, (1.0, 1.0))
    adv_gdpo = gdpo_normalize_then_sum(vecs, (1.0, 1.0))

    assert all(math.isfinite(a) for a in adv_grpo)
    assert all(math.isfinite(a) for a in adv_gdpo)
    assert adv_gdpo[0] > 0.0 and adv_gdpo[1] < 0.0
    assert math.isclose(adv_gdpo[0], -adv_gdpo[1], abs_tol=1e-6)

    with pytest.raises(ValueError):
        gdpo_normalize_then_sum([(1.0, 2.0)], (1.0,))
    with pytest.raises(ValueError):
        grpo_sum_then_normalize([(1.0, 2.0)], (1.0,))


def test_effort_cascade_dominates_fixed_high_on_accuracy_and_token_cost() -> None:
    """Verified low->med->high cascade achieves higher accuracy at <40% of fixed_high tokens."""
    res = run_effort_cascade_demo(num_problems=1000, seed=2026)
    by_name = {p.policy: p for p in res.policies}

    low = by_name["fixed_low"]
    high = by_name["fixed_high"]
    casc = by_name["cascade_low_med_high"]

    assert casc.accuracy > high.accuracy > low.accuracy
    assert casc.mean_tokens < 0.45 * high.mean_tokens
    assert casc.tokens_per_solved < 0.45 * high.tokens_per_solved
    assert res.token_savings_vs_fixed_high > 0.55
    assert res.easy_cost_ratio_high_over_cascade > 8.0
    assert 0.0 < casc.escalate_to_high_rate < casc.escalate_to_med_rate < 1.0


def test_gated_prorubric_blocks_additive_fluff_hacking_and_rewards_conciseness() -> None:
    """Additive rubric lets wrong fluff hackers beat concise correct answers; ProRubric+FORK blocks."""
    concise_add = additive_rubric_score(1.0, [0.72] * 6)
    hacker_add = additive_rubric_score(0.0, [0.97] * 6)
    assert hacker_add > concise_add

    concise_gate = gated_prorubric_score(1.0, [0.72] * 6, bloat_ratio=0.08)
    bloated_gate = gated_prorubric_score(1.0, [0.88] * 6, bloat_ratio=0.78)
    hacker_gate = gated_prorubric_score(0.0, [0.97] * 6, bloat_ratio=0.85)
    assert hacker_gate == 0.0
    assert concise_gate > bloated_gate > hacker_gate

    res = run_rubric_hacking_demo(num_groups=400, seed=2026)
    assert res.additive.hacker_beats_concise_rate > 0.85
    assert res.additive.mean_hacker_adv > 0.50
    assert res.additive.mean_selected_bloat > 0.70

    assert res.gated_prorubric.hacker_beats_concise_rate == 0.0
    assert res.gated_prorubric.hacker_top1_rate == 0.0
    assert res.gated_prorubric.mean_hacker_adv < -0.70
    assert res.gated_prorubric.concise_top1_rate > 0.85
    assert res.gated_prorubric.mean_selected_bloat < 0.25


def test_reverse_kl_opd_is_mode_seeking_while_forward_kl_sft_dumps_mass_in_valley() -> None:
    """Forward-KL covers both modes via the invalid valley; Reverse-KL locks onto one valid mode."""
    res = run_kl_and_low_rank_demo()
    fwd = res.forward_kl_sft
    rev = res.reverse_kl_opd

    assert fwd.sigma > 2.5
    assert fwd.valley_hallucination_mass > 0.20
    assert fwd.forward_kl < rev.forward_kl

    assert abs(rev.mu + 3.0) < 0.25
    assert rev.sigma < 1.0
    assert rev.valid_mode_mass > 0.95
    assert rev.valley_hallucination_mass < 0.01
    assert rev.reverse_kl < fwd.reverse_kl


def test_fixed_beta_tradeoff_and_low_rank_subspace_zero_general_forgetting() -> None:
    """Fixed beta trades reward vs forgetting; low-rank task subspace keeps general KL zero."""
    res = run_kl_and_low_rank_demo()
    by_regime = {r.regime: r for r in res.beta_regimes}

    low_b = by_regime["Fixed beta=0.08 (full-rank)"]
    mid_b = by_regime["Fixed beta=0.35 (full-rank)"]
    high_b = by_regime["Fixed beta=2.50 (full-rank)"]
    low_rank = by_regime["Low-Rank + beta=0.35 (anchored)"]

    assert low_b.target_expected_reward > mid_b.target_expected_reward > high_b.target_expected_reward
    assert low_b.total_kl_to_ref > mid_b.total_kl_to_ref > high_b.total_kl_to_ref
    assert low_b.general_cond_kl > mid_b.general_cond_kl > high_b.general_cond_kl > 0.0
    assert low_b.alt_mode_retention < mid_b.alt_mode_retention

    assert math.isclose(low_rank.target_expected_reward, mid_b.target_expected_reward, abs_tol=1e-12)
    assert math.isclose(low_rank.general_cond_kl, 0.0, abs_tol=1e-12)
    assert low_rank.total_kl_to_ref < mid_b.total_kl_to_ref


def test_cli_demo_is_deterministic_and_contains_all_four_sections() -> None:
    """Repeated CLI formatting with seed=2026 must be byte-for-byte identical and complete."""
    out1 = format_report(seed=2026)
    out2 = format_report(seed=2026)
    assert out1 == out2
    assert DISCLAIMER in out1
    for marker in (
        "[1] Multi-Reward",
        "[2] Thinking Effort",
        "[3] Rubric Reward",
        "[4A] Forward-KL",
        "[4B] Fixed-beta",
    ):
        assert marker in out1


def test_empty_inputs_and_gated_rubric_boundary_clamping() -> None:
    """Empty groups and boundary rubric scores degrade cleanly without errors or negative rewards."""
    assert grpo_sum_then_normalize([], (1.0,)) == []
    assert gdpo_normalize_then_sum([], (1.0,)) == []
    assert grpo_sum_then_normalize([(1.0, 2.0), (1.0, 2.0)], (1.0, 1.0)) == [0.0, 0.0]
    assert gdpo_normalize_then_sum([(1.0, 2.0), (1.0, 2.0)], (1.0, 1.0)) == [0.0, 0.0]

    assert gated_prorubric_score(0.49, [1.0, 1.0], bloat_ratio=0.0, gate_threshold=0.5) == 0.0
    assert gated_prorubric_score(0.50, [0.2, 0.2], bloat_ratio=1.0, precision_lambda=0.5) == 0.0
    assert math.isclose(
        gated_prorubric_score(1.0, [0.8, 0.6], bloat_ratio=0.2, precision_lambda=0.5),
        0.6,
        abs_tol=1e-12,
    )

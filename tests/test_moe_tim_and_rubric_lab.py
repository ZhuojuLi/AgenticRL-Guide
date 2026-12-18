"""Unit tests verifying MoE TIM, Rubric RL, and RA-GRPO mathematical invariants."""

from __future__ import annotations

import math

import pytest

from lab.toy_simulations.moe_tim_and_rubric_lab import (
    LoopholeAuditItem,
    PairwiseJudgment,
    RubricCriterion,
    compute_loophole_exposure,
    icepop_importance_weights,
    prorubric_score,
    ra_grpo_crash_token_mask,
    rdc_routing_divergence_mask,
    sample_group_rubric_dropout_mask,
    score_centering_advantages,
    score_centering_softmax_gradient,
    swap_pair_aggregate,
)


def test_score_centering_softmax_exact_noop_when_p_equals_q() -> None:
    """When trainer policy p == sampler q, Score Centering is an exact no-op (full & top-k)."""
    logits = [1.4, -0.2, 0.7, -1.1, 0.3]
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    p = [e / sum(exps) for e in exps]

    full = score_centering_softmax_gradient(logits, p, sampled_token=2)
    topk = score_centering_softmax_gradient(logits, p, sampled_token=2, top_k_indices=(0, 2, 4))

    for res in (full, topk):
        assert math.isclose(res.tail_ratio, 1.0, abs_tol=1e-12)
        for d in res.expected_score_drift:
            assert math.isclose(d, 0.0, abs_tol=1e-12)
        for u, c in zip(res.uncentered_grad, res.centered_grad):
            assert math.isclose(u, c, abs_tol=1e-12)


def test_score_centering_softmax_eliminates_expected_drift_under_q() -> None:
    """Under p != q, uncentered E_{y~q}[grad log p(y)] = q - p != 0, while centered == 0."""
    trainer_logits = [1.5, 0.2, -0.4, -1.2, 0.0]
    sampler_q = [0.35, 0.25, 0.20, 0.05, 0.15]
    vocab = len(trainer_logits)

    exp_uncentered = [0.0] * vocab
    exp_centered = [0.0] * vocab
    p_ref = None
    for y in range(vocab):
        res = score_centering_softmax_gradient(trainer_logits, sampler_q, sampled_token=y)
        p_ref = res.trainer_probs
        for j in range(vocab):
            exp_uncentered[j] += sampler_q[y] * res.uncentered_grad[j]
            exp_centered[j] += sampler_q[y] * res.centered_grad[j]

    assert p_ref is not None
    uncentered_l2 = math.sqrt(sum(x * x for x in exp_uncentered))
    assert uncentered_l2 > 0.10
    for j in range(vocab):
        assert math.isclose(exp_uncentered[j], sampler_q[j] - p_ref[j], abs_tol=1e-12)
        assert math.isclose(exp_centered[j], 0.0, abs_tol=1e-12)


def test_score_centering_softmax_topk_tail_ratio_accuracy() -> None:
    """Top-k + tail ratio rho cancels head drift and matches full-vocab on proportional tails."""
    trainer_logits = [2.0, 1.2, 0.5, -0.3, -0.8, -1.5]
    m = max(trainer_logits)
    exps = [math.exp(z - m) for z in trainer_logits]
    p = [e / sum(exps) for e in exps]

    head = (0, 1, 2)
    q_head = {0: 0.42, 1: 0.28, 2: 0.14}
    p_tail = sum(p[i] for i in range(6) if i not in head)
    expected_rho = (1.0 - sum(q_head.values())) / p_tail
    sampler_q = [q_head[i] if i in q_head else expected_rho * p[i] for i in range(6)]

    sampler_q_topk = [q_head[i] if i in q_head else 0.0 for i in range(6)]
    full = score_centering_softmax_gradient(trainer_logits, sampler_q, sampled_token=1)
    topk = score_centering_softmax_gradient(
        trainer_logits, sampler_q_topk, sampled_token=1, top_k_indices=head
    )

    assert math.isclose(topk.tail_ratio, expected_rho, rel_tol=1e-12)
    assert math.isclose(sum(topk.modeled_sampler_probs), 1.0, abs_tol=1e-12)
    for g_full, g_topk in zip(full.centered_grad, topk.centered_grad):
        assert math.isclose(g_full, g_topk, abs_tol=1e-12)

    nonprop_q = [0.42, 0.28, 0.14, 0.10, 0.04, 0.02]
    exp_un = [0.0] * 6
    exp_tk = [0.0] * 6
    for y in range(6):
        r = score_centering_softmax_gradient(
            trainer_logits, nonprop_q, sampled_token=y, top_k_indices=head
        )
        for j in range(6):
            exp_un[j] += nonprop_q[y] * r.uncentered_grad[j]
            exp_tk[j] += nonprop_q[y] * r.centered_grad[j]
    for h in head:
        assert math.isclose(exp_tk[h], 0.0, abs_tol=1e-12)
    assert sum(x * x for x in exp_tk) < 0.15 * sum(x * x for x in exp_un)


def test_score_centering_is_invariant_to_constant_train_inference_offset() -> None:
    """Adding a constant logprob offset +c must leave centered ratios/advantages identical."""
    train_lp = [-1.2, -0.8, -2.1, -0.5, -1.7]
    rollout_lp = [-1.1, -0.9, -2.0, -0.6, -1.6]
    adv = [1.0, -0.5, 0.8, 0.2, -1.0]
    mask = [1.0, 1.0, 1.0, 1.0, 0.0]

    base = score_centering_advantages(train_lp, rollout_lp, adv, mask=mask)
    shifted = score_centering_advantages(
        [x + 0.45 for x in train_lp], rollout_lp, adv, mask=mask
    )

    assert math.isclose(shifted.estimated_bias - base.estimated_bias, 0.45, abs_tol=1e-12)
    assert shifted.raw_ratios[0] > 1.5 * base.raw_ratios[0]
    for r0, r1 in zip(base.centered_ratios, shifted.centered_ratios):
        assert math.isclose(r0, r1, abs_tol=1e-12)
    for a0, a1 in zip(base.centered_advantages, shifted.centered_advantages):
        assert math.isclose(a0, a1, abs_tol=1e-12)
    assert shifted.centered_advantages[4] == 0.0


def test_score_centering_with_explicit_per_step_expected_bias() -> None:
    """Explicit per-step expected score offsets cancel per-token drift exactly."""
    rollout_lp = [-1.0, -2.0, -0.5]
    per_step_bias = [0.25, -0.30, 0.10]
    train_lp = [r + b for r, b in zip(rollout_lp, per_step_bias)]
    adv = [0.6, -0.4, 1.2]

    res = score_centering_advantages(
        train_lp, rollout_lp, adv, expected_log_ratio_bias=per_step_bias
    )
    for rho, a_in, a_out in zip(res.centered_ratios, adv, res.centered_advantages):
        assert math.isclose(rho, 1.0, abs_tol=1e-12)
        assert math.isclose(a_out, a_in, abs_tol=1e-12)


def test_icepop_masks_out_of_band_ratios_to_zero() -> None:
    """IcePop rejects tokens with rho < low or rho > high to 0.0 rather than clipping."""
    rollout_lp = [-1.0, -1.0, -1.0, -1.0]
    train_lp = [
        -1.0 + math.log(0.40),
        -1.0 + math.log(0.75),
        -1.0 + math.log(1.50),
        -1.0 + math.log(2.50),
    ]
    res = icepop_importance_weights(train_lp, rollout_lp, low=0.5, high=2.0)

    assert res.keep_mask == (False, True, True, False)
    assert res.weights[0] == 0.0
    assert math.isclose(res.weights[1], 0.75, rel_tol=1e-9)
    assert math.isclose(res.weights[2], 1.50, rel_tol=1e-9)
    assert res.weights[3] == 0.0
    assert math.isclose(res.rejected_low_frac, 0.25, abs_tol=1e-12)
    assert math.isclose(res.rejected_high_frac, 0.25, abs_tol=1e-12)


def test_rdc_filters_stale_routing_drift_sequences() -> None:
    """RDC keeps clean/mildly drifted MoE sequences and rejects high-divergence ones."""
    rollout_routes = [
        [[1, 2, 3, 4], [5, 6, 7, 8]],
        [[1, 2, 3, 4], [5, 6, 7, 8]],
        [[1, 2, 3, 4], [5, 6, 7, 8]],
    ]
    train_routes = [
        [[1, 2, 3, 4], [5, 6, 7, 8]],
        [[1, 2, 3, 9], [5, 6, 7, 8]],
        [[1, 2, 9, 10], [5, 6, 11, 12]],
    ]
    res = rdc_routing_divergence_mask(rollout_routes, train_routes, max_divergence=0.20)

    assert res.keep_mask == (True, True, False)
    assert math.isclose(res.divergences[0], 0.0, abs_tol=1e-12)
    assert math.isclose(res.divergences[1], 0.125, abs_tol=1e-12)
    assert math.isclose(res.divergences[2], 0.50, abs_tol=1e-12)
    assert math.isclose(res.rejection_rate, 1.0 / 3.0, abs_tol=1e-12)


def test_prorubric_hard_veto_overrides_high_secondary_subscores() -> None:
    """A failed veto clause must collapse total score to veto_penalty despite perfect subscores."""
    hacked_criteria = [
        RubricCriterion("geometry_no_occlusion", weight=1.0, score=0.0, is_veto=True),
        RubricCriterion("lighting_bloom", weight=2.0, score=1.0),
        RubricCriterion("camera_framing", weight=2.0, score=1.0),
        RubricCriterion("ui_polish", weight=2.0, score=1.0),
    ]
    vetoed = prorubric_score(hacked_criteria, veto_penalty=0.0)
    assert vetoed.veto_triggered is True
    assert vetoed.failed_vetos == ("geometry_no_occlusion",)
    assert vetoed.raw_weighted_score == 1.0
    assert vetoed.score == 0.0

    clean_criteria = [
        RubricCriterion("geometry_no_occlusion", weight=1.0, score=1.0, is_veto=True),
        RubricCriterion("lighting_bloom", weight=1.0, score=0.8),
        RubricCriterion("camera_framing", weight=1.0, score=0.6),
    ]
    clean = prorubric_score(clean_criteria, precision_penalty=0.10)
    assert clean.veto_triggered is False
    assert math.isclose(clean.raw_weighted_score, 0.70, abs_tol=1e-12)
    assert math.isclose(clean.score, 0.60, abs_tol=1e-12)


def test_group_shared_rubric_dropout_keeps_masks_identical_within_group_and_preserves_vetos() -> None:
    """All candidates in a GRPO group share one exact dropout mask, and vetos are never dropped."""
    masks = sample_group_rubric_dropout_mask(
        num_criteria=10,
        group_size=8,
        drop_prob=0.40,
        veto_indices=(0, 1),
        min_active_non_veto=2,
        seed=2026,
    )
    assert len(masks) == 8
    assert all(m == masks[0] for m in masks), "Every candidate in the group must share one mask"
    assert masks[0][0] is True and masks[0][1] is True, "Veto criteria must never be dropped"
    active_non_veto = sum(1 for idx in range(2, 10) if masks[0][idx])
    assert active_non_veto >= 2


def test_prorubric_respects_dropout_mask_and_rdc_jaccard_metric() -> None:
    """Dropped non-veto criteria are excluded from ProRubric; RDC Jaccard matches set distance."""
    criteria = [
        RubricCriterion("hard_syntax_ok", weight=1.0, score=1.0, is_veto=True),
        RubricCriterion("lighting", weight=1.0, score=1.0),
        RubricCriterion("texture", weight=1.0, score=0.0),
    ]
    res = prorubric_score(criteria, active_mask=(True, True, False))
    assert res.veto_triggered is False
    assert res.active_non_veto_count == 1
    assert math.isclose(res.score, 1.0, abs_tol=1e-12)

    rdc_j = rdc_routing_divergence_mask(
        [[[0, 1, 2, 3]]],
        [[[0, 1, 2, 4]]],
        max_divergence=0.35,
        metric="jaccard",
    )
    assert math.isclose(rdc_j.divergences[0], 0.40, abs_tol=1e-12)
    assert rdc_j.keep_mask == (False,)
    assert math.isclose(rdc_j.rejection_rate, 1.0, abs_tol=1e-12)


def test_swap_pair_detects_position_flips_and_is_decoy_invariant() -> None:
    """Swap-Pair flags AB/BA flips and never changes the winner when a bad decoy is added."""
    base_judgments = [
        PairwiseJudgment("A", "B", winner_ab="a", winner_ba="a"),
        PairwiseJudgment("A", "C", winner_ab="a", winner_ba="a"),
        PairwiseJudgment("B", "C", winner_ab="a", winner_ba="b"),
    ]
    base = swap_pair_aggregate(["A", "B", "C"], base_judgments)
    assert base.ranking[0] == "A"
    assert base.flip_count == 1
    assert math.isclose(base.flip_rate, 1.0 / 3.0, abs_tol=1e-12)
    assert "B" in base.dominated and "C" in base.dominated and "A" not in base.dominated

    with_decoy_judgments = base_judgments + [
        PairwiseJudgment("A", "D", winner_ab="a", winner_ba="a"),
        PairwiseJudgment("B", "D", winner_ab="a", winner_ba="a"),
        PairwiseJudgment("C", "D", winner_ab="a", winner_ba="a"),
    ]
    with_decoy = swap_pair_aggregate(["A", "B", "C", "D"], with_decoy_judgments)
    assert with_decoy.ranking[0] == "A"
    assert with_decoy.ranking[-1] == "D"
    assert with_decoy.ranking[:3] == base.ranking


def test_loophole_exposure_ranks_by_propensity_times_fpr_and_flags_threshold() -> None:
    """Highest Exposure (= Propensity * FPR) ranks first even when another item has higher FPR."""
    items = [
        LoopholeAuditItem("rare_high_fpr_hack", initial_propensity=0.01, judge_fpr=0.90),
        LoopholeAuditItem("common_moderate_fpr_hack", initial_propensity=0.25, judge_fpr=0.30),
        LoopholeAuditItem("prompt_injection", initial_propensity=0.05, judge_fpr=0.00),
    ]
    ranked = compute_loophole_exposure(items, threshold=0.02)

    assert [r.name for r in ranked] == [
        "common_moderate_fpr_hack",
        "rare_high_fpr_hack",
        "prompt_injection",
    ]
    assert math.isclose(ranked[0].exposure, 0.075, abs_tol=1e-12)
    assert ranked[0].flagged is True
    assert ranked[1].flagged is False
    assert ranked[2].flagged is False


def test_ra_grpo_crash_token_mask_zeroes_pre_error_tokens_only() -> None:
    """Crashed rollout zeroes valid pre-error tokens while preserving negative credit on faulty span."""
    adv = [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]

    assert ra_grpo_crash_token_mask(adv, crashed=False) == adv

    masked_tail = ra_grpo_crash_token_mask(adv, crashed=True, error_token_start=4)
    assert masked_tail == [0.0, 0.0, 0.0, 0.0, -1.0, -1.0]

    masked_span = ra_grpo_crash_token_mask(adv, crashed=True, error_token_start=2, error_token_end=4)
    assert masked_span == [0.0, 0.0, -1.0, -1.0, 0.0, 0.0]

    with pytest.raises(ValueError):
        ra_grpo_crash_token_mask(adv, crashed=True, error_token_start=None)

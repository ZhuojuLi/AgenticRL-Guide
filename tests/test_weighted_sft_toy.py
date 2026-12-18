"""Unit tests for the 6-arm CPU causal-Transformer Correctness-Gated NLL Weighting ablation."""

from __future__ import annotations

import math

import pytest
import torch

from lab.sft.weighted_sft_toy import (
    DEFAULT_MODES,
    EXPECTED_PARAM_COUNT,
    ArmMetrics,
    TinyCausalTransformer,
    _parse_seeds_arg,
    build_synthetic_splits,
    compute_turn_token_weights,
    count_parameters,
    format_metrics_table,
    format_multi_seed_table,
    run_comparison,
    summarize_multi_seed,
    weighted_token_ce_loss,
)


def test_tiny_causal_transformer_exact_param_count_and_strict_causality() -> None:
    """Model must have exact 623,232 (0.62M) params and never leak future tokens backward."""
    torch.manual_seed(0)
    model = TinyCausalTransformer()
    model.eval()
    n_params = count_parameters(model)
    assert n_params == EXPECTED_PARAM_COUNT == 623_232

    x1 = torch.randint(0, 60, (2, 16))
    x2 = x1.clone()
    x2[:, 10:] = (x2[:, 10:] + 7) % 60  # mutate suffix t >= 10
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
    assert torch.allclose(y1[:, :10, :], y2[:, :10, :], atol=1e-5)


def test_all_six_arms_error_gate_zero_lock_and_token_mass_conservation() -> None:
    """All 3 gated arms must lock error turns strictly to 0.0 and conserve clean token mass."""
    assert DEFAULT_MODES == (
        "uniform_ce",
        "naive_mild_nll",
        "naive_high_nll",
        "error_mask_only",
        "gated_mild_nll",
        "gated_aggressive_nll",
    )

    nll = torch.tensor(
        [
            [0.0, 0.2, 0.2, 0.2, 0.0, 1.8, 1.8, 1.8],  # row 0: clean low-NLL t1 + high-NLL t2
            [0.0, 4.5, 4.5, 4.5, 0.0, 0.9, 0.9, 0.9],  # row 1: ERROR high-NLL t1 + clean t2
        ],
        dtype=torch.float32,
    )
    t1_mask = torch.tensor(
        [[0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    )
    t2_mask = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]
    )
    payload_mask = t1_mask + t2_mask
    t1_is_err = torch.tensor([False, True])

    # All gated modes (including backwards-compatible aliases) lock error turns to 0.0
    # and conserve exact clean-token mass (3 + 3 + 3 = 9.0).
    gated_modes = (
        "error_mask_only",
        "gated_mild_nll",
        "gated_aggressive_nll",
        "gated_mild",
        "correctness_gated_nll",
    )
    for g_mode in gated_modes:
        w = compute_turn_token_weights(
            nll, t1_mask, t2_mask, payload_mask, t1_is_err, mode=g_mode
        )
        assert torch.all(w[1, 1:4] == 0.0), f"{g_mode} failed to lock error turn to 0.0"
        assert torch.all(w[:, [0, 4]] == 0.0)
        assert math.isclose(float(w.sum()), 9.0, rel_tol=1e-5, abs_tol=1e-5)

    w_mask = compute_turn_token_weights(
        nll, t1_mask, t2_mask, payload_mask, t1_is_err, mode="error_mask_only"
    )
    assert torch.allclose(w_mask[0, 1:4], torch.ones(3))
    assert torch.allclose(w_mask[0, 5:8], torch.ones(3))

    w_mild = compute_turn_token_weights(
        nll, t1_mask, t2_mask, payload_mask, t1_is_err, mode="gated_mild_nll"
    )
    w_agg = compute_turn_token_weights(
        nll, t1_mask, t2_mask, payload_mask, t1_is_err, mode="gated_aggressive_nll"
    )
    # High-NLL clean turn (NLL=1.8) gets higher weight than low-NLL clean turn (NLL=0.2);
    # aggressive mode produces a steeper high/low spread than mild mode.
    assert float(w_mild[0, 5]) > float(w_mild[0, 1])
    assert float(w_agg[0, 5]) > float(w_agg[0, 1])
    assert (float(w_agg[0, 5]) / float(w_agg[0, 1])) > (float(w_mild[0, 5]) / float(w_mild[0, 1]))

    # Ungated modes supervise all 12 assistant tokens and upweight the noisy error turn (NLL=4.5).
    for u_mode in ("uniform_ce", "naive_mild_nll", "naive_high_nll"):
        wu = compute_turn_token_weights(
            nll, t1_mask, t2_mask, payload_mask, t1_is_err, mode=u_mode
        )
        assert math.isclose(float(wu.sum()), 12.0, rel_tol=1e-5, abs_tol=1e-5)
        if u_mode != "uniform_ce":
            assert float(wu[1, 1]) > float(wu[0, 5])

    with pytest.raises(ValueError, match="Unsupported weight mode"):
        compute_turn_token_weights(
            nll,
            t1_mask,
            t2_mask,
            payload_mask,
            t1_is_err,
            mode="invalid_mode",  # type: ignore[arg-type]
        )


def test_weighted_token_ce_loss_zero_mask_extreme_logits_and_scale_invariance() -> None:
    """Loss must stay finite with zero-NaN grads on all-zero masks and [-1e4, +1e4] logits."""
    logits_zero = torch.randn(2, 6, 16, requires_grad=True)
    targets = torch.randint(0, 16, (2, 6))
    zero_w = torch.zeros(2, 6)
    loss0 = weighted_token_ce_loss(logits_zero, targets, zero_w)
    loss0.backward()
    assert math.isfinite(float(loss0)) and float(loss0) == 0.0
    assert logits_zero.grad is not None
    assert not torch.isnan(logits_zero.grad).any()
    assert torch.all(logits_zero.grad == 0.0)

    extreme = torch.linspace(-1e4, 1e4, steps=2 * 6 * 16).reshape(2, 6, 16).requires_grad_(True)
    active_w = torch.ones(2, 6)
    loss_ext = weighted_token_ce_loss(extreme, targets, active_w)
    loss_ext.backward()
    assert math.isfinite(float(loss_ext))
    assert extreme.grad is not None
    assert torch.isfinite(extreme.grad).all()

    g1_in = torch.randn(2, 6, 16, requires_grad=True)
    g2_in = g1_in.detach().clone().requires_grad_(True)
    w_base = torch.tensor([[0.0, 0.5, 1.5, 2.0, 0.0, 1.0], [1.0, 0.0, 2.5, 0.5, 1.0, 0.0]])
    l1 = weighted_token_ce_loss(g1_in, targets, w_base)
    l2 = weighted_token_ce_loss(g2_in, targets, w_base * 3.25)
    l1.backward()
    l2.backward()
    assert math.isclose(float(l1), float(l2), rel_tol=1e-6)
    assert g1_in.grad is not None and g2_in.grad is not None
    assert torch.allclose(g1_in.grad, g2_in.grad, atol=1e-6)


def test_disjoint_train_test_splits_have_zero_prompt_overlap() -> None:
    """Held-out evaluation prompts must have 0% key tuple overlap with training prompts."""
    train_ds, test_ds = build_synthetic_splits(n_train=256, n_test_per_type=64, seed=0)
    train_tuples = {tuple(row.tolist()) for row in train_ds.tokens[:, 2:7]}
    test_tuples = {tuple(row.tolist()) for row in test_ds.tokens[:, 2:7]}
    assert len(train_tuples & test_tuples) == 0


def test_multi_seed_summary_and_markdown_table_formatting() -> None:
    """Multi-seed aggregation and Markdown formatters must report mean +- std across all 6 arms."""
    assert _parse_seeds_arg("0, 1, 2, 3, 4") == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        _parse_seeds_arg(" , ")

    seed0 = [
        ArmMetrics(mode, EXPECTED_PARAM_COUNT, 0.90, 0.40 + 0.05 * i, 0.80, 0.10, 1.2)
        for i, mode in enumerate(DEFAULT_MODES)
    ]
    seed1 = [
        ArmMetrics(mode, EXPECTED_PARAM_COUNT, 0.94, 0.50 + 0.05 * i, 0.86, 0.06, 1.4)
        for i, mode in enumerate(DEFAULT_MODES)
    ]

    summaries = summarize_multi_seed([seed0, seed1])
    assert len(summaries) == 6
    assert summaries[0].n_seeds == 2
    assert summaries[0].param_count == 623_232
    assert math.isclose(summaries[0].routine_acc_mean, 0.92, rel_tol=1e-6)
    assert summaries[0].rare_complex_acc_std > 0.0

    single_summary = summarize_multi_seed([seed0])
    assert single_summary[0].routine_acc_std == 0.0

    tbl_single = format_metrics_table(seed0)
    tbl_multi = format_multi_seed_table(summaries)
    for mode in DEFAULT_MODES:
        assert f"`{mode}`" in tbl_single
        assert f"`{mode}`" in tbl_multi
    assert "±" in tbl_multi


def test_end_to_end_six_arm_cpu_training_invariants() -> None:
    """All 6 arms must train on CPU and confirm error-turn gating is the primary accuracy driver."""
    results = run_comparison(seed=0, epochs=10, n_train=640, n_test_per_type=80)
    assert len(results) == 6
    by_mode = {r.mode: r for r in results}

    for r in results:
        assert r.param_count == 623_232

    uniform = by_mode["uniform_ce"]
    naive_mild = by_mode["naive_mild_nll"]
    naive_high = by_mode["naive_high_nll"]
    mask_only = by_mode["error_mask_only"]
    gated_mild = by_mode["gated_mild_nll"]
    gated_agg = by_mode["gated_aggressive_nll"]

    # All 3 error-gated arms eliminate error-tool emission on Turn 1.
    assert mask_only.error_emission_rate == 0.0
    assert gated_mild.error_emission_rate == 0.0
    assert gated_agg.error_emission_rate == 0.0

    # Ungated NLL upweighting amplifies error emission monotonically with w_max.
    assert naive_high.error_emission_rate > 0.40
    assert naive_mild.error_emission_rate > uniform.error_emission_rate

    # Error-gated arms outperform ungated arms across routine and rare-complex execution.
    for gated_arm in (mask_only, gated_mild):
        assert gated_arm.routine_acc >= 0.90
        assert gated_arm.routine_acc > naive_high.routine_acc
        assert gated_arm.rare_complex_acc > uniform.rare_complex_acc
        assert gated_arm.rare_complex_acc > naive_mild.rare_complex_acc
        assert gated_arm.rare_complex_acc > naive_high.rare_complex_acc

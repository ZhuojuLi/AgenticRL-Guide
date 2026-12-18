"""Unit tests for atomic transaction windowing and prefix loss_mask=0 conservation."""

from __future__ import annotations

import pytest

from lab.sft.windowing_toy import (
    TurnMessage,
    audit_trajectory_windows,
    generate_synthetic_long_trajectories,
    group_atomic_transactions,
    run_demo,
    window_trajectory_atomic,
)


def test_atomic_windowing_achieves_100_percent_conservation_and_zero_broken_pairs() -> None:
    """Every supervisable token must be supervised 1x with 0 broken call<->receipt pairs."""
    reports = run_demo(num_trajectories=40, window_budget=2048, overlap_tokens=512, seed=0)
    by_name = {r.strategy: r for r in reports}

    naive = by_name["naive_token_chunking"]
    unmasked = by_name["unmasked_msg_overlap"]
    atomic = by_name["atomic_overlap_mask0"]

    assert naive.broken_tool_pairs > 0
    assert naive.duplicated_tokens > 0
    assert unmasked.broken_tool_pairs > 0
    assert unmasked.duplicated_tokens > 0

    assert atomic.total_supervisable_tokens > 0
    assert atomic.supervised_once_tokens == atomic.total_supervisable_tokens
    assert atomic.dropped_tokens == 0
    assert atomic.duplicated_tokens == 0
    assert atomic.exact_once_rate == 1.0
    assert atomic.supervision_mass_ratio == 1.0
    assert atomic.broken_tool_pairs == 0
    assert atomic.native_mask_violations == 0


def test_parallel_tool_calls_and_oversized_tool_outputs_stay_atomic() -> None:
    """Parallel 3-way tool call with a huge receipt folds only tool body and never breaks pairs."""
    msgs = [
        TurnMessage(0, "system", tuple(range(0, 40)), supervisable=False),
        TurnMessage(1, "user", tuple(range(40, 100)), supervisable=False),
        TurnMessage(
            2,
            "assistant",
            tuple(range(100, 180)),
            supervisable=True,
            tool_call_ids=("c1", "c2", "c3"),
        ),
        TurnMessage(3, "tool", tuple(range(180, 1400)), supervisable=False, receipt_for_call_id="c1"),
        TurnMessage(4, "tool", tuple(range(1400, 1500)), supervisable=False, receipt_for_call_id="c2"),
        TurnMessage(5, "tool", tuple(range(1500, 1600)), supervisable=False, receipt_for_call_id="c3"),
        TurnMessage(6, "assistant", tuple(range(1600, 1720)), supervisable=True),
    ]
    windows = window_trajectory_atomic(msgs, window_budget=600, overlap_tokens=150)
    assert len(windows) >= 2
    for w in windows:
        assert len(w.token_positions) <= 600

    sup, once, dropped, dup, mass, broken, viol = audit_trajectory_windows(msgs, windows)
    assert sup == 80 + 120
    assert once == sup
    assert dropped == 0
    assert dup == 0
    assert mass == sup
    assert broken == 0
    assert viol == 0


def test_native_masked_error_turns_are_monotonically_preserved_across_all_windows() -> None:
    """Assistant error turns marked supervisable=False must remain 0 in every window."""
    corpus = generate_synthetic_long_trajectories(num_trajectories=15, seed=7)
    for msgs in corpus:
        for budget, overlap in ((1024, 256), (1536, 512), (2048, 640)):
            wins = window_trajectory_atomic(msgs, window_budget=budget, overlap_tokens=overlap)
            sup, once, dropped, dup, _mass, broken, viol = audit_trajectory_windows(msgs, wins)
            assert once == sup
            assert dropped == 0
            assert dup == 0
            assert broken == 0
            assert viol == 0


def test_unmatched_or_orphaned_tool_receipt_raises_value_error() -> None:
    """Malformed trajectories with missing or orphaned receipts must fail fast."""
    dangling = [
        TurnMessage(0, "user", (0, 1, 2), supervisable=False),
        TurnMessage(1, "assistant", (3, 4, 5), supervisable=True, tool_call_ids=("call_missing",)),
    ]
    with pytest.raises(ValueError):
        group_atomic_transactions(dangling)

    orphaned = [
        TurnMessage(0, "user", (0, 1, 2), supervisable=False),
        TurnMessage(1, "tool", (3, 4, 5), supervisable=False, receipt_for_call_id="ghost"),
    ]
    with pytest.raises(ValueError):
        group_atomic_transactions(orphaned)

"""Minimal CPU-runnable SFT toys: correctness-gated NLL weighting and atomic windowing."""

from __future__ import annotations

from .windowing_toy import (
    TrajectoryWindow,
    TransactionUnit,
    TurnMessage,
    WindowAuditReport,
    audit_corpus_windows,
    audit_trajectory_windows,
    generate_synthetic_long_trajectories,
    group_atomic_transactions,
    window_trajectory_atomic,
    window_trajectory_message_unmasked,
    window_trajectory_naive_tokens,
)

__all__ = [
    "TransactionUnit",
    "TrajectoryWindow",
    "TurnMessage",
    "WindowAuditReport",
    "audit_corpus_windows",
    "audit_trajectory_windows",
    "generate_synthetic_long_trajectories",
    "group_atomic_transactions",
    "window_trajectory_atomic",
    "window_trajectory_message_unmasked",
    "window_trajectory_naive_tokens",
]

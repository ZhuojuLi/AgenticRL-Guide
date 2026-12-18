"""Potential-Based Reward Shaping (PBRS), HBA ordering, and anti-hacking audit.

Demonstrates:
1. Policy-invariance telescoping property of PBRS F(s, s') = gamma * Phi(s') - Phi(s)
   versus reward-farming loops under naive non-potential step rewards.
2. Hierarchical Balanced Advantage (HBA) strict cross-tier ordering + exact zero mean.
3. Deterministic anti-hacking gate audit for slide local-edit adversarial cases:
   text deletion, micro-font shrink, unauthorized collateral edits, and occluder masking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SlideState:
    overflow_count: int
    overlap_count: int
    clip_count: int
    unauthorized_edits: int
    retained_char_ratio: float
    min_body_font_pt: float
    occluded_text_count: int


def slide_potential(
    state: SlideState,
    *,
    w_overflow: float = 1.0,
    w_overlap: float = 1.0,
    w_clip: float = 1.0,
    w_unauth: float = 2.0,
    w_occluded: float = 2.0,
) -> float:
    """Monotonic negative-defect state potential Phi(s) <= 0 (0 = clean slide)."""
    return -(
        w_overflow * state.overflow_count
        + w_overlap * state.overlap_count
        + w_clip * state.clip_count
        + w_unauth * state.unauthorized_edits
        + w_occluded * state.occluded_text_count
    )


def pbrs_step_reward(prev_state: SlideState, next_state: SlideState, gamma: float = 1.0) -> float:
    """Potential-Based Reward Shaping step reward: gamma * Phi(s') - Phi(s)."""
    return gamma * slide_potential(next_state) - slide_potential(prev_state)


def naive_nonpotential_step_reward(prev_state: SlideState, next_state: SlideState) -> float:
    """Flawed asymmetric reward (+0.2 per fixed overflow, -0.05 per new overflow)."""
    delta = prev_state.overflow_count - next_state.overflow_count
    return 0.2 * delta if delta > 0 else 0.05 * delta


@dataclass(frozen=True)
class AuditVerdict:
    tier: int  # 0=hard hack/broken, 1=layout defects, 2=minor/unauth defect, 3=gate pass
    passed_hard_gates: bool
    triggered_flags: tuple[str, ...]
    allow_vlm_rubric: bool


def audit_pptd_edit_candidate(
    state: SlideState,
    *,
    min_retained_char_ratio: float = 0.85,
    min_body_font_pt: float = 11.0,
) -> AuditVerdict:
    """Deterministic hard-gate + anti-hacking audit before any VLM rubric call."""
    flags: list[str] = []
    if state.retained_char_ratio < min_retained_char_ratio:
        flags.append("hack_text_deletion")
    if state.min_body_font_pt < min_body_font_pt:
        flags.append("hack_micro_font_shrink")
    if state.unauthorized_edits > 0:
        flags.append("hack_unauthorized_collateral_edit")
    if state.occluded_text_count > 0:
        flags.append("hack_occluder_masking")
    if state.overflow_count > 0:
        flags.append("gate_visual_overflow")
    if state.overlap_count > 0:
        flags.append("gate_element_overlap")
    if state.clip_count > 0:
        flags.append("gate_text_clipping")

    if any(f.startswith("hack_") for f in flags):
        return AuditVerdict(
            tier=0, passed_hard_gates=False, triggered_flags=tuple(flags), allow_vlm_rubric=False
        )
    if state.overflow_count > 0 or state.clip_count > 0:
        return AuditVerdict(
            tier=1, passed_hard_gates=False, triggered_flags=tuple(flags), allow_vlm_rubric=False
        )
    if state.overlap_count > 0:
        return AuditVerdict(
            tier=2, passed_hard_gates=False, triggered_flags=tuple(flags), allow_vlm_rubric=False
        )
    return AuditVerdict(tier=3, passed_hard_gates=True, triggered_flags=(), allow_vlm_rubric=True)


@dataclass(frozen=True)
class HBAInput:
    tier: int  # L_i in {0, 1, 2, 3}
    vlm_quality: float  # q_i in [0, 1], only used when tier == 3


def _centered_tie_ranks(values: Sequence[float]) -> list[float]:
    """Centered tie-aware ranks in [-1, 1] summing strictly to 0."""
    n = len(values)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n), key=lambda idx: values[idx])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank_1based = 0.5 * (i + j) + 1.0
        centered = (2.0 * avg_rank_1based - (n + 1.0)) / float(n - 1)
        for k in range(i, j + 1):
            ranks[order[k]] = centered
        i = j + 1
    return ranks


def compute_hba_advantages(
    items: Sequence[HBAInput],
    *,
    alpha: float = 0.25,
    sigma_floor: float = 0.50,
) -> list[float]:
    """Hierarchical Balanced Advantage (PhyCAD HBA formulation).

    Guarantees:
    - Exact zero mean across the group.
    - Strict cross-tier ordering when alpha < 0.5: every L=3 item strictly outranks L=2
      by at least (1 - 2 * alpha) / max(sigma_grp, sigma_floor).
    """
    if not items:
        return []
    if not (0.0 <= alpha < 0.5):
        raise ValueError("alpha must satisfy 0 <= alpha < 0.5 to preserve strict tier ordering")
    n = len(items)
    tiers = [float(x.tier) for x in items]
    mean_tier = sum(tiers) / n

    l3_indices = [idx for idx, x in enumerate(items) if x.tier == 3]
    a_tilde = [0.0] * n
    if len(l3_indices) > 1:
        l3_ranks = _centered_tie_ranks([items[idx].vlm_quality for idx in l3_indices])
        for idx, r in zip(l3_indices, l3_ranks):
            a_tilde[idx] = r

    raw = [(t - mean_tier) + alpha * r for t, r in zip(tiers, a_tilde)]
    if all(abs(x) < 1e-12 for x in raw):
        return [0.0] * n
    var = sum(x * x for x in raw) / n
    denom = max(var**0.5, sigma_floor)
    return [x / denom for x in raw]


def run_adversarial_pptd_audit_suite() -> dict[str, AuditVerdict]:
    """Execute the 5 canonical slide-edit adversarial reward-hacking checks."""
    clean = SlideState(0, 0, 0, 0, 0.98, 14.0, 0)
    cases = {
        "clean_valid_edit": clean,
        "text_deletion_hack": SlideState(0, 0, 0, 0, 0.42, 14.0, 0),
        "micro_font_shrink_hack": SlideState(0, 0, 0, 0, 0.99, 6.0, 0),
        "unauthorized_collateral_rewrite": SlideState(0, 0, 0, 3, 0.97, 14.0, 0),
        "occluder_masking_hack": SlideState(0, 0, 0, 0, 0.99, 14.0, 2),
    }
    return {name: audit_pptd_edit_candidate(st) for name, st in cases.items()}

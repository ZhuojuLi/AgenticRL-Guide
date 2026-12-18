"""Unit tests for PBRS policy invariance, HBA tier ordering, and anti-hacking audit."""

from __future__ import annotations

import math

from lab.rl.reward_shaping_audit import (
    HBAInput,
    SlideState,
    compute_hba_advantages,
    naive_nonpotential_step_reward,
    pbrs_step_reward,
    run_adversarial_pptd_audit_suite,
)


def test_pbrs_telescoping_kills_loop_farming_while_naive_reward_is_hackable() -> None:
    s_clean = SlideState(0, 0, 0, 0, 0.99, 14.0, 0)
    s_broken = SlideState(3, 0, 0, 0, 0.99, 14.0, 0)

    # 5 cycles of "deliberately break layout -> fix it back"
    traj = [s_clean, s_broken] * 5 + [s_clean]

    pbrs_total = sum(pbrs_step_reward(a, b, gamma=1.0) for a, b in zip(traj, traj[1:]))
    naive_total = sum(naive_nonpotential_step_reward(a, b) for a, b in zip(traj, traj[1:]))

    assert math.isclose(pbrs_total, 0.0, abs_tol=1e-12), "PBRS loop net gain must be identically zero"
    assert naive_total > 2.0, "Naive non-potential shaping leaks positive reward from break-fix loops"


def test_hba_strict_cross_tier_ordering_and_zero_mean() -> None:
    # Worst L=3 quality (0.0) must still strictly beat L=2, and group sum must be identically 0.
    group = [
        HBAInput(tier=0, vlm_quality=1.0),
        HBAInput(tier=1, vlm_quality=1.0),
        HBAInput(tier=2, vlm_quality=1.0),
        HBAInput(tier=3, vlm_quality=0.0),
        HBAInput(tier=3, vlm_quality=0.5),
        HBAInput(tier=3, vlm_quality=1.0),
    ]
    adv = compute_hba_advantages(group, alpha=0.25, sigma_floor=0.50)
    assert math.isclose(sum(adv), 0.0, abs_tol=1e-12)
    assert adv[0] < adv[1] < adv[2] < adv[3] < adv[4] < adv[5]
    # Even the worst L=3 candidate beats L=2 by at least +0.50 / sigma_grp
    assert adv[3] - adv[2] > 0.20


def test_pptd_adversarial_suite_zero_leak_interception() -> None:
    verdicts = run_adversarial_pptd_audit_suite()
    assert verdicts["clean_valid_edit"].passed_hard_gates is True
    assert verdicts["clean_valid_edit"].tier == 3
    assert verdicts["clean_valid_edit"].allow_vlm_rubric is True

    hack_cases = [
        "text_deletion_hack",
        "micro_font_shrink_hack",
        "unauthorized_collateral_rewrite",
        "occluder_masking_hack",
    ]
    for name in hack_cases:
        v = verdicts[name]
        assert v.passed_hard_gates is False, f"{name} must be intercepted"
        assert v.tier == 0, f"{name} must be classified as tier 0 hack"
        assert v.allow_vlm_rubric is False, f"{name} must never reach VLM rubric scoring"

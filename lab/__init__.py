"""Agentic RL Playbook: Minimal, verified PyTorch & statistical building blocks."""

from .eval_stats import (
    holm_bonferroni,
    paired_cluster_bootstrap_ci,
    paired_sign_flip_pvalue,
    pass_at_k_unbiased,
)
from .reward_shaping_audit import (
    HBAInput,
    SlideState,
    audit_pptd_edit_candidate,
    compute_hba_advantages,
    pbrs_step_reward,
    slide_potential,
)

__all__ = [
    "HBAInput",
    "SlideState",
    "audit_pptd_edit_candidate",
    "compute_hba_advantages",
    "holm_bonferroni",
    "paired_cluster_bootstrap_ci",
    "paired_sign_flip_pvalue",
    "pass_at_k_unbiased",
    "pbrs_step_reward",
    "slide_potential",
]

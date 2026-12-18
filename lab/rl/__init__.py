"""Core RLVR policy-gradient, reward-shaping, and evaluation-statistics building blocks."""

from __future__ import annotations

from .eval_stats import (
    BootstrapCI,
    DiversityDiagnostic,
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
from .reward_shaping_audit import (
    AuditVerdict,
    HBAInput,
    SlideState,
    audit_pptd_edit_candidate,
    compute_hba_advantages,
    naive_nonpotential_step_reward,
    pbrs_step_reward,
    run_adversarial_pptd_audit_suite,
    slide_potential,
)

__all__ = [
    "AuditVerdict",
    "BootstrapCI",
    "DiversityDiagnostic",
    "HBAInput",
    "SlideState",
    "audit_pptd_edit_candidate",
    "cluster_deltas",
    "compute_hba_advantages",
    "dataset_pass_at_k",
    "diagnose_sharpening_vs_expansion",
    "holm_bonferroni",
    "mcq_binomial_chance_pvalue",
    "mcq_min_passes_above_chance",
    "naive_nonpotential_step_reward",
    "paired_cluster_bootstrap_ci",
    "paired_sign_flip_pvalue",
    "pass_at_k_unbiased",
    "pbrs_step_reward",
    "run_adversarial_pptd_audit_suite",
    "single_vs_multilabel_order_drift_pp",
    "slide_potential",
    "total_variation_distance",
]

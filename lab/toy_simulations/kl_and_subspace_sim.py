"""Illustrative simulation based on assumed probabilities — not empirical benchmarks.

Forward-KL (SFT, mode-covering) vs Reverse-KL (OPD, mode-seeking) on a bimodal
teacher with a capacity-limited student, paired with a Fixed-beta vs Low-Rank
task-subspace KL forgetting trade-off simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def mean_val(values: Sequence[float]) -> float:
    """Arithmetic mean of a sequence (0.0 on empty input)."""
    return sum(values) / float(len(values)) if values else 0.0


def std_val(values: Sequence[float]) -> float:
    """Population standard deviation of a sequence."""
    if not values:
        return 0.0
    mu = mean_val(values)
    var = sum((v - mu) ** 2 for v in values) / float(len(values))
    return math.sqrt(var)


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pearson correlation coefficient between two equal-length sequences."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("xs and ys must be non-empty and equal length")
    mx = mean_val(xs)
    my = mean_val(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return num / (dx * dy)


def softmax_probs(logits: Sequence[float]) -> list[float]:
    """Numerically stable categorical softmax."""
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    """Discrete KL(p || q) in nats."""
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > eps:
            total += pi * (math.log(pi) - math.log(max(qi, eps)))
    return total


@dataclass(frozen=True)
class KLDirectionStats:
    objective: str
    mu: float
    sigma: float
    valid_mode_mass: float
    valley_hallucination_mass: float
    forward_kl: float
    reverse_kl: float


@dataclass(frozen=True)
class BetaLowRankStats:
    regime: str
    target_expected_reward: float
    alt_mode_retention: float
    general_cond_kl: float
    total_kl_to_ref: float


@dataclass(frozen=True)
class KLAndLowRankResult:
    forward_kl_sft: KLDirectionStats
    reverse_kl_opd: KLDirectionStats
    beta_regimes: tuple[BetaLowRankStats, ...]


def _bimodal_teacher(xs: Sequence[float]) -> list[float]:
    raw = [
        0.55 * math.exp(-0.5 * ((x + 3.0) / 0.75) ** 2)
        + 0.45 * math.exp(-0.5 * ((x - 3.0) / 0.75) ** 2)
        for x in xs
    ]
    z = sum(raw)
    return [v / z for v in raw]


def _unimodal_student(xs: Sequence[float], mu: float, log_sigma: float) -> list[float]:
    sigma = math.exp(log_sigma)
    inv_var = 1.0 / (sigma * sigma)
    logits = [-0.5 * ((x - mu) ** 2) * inv_var for x in xs]
    return softmax_probs(logits)


def _coarse_init_unimodal(
    xs: Sequence[float],
    teacher: Sequence[float],
    direction: str,
) -> tuple[float, float]:
    """Locate global basin via deterministic coarse grid before Adam refinement."""
    best_loss = float("inf")
    best_mu = 0.0
    best_ls = math.log(1.0)
    for mu_cand in (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0):
        for sig_cand in (0.5, 0.8, 1.2, 2.0, 3.5):
            ls_cand = math.log(sig_cand)
            q = _unimodal_student(xs, mu_cand, ls_cand)
            val = (
                kl_divergence(teacher, q)
                if direction == "forward"
                else kl_divergence(q, teacher)
            )
            if val < best_loss:
                best_loss = val
                best_mu = mu_cand
                best_ls = ls_cand
    return best_mu, best_ls


def _fit_unimodal_student(
    xs: Sequence[float],
    teacher: Sequence[float],
    *,
    direction: str,
    steps: int = 400,
    lr: float = 0.03,
) -> KLDirectionStats:
    if direction not in ("forward", "reverse"):
        raise ValueError(f"Unsupported KL direction: {direction}")

    eps = 1e-12
    mu, log_sigma = _coarse_init_unimodal(xs, teacher, direction)
    m_mu = v_mu = 0.0
    m_ls = v_ls = 0.0
    b1, b2 = 0.9, 0.999

    for step in range(1, steps + 1):
        sigma = math.exp(log_sigma)
        inv_var = 1.0 / (sigma * sigma)
        q = _unimodal_student(xs, mu, log_sigma)

        if direction == "forward":
            d_logits = [qi - pi for qi, pi in zip(q, teacher)]
        else:
            log_ratios = [
                math.log(max(qi, eps)) - math.log(max(pi, eps)) for qi, pi in zip(q, teacher)
            ]
            mean_lr = sum(qi * lr_i for qi, lr_i in zip(q, log_ratios))
            d_logits = [qi * (lr_i - mean_lr) for qi, lr_i in zip(q, log_ratios)]

        grad_mu = sum(dl * (x - mu) * inv_var for dl, x in zip(d_logits, xs))
        grad_log_sigma = sum(dl * ((x - mu) ** 2) * inv_var for dl, x in zip(d_logits, xs))

        m_mu = b1 * m_mu + (1.0 - b1) * grad_mu
        v_mu = b2 * v_mu + (1.0 - b2) * (grad_mu * grad_mu)
        m_ls = b1 * m_ls + (1.0 - b1) * grad_log_sigma
        v_ls = b2 * v_ls + (1.0 - b2) * (grad_log_sigma * grad_log_sigma)

        m_mu_hat = m_mu / (1.0 - b1**step)
        v_mu_hat = v_mu / (1.0 - b2**step)
        m_ls_hat = m_ls / (1.0 - b1**step)
        v_ls_hat = v_ls / (1.0 - b2**step)

        mu -= lr * m_mu_hat / (math.sqrt(v_mu_hat) + 1e-8)
        log_sigma = max(
            math.log(0.25),
            min(math.log(6.0), log_sigma - lr * m_ls_hat / (math.sqrt(v_ls_hat) + 1e-8)),
        )

    q_final = _unimodal_student(xs, mu, log_sigma)
    valid_mass = sum(
        qi for x, qi in zip(xs, q_final) if abs(x + 3.0) <= 1.5 or abs(x - 3.0) <= 1.5
    )
    valley_mass = sum(qi for x, qi in zip(xs, q_final) if abs(x) <= 1.0)
    label = (
        "Forward-KL (SFT, mode-covering)"
        if direction == "forward"
        else "Reverse-KL (OPD, mode-seeking)"
    )
    return KLDirectionStats(
        objective=label,
        mu=mu,
        sigma=math.exp(log_sigma),
        valid_mode_mass=valid_mass,
        valley_hallucination_mass=valley_mass,
        forward_kl=kl_divergence(teacher, q_final),
        reverse_kl=kl_divergence(q_final, teacher),
    )


def run_kl_and_low_rank_demo() -> KLAndLowRankResult:
    """Contrast Forward-KL vs Reverse-KL and Fixed-beta vs Low-Rank subspace anchoring."""
    xs = [-6.0 + 0.5 * i for i in range(25)]
    teacher = _bimodal_teacher(xs)
    fwd = _fit_unimodal_student(xs, teacher, direction="forward")
    rev = _fit_unimodal_student(xs, teacher, direction="reverse")

    ref_task = [0.24, 0.16, 0.60]
    ref_gen = [0.40, 0.30, 0.30]
    ref_task_logits = [math.log(p) for p in ref_task]
    ref_gen_logits = [math.log(p) for p in ref_gen]
    true_target_rewards = [1.0, 0.85, 0.0]
    spurious_general_drift = [0.35, -0.35, 0.0]

    regimes: list[BetaLowRankStats] = []
    configs = [
        ("Fixed beta=0.08 (full-rank)", 0.08, False),
        ("Fixed beta=0.35 (full-rank)", 0.35, False),
        ("Fixed beta=2.50 (full-rank)", 2.50, False),
        ("Low-Rank + beta=0.35 (anchored)", 0.35, True),
    ]
    for label, beta, low_rank_subspace in configs:
        q_task = softmax_probs(
            [z + r / beta for z, r in zip(ref_task_logits, true_target_rewards)]
        )
        if low_rank_subspace:
            q_gen = list(ref_gen)
        else:
            q_gen = softmax_probs(
                [z + d / beta for z, d in zip(ref_gen_logits, spurious_general_drift)]
            )

        target_reward = sum(p * r for p, r in zip(q_task, true_target_rewards))
        alt_retention = q_task[1] / ref_task[1]
        task_kl = kl_divergence(q_task, ref_task)
        gen_kl = kl_divergence(q_gen, ref_gen)
        mean_kl = 0.5 * (task_kl + gen_kl)

        regimes.append(
            BetaLowRankStats(
                regime=label,
                target_expected_reward=target_reward,
                alt_mode_retention=alt_retention,
                general_cond_kl=gen_kl,
                total_kl_to_ref=mean_kl,
            )
        )

    return KLAndLowRankResult(
        forward_kl_sft=fwd,
        reverse_kl_opd=rev,
        beta_regimes=tuple(regimes),
    )

"""Illustrative simulation based on assumed probabilities — not empirical benchmarks.

Pure-Python reference primitives for MoE TIM stability, Rubric RL, and RA-GRPO.

Zero external dependencies (Python standard library only) so every invariant runs
deterministically anywhere via `pytest` or `python3`.

Implements minimal, verified building blocks:
1. Score Centering (`arXiv:2609.20807`): exact sampler-expected policy-score
   subtraction `score_centering_softmax_gradient` (full-vocab & top-k + tail ratio
   `rho`, exact no-op when `p == q`, zero expected drift under `q`), plus scalar
   log-ratio offset centering helper `score_centering_advantages`.
2. IcePop / Trust Region Masking (`arXiv:2512.23075`) & Router Drift Control / RDC
   (`arXiv:2610.21682`): dual-sided importance-ratio masking and sequence-level
   MoE routing-divergence filtering for async rollouts.
3. ProRubric (`arXiv:2609.38847`) & Group-Shared Rubric Dropout (`arXiv:2608.11669`):
   non-compensatory conjunctive protocol gates with hard veto clauses + shared
   per-group criterion dropout (and FORK precision penalty, `arXiv:2610.33512`).
4. Swap-Pair Aggregation (`arXiv:2611.38264`): bidirectional AB/BA pairwise judge
   aggregation with flip-rate auditing and decoy-invariant dominance ranking.
5. Pre-RL Loophole Exposure Audit (`arXiv:2611.29651`): `Exposure = Propensity * FPR`
   ranking to predict which judge loopholes GRPO will exploit first.
6. RA-GRPO Crash Token Masking (`arXiv:2612.00307`): zeroing pre-error token
   advantages on crashed/truncated scripts so a localized bug does not penalize
   valid earlier code.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal, Sequence

PairWinner = Literal["a", "b", "tie"]
RoutingMetric = Literal["overlap", "jaccard"]


# ---------------------------------------------------------------------------
# 1. Score Centering (arXiv:2609.20807)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SoftmaxScoreCenteringResult:
    trainer_probs: tuple[float, ...]
    modeled_sampler_probs: tuple[float, ...]
    uncentered_grad: tuple[float, ...]
    expected_score_drift: tuple[float, ...]
    centered_grad: tuple[float, ...]
    tail_ratio: float


def _softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def score_centering_softmax_gradient(
    trainer_logits: Sequence[float],
    sampler_probs: Sequence[float],
    sampled_token: int,
    *,
    top_k_indices: Sequence[int] | None = None,
    tail_eps: float = 1e-6,
) -> SoftmaxScoreCenteringResult:
    """Exact Score Centering for a softmax policy (Marek & Ryabinin, `arXiv:2609.20807`)."""
    vocab = len(trainer_logits)
    if vocab == 0:
        raise ValueError("trainer_logits must be non-empty")
    if len(sampler_probs) != vocab:
        raise ValueError("sampler_probs must have the same vocabulary size as trainer_logits")
    if not (0 <= sampled_token < vocab):
        raise ValueError(f"sampled_token={sampled_token} out of bounds for vocab size {vocab}")
    if any(q_v < -1e-12 for q_v in sampler_probs):
        raise ValueError("sampler_probs must be non-negative")

    p = _softmax(trainer_logits)
    uncentered = [(1.0 if i == sampled_token else 0.0) - p[i] for i in range(vocab)]

    if top_k_indices is None:
        q_sum = sum(sampler_probs)
        if not math.isclose(q_sum, 1.0, abs_tol=1e-6):
            raise ValueError(f"sampler_probs must sum to 1.0 in full-vocab mode (got {q_sum})")
        q_hat = list(sampler_probs)
        tail_ratio = 1.0
    else:
        head_set = set(top_k_indices)
        if any(i < 0 or i >= vocab for i in head_set):
            raise ValueError("top_k_indices contains out-of-bounds token index")
        q_head_sum = sum(sampler_probs[i] for i in head_set)
        if q_head_sum > 1.0 + 1e-6:
            raise ValueError(f"Sum of sampler_probs over top_k_indices exceeds 1.0 ({q_head_sum})")
        p_head_sum = sum(p[i] for i in head_set)
        q_tail = max(0.0, 1.0 - q_head_sum)
        p_tail = max(1.0 - p_head_sum, tail_eps)
        tail_ratio = 1.0 if len(head_set) == vocab else (q_tail / p_tail)
        q_hat = [
            sampler_probs[i] if i in head_set else (tail_ratio * p[i]) for i in range(vocab)
        ]

    drift = [q_v - p_v for q_v, p_v in zip(q_hat, p)]
    centered = [u - d for u, d in zip(uncentered, drift)]
    return SoftmaxScoreCenteringResult(
        trainer_probs=tuple(p),
        modeled_sampler_probs=tuple(q_hat),
        uncentered_grad=tuple(uncentered),
        expected_score_drift=tuple(drift),
        centered_grad=tuple(centered),
        tail_ratio=tail_ratio,
    )


@dataclass(frozen=True)
class ScoreCenteringResult:
    raw_log_ratios: tuple[float, ...]
    centered_log_ratios: tuple[float, ...]
    raw_ratios: tuple[float, ...]
    centered_ratios: tuple[float, ...]
    centered_advantages: tuple[float, ...]
    estimated_bias: float


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def score_centering_advantages(
    train_logps: Sequence[float],
    rollout_logps: Sequence[float],
    advantages: Sequence[float],
    *,
    mask: Sequence[float] | None = None,
    expected_log_ratio_bias: Sequence[float] | None = None,
    clamp_log_ratio: float = 20.0,
) -> ScoreCenteringResult:
    """Scalar log-ratio offset centering helper for sequence/token IS ratio stabilization."""
    n = len(train_logps)
    if len(rollout_logps) != n or len(advantages) != n:
        raise ValueError("train_logps, rollout_logps, and advantages must have equal length")
    if mask is not None and len(mask) != n:
        raise ValueError("mask must match sequence length")
    if expected_log_ratio_bias is not None and len(expected_log_ratio_bias) != n:
        raise ValueError("expected_log_ratio_bias must match sequence length")
    if n == 0:
        return ScoreCenteringResult((), (), (), (), (), 0.0)

    weights = [1.0 if m > 0.0 else 0.0 for m in mask] if mask is not None else [1.0] * n
    raw_deltas = [t - r for t, r in zip(train_logps, rollout_logps)]

    active_count = sum(weights)
    if expected_log_ratio_bias is not None:
        biases = list(expected_log_ratio_bias)
        est_bias = (
            sum(b * w for b, w in zip(biases, weights)) / active_count
            if active_count > 0.0
            else 0.0
        )
    else:
        est_bias = (
            sum(d * w for d, w in zip(raw_deltas, weights)) / active_count
            if active_count > 0.0
            else 0.0
        )
        biases = [est_bias] * n

    centered_deltas = [
        (d - b) if w > 0.0 else 0.0 for d, b, w in zip(raw_deltas, biases, weights)
    ]
    raw_ratios = [
        math.exp(_clamp(d, -clamp_log_ratio, clamp_log_ratio)) if w > 0.0 else 0.0
        for d, w in zip(raw_deltas, weights)
    ]
    centered_ratios = [
        math.exp(_clamp(cd, -clamp_log_ratio, clamp_log_ratio)) if w > 0.0 else 0.0
        for cd, w in zip(centered_deltas, weights)
    ]
    centered_adv = [
        rho * a if w > 0.0 else 0.0 for rho, a, w in zip(centered_ratios, advantages, weights)
    ]

    return ScoreCenteringResult(
        raw_log_ratios=tuple(raw_deltas),
        centered_log_ratios=tuple(centered_deltas),
        raw_ratios=tuple(raw_ratios),
        centered_ratios=tuple(centered_ratios),
        centered_advantages=tuple(centered_adv),
        estimated_bias=est_bias,
    )


# ---------------------------------------------------------------------------
# 2. IcePop Masking (arXiv:2512.23075) & Router Drift Control (arXiv:2610.21682)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IcePopResult:
    weights: tuple[float, ...]
    keep_mask: tuple[bool, ...]
    raw_ratios: tuple[float, ...]
    rejected_low_frac: float
    rejected_high_frac: float


def icepop_importance_weights(
    train_logps: Sequence[float],
    rollout_logps: Sequence[float],
    *,
    low: float = 0.5,
    high: float = 2.0,
    mask: Sequence[float] | None = None,
    clamp_log_ratio: float = 20.0,
) -> IcePopResult:
    """Dual-sided trust-region masking (`IcePop`, `arXiv:2512.23075`)."""
    n = len(train_logps)
    if len(rollout_logps) != n:
        raise ValueError("train_logps and rollout_logps must have equal length")
    if mask is not None and len(mask) != n:
        raise ValueError("mask must match sequence length")
    if not (0.0 < low < high):
        raise ValueError("Require 0 < low < high")
    if n == 0:
        return IcePopResult((), (), (), 0.0, 0.0)

    active = [m > 0.0 for m in mask] if mask is not None else [True] * n
    raw_ratios: list[float] = []
    weights: list[float] = []
    keep_mask: list[bool] = []
    rej_low = 0
    rej_high = 0
    active_total = 0

    for t_lp, r_lp, is_act in zip(train_logps, rollout_logps, active):
        if not is_act:
            raw_ratios.append(0.0)
            weights.append(0.0)
            keep_mask.append(False)
            continue
        active_total += 1
        rho = math.exp(_clamp(t_lp - r_lp, -clamp_log_ratio, clamp_log_ratio))
        raw_ratios.append(rho)
        if rho < low:
            rej_low += 1
            weights.append(0.0)
            keep_mask.append(False)
        elif rho > high:
            rej_high += 1
            weights.append(0.0)
            keep_mask.append(False)
        else:
            weights.append(rho)
            keep_mask.append(True)

    denom = float(active_total) if active_total > 0 else 1.0
    return IcePopResult(
        weights=tuple(weights),
        keep_mask=tuple(keep_mask),
        raw_ratios=tuple(raw_ratios),
        rejected_low_frac=rej_low / denom,
        rejected_high_frac=rej_high / denom,
    )


@dataclass(frozen=True)
class RDCResult:
    keep_mask: tuple[bool, ...]
    divergences: tuple[float, ...]
    rejection_rate: float


def rdc_routing_divergence_mask(
    rollout_routes: Sequence[Sequence[Sequence[int]]],
    train_routes: Sequence[Sequence[Sequence[int]]],
    *,
    max_divergence: float = 0.20,
    metric: RoutingMetric = "overlap",
) -> RDCResult:
    """Sequence-level MoE Router Drift Control filter (`RDC`, `arXiv:2610.21682`)."""
    if len(rollout_routes) != len(train_routes):
        raise ValueError("rollout_routes and train_routes must have the same number of sequences")
    if not (0.0 <= max_divergence <= 1.0):
        raise ValueError("max_divergence must be in [0, 1]")
    if metric not in ("overlap", "jaccard"):
        raise ValueError(f"Unsupported routing metric: {metric}")
    if not rollout_routes:
        return RDCResult((), (), 0.0)

    divergences: list[float] = []
    keep_mask: list[bool] = []
    for seq_roll, seq_train in zip(rollout_routes, train_routes):
        if len(seq_roll) != len(seq_train):
            raise ValueError(
                "Each sequence must have matching decision counts between rollout and trainer"
            )
        if not seq_roll:
            divergences.append(0.0)
            keep_mask.append(True)
            continue
        step_divs: list[float] = []
        for r_exps, t_exps in zip(seq_roll, seq_train):
            s_r = set(r_exps)
            s_t = set(t_exps)
            inter = len(s_r & s_t)
            denom = max(len(s_r), len(s_t), 1) if metric == "overlap" else max(len(s_r | s_t), 1)
            step_divs.append(1.0 - (inter / float(denom)))
        mean_div = sum(step_divs) / float(len(step_divs))
        divergences.append(mean_div)
        keep_mask.append(mean_div <= max_divergence)

    rejected = sum(1 for keep in keep_mask if not keep)
    return RDCResult(
        keep_mask=tuple(keep_mask),
        divergences=tuple(divergences),
        rejection_rate=rejected / float(len(keep_mask)),
    )


# ---------------------------------------------------------------------------
# 3. ProRubric (arXiv:2609.38847) & Group-Shared Rubric Dropout (arXiv:2608.11669)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RubricCriterion:
    name: str
    weight: float
    score: float  # normalized in [0.0, 1.0]
    is_veto: bool = False
    veto_threshold: float = 0.5


@dataclass(frozen=True)
class ProRubricResult:
    score: float
    veto_triggered: bool
    failed_vetos: tuple[str, ...]
    active_non_veto_count: int
    raw_weighted_score: float


def sample_group_rubric_dropout_mask(
    num_criteria: int,
    *,
    group_size: int,
    drop_prob: float = 0.35,
    veto_indices: Sequence[int] = (),
    min_active_non_veto: int = 1,
    seed: int | None = None,
    rng: random.Random | None = None,
) -> list[tuple[bool, ...]]:
    """Sample one shared criterion mask for every candidate in a GRPO group (`2608.11669`)."""
    if num_criteria < 0 or group_size < 1:
        raise ValueError("num_criteria must be >= 0 and group_size >= 1")
    if not (0.0 <= drop_prob < 1.0):
        raise ValueError("drop_prob must satisfy 0.0 <= drop_prob < 1.0")
    veto_set = set(veto_indices)
    if any(idx < 0 or idx >= num_criteria for idx in veto_set):
        raise ValueError("veto_indices out of bounds")

    prng = rng if rng is not None else random.Random(seed)
    non_veto = [i for i in range(num_criteria) if i not in veto_set]
    mask = [True] * num_criteria
    for i in non_veto:
        if prng.random() < drop_prob:
            mask[i] = False

    required = min(min_active_non_veto, len(non_veto))
    active_non_veto = [i for i in non_veto if mask[i]]
    if len(active_non_veto) < required:
        dropped = [i for i in non_veto if not mask[i]]
        for idx in prng.sample(dropped, required - len(active_non_veto)):
            mask[idx] = True

    shared = tuple(mask)
    return [shared for _ in range(group_size)]


def prorubric_score(
    criteria: Sequence[RubricCriterion],
    *,
    active_mask: Sequence[bool] | None = None,
    veto_penalty: float = 0.0,
    precision_penalty: float = 0.0,
) -> ProRubricResult:
    """Evaluate a non-compensatory conjunctive protocol rubric (`ProRubric`, `2609.38847`)."""
    if active_mask is not None and len(active_mask) != len(criteria):
        raise ValueError("active_mask length must match criteria length")
    if precision_penalty < 0.0:
        raise ValueError("precision_penalty must be non-negative")

    failed_vetos: list[str] = []
    weighted_sum = 0.0
    total_weight = 0.0
    active_non_veto = 0

    for idx, c in enumerate(criteria):
        if not (0.0 <= c.score <= 1.0):
            raise ValueError(f"Criterion '{c.name}' score must be in [0, 1]")
        if c.weight < 0.0:
            raise ValueError(f"Criterion '{c.name}' weight must be non-negative")
        is_active = True if active_mask is None else bool(active_mask[idx])
        if c.is_veto:
            if c.score < c.veto_threshold:
                failed_vetos.append(c.name)
            continue
        if is_active:
            active_non_veto += 1
            weighted_sum += c.weight * c.score
            total_weight += c.weight

    raw_weighted = (weighted_sum / total_weight) if total_weight > 0.0 else 0.0
    if failed_vetos:
        return ProRubricResult(
            score=veto_penalty,
            veto_triggered=True,
            failed_vetos=tuple(failed_vetos),
            active_non_veto_count=active_non_veto,
            raw_weighted_score=raw_weighted,
        )

    final_score = _clamp(raw_weighted - precision_penalty, 0.0, 1.0)
    return ProRubricResult(
        score=final_score,
        veto_triggered=False,
        failed_vetos=(),
        active_non_veto_count=active_non_veto,
        raw_weighted_score=raw_weighted,
    )


# ---------------------------------------------------------------------------
# 4. Bidirectional Swap-Pair Aggregation (arXiv:2611.38264)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairwiseJudgment:
    candidate_a: str
    candidate_b: str
    winner_ab: PairWinner  # winner when presented as (A, B), in A/B frame
    winner_ba: PairWinner  # winner when presented as (B, A), mapped back to A/B frame


@dataclass(frozen=True)
class SwapPairResult:
    ranking: tuple[str, ...]
    consistent_wins: dict[str, int]
    win_rates: dict[str, float]
    dominated: tuple[str, ...]
    flip_count: int
    flip_rate: float


def swap_pair_aggregate(
    candidates: Sequence[str],
    judgments: Sequence[PairwiseJudgment],
) -> SwapPairResult:
    """Bidirectional AB/BA Swap-Pair aggregation with dominance filtering (`2611.38264`)."""
    cand_list = list(candidates)
    cand_set = set(cand_list)
    if len(cand_set) != len(cand_list):
        raise ValueError("candidates must be unique")

    beats: dict[str, set[str]] = {c: set() for c in cand_list}
    points: dict[str, float] = {c: 0.0 for c in cand_list}
    matches: dict[str, int] = {c: 0 for c in cand_list}
    flips = 0

    for j in judgments:
        if j.candidate_a not in cand_set or j.candidate_b not in cand_set:
            raise ValueError(f"Unknown candidate in judgment: {j.candidate_a}, {j.candidate_b}")
        if j.candidate_a == j.candidate_b:
            raise ValueError("Self-comparison judgment is invalid")
        matches[j.candidate_a] += 1
        matches[j.candidate_b] += 1

        if j.winner_ab == "a" and j.winner_ba == "a":
            beats[j.candidate_a].add(j.candidate_b)
            points[j.candidate_a] += 1.0
        elif j.winner_ab == "b" and j.winner_ba == "b":
            beats[j.candidate_b].add(j.candidate_a)
            points[j.candidate_b] += 1.0
        else:
            if j.winner_ab != j.winner_ba:
                flips += 1
            points[j.candidate_a] += 0.5
            points[j.candidate_b] += 0.5

    dominated_set: set[str] = set()
    for y in cand_list:
        for x in cand_list:
            if x != y and y in beats[x] and beats[y].issubset(beats[x]):
                dominated_set.add(y)
                break

    consistent_wins = {c: len(beats[c]) for c in cand_list}
    win_rates = {
        c: (points[c] / float(matches[c])) if matches[c] > 0 else 0.0 for c in cand_list
    }
    ordered = sorted(
        cand_list,
        key=lambda c: (c in dominated_set, -win_rates[c], -consistent_wins[c], c),
    )
    flip_rate = (flips / float(len(judgments))) if judgments else 0.0
    return SwapPairResult(
        ranking=tuple(ordered),
        consistent_wins=consistent_wins,
        win_rates=win_rates,
        dominated=tuple(sorted(dominated_set)),
        flip_count=flips,
        flip_rate=flip_rate,
    )


# ---------------------------------------------------------------------------
# 5. Pre-RL Loophole Exposure Audit (arXiv:2611.29651)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopholeAuditItem:
    name: str
    initial_propensity: float  # P_{pi_0}(pattern) in [0, 1]
    judge_fpr: float  # false-positive reward rate in [0, 1]


@dataclass(frozen=True)
class LoopholeExposureResult:
    name: str
    initial_propensity: float
    judge_fpr: float
    exposure: float
    flagged: bool


def compute_loophole_exposure(
    items: Sequence[LoopholeAuditItem],
    *,
    threshold: float = 0.02,
) -> list[LoopholeExposureResult]:
    """Predict first-exploited judge loopholes via `Exposure = Propensity * FPR` (`2611.29651`)."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be in [0, 1]")
    results: list[LoopholeExposureResult] = []
    for item in items:
        if not (0.0 <= item.initial_propensity <= 1.0):
            raise ValueError(f"initial_propensity out of [0, 1] for '{item.name}'")
        if not (0.0 <= item.judge_fpr <= 1.0):
            raise ValueError(f"judge_fpr out of [0, 1] for '{item.name}'")
        exp = item.initial_propensity * item.judge_fpr
        results.append(
            LoopholeExposureResult(
                name=item.name,
                initial_propensity=item.initial_propensity,
                judge_fpr=item.judge_fpr,
                exposure=exp,
                flagged=exp >= threshold,
            )
        )
    results.sort(key=lambda r: (-r.exposure, r.name))
    return results


# ---------------------------------------------------------------------------
# 6. RA-GRPO Crash Token Masking (arXiv:2612.00307)
# ---------------------------------------------------------------------------


def ra_grpo_crash_token_mask(
    advantages: Sequence[float],
    *,
    crashed: bool,
    error_token_start: int | None = None,
    error_token_end: int | None = None,
) -> list[float]:
    """Zero pre-error token advantages on crashed code rollouts (`RA-GRPO`, `2612.00307`)."""
    n = len(advantages)
    if not crashed:
        return list(advantages)
    if error_token_start is None:
        raise ValueError("error_token_start must be provided when crashed=True")
    if not (0 <= error_token_start < n):
        raise ValueError(f"error_token_start={error_token_start} out of bounds for length {n}")
    end = n if error_token_end is None else error_token_end
    if not (error_token_start < end <= n):
        raise ValueError(
            f"Require error_token_start < error_token_end <= {n}, got [{error_token_start}, {end})"
        )

    return [
        float(adv) if (error_token_start <= idx < end) else 0.0
        for idx, adv in enumerate(advantages)
    ]

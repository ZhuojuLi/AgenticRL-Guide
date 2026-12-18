"""Minimal CPU PyTorch causal-Transformer ablation for Correctness-Gated NLL Weighting.

Trains a 0.62M-parameter (623,232-parameter) Pre-LN causal Transformer from identical
initial weights across multiple random seeds on synthetic multi-turn tool-use sequences:
  - Routine valid turns (majority identity-copy tool call, low NLL once learned),
  - Rare complex valid turns (minority 2-program conditional permutation, high NLL),
  - Injected noisy error turns (`RECEIPT_ERR` on Turn 1) followed by verified
    clean recovery turns (`RECEIPT_OK` on Turn 2).

Implements a 2x3 full-factorial SFT loss-weighting ablation
(`{Ungated, Error-Gated} x {Uniform, Mild NLL (w_max=1.5), Aggressive NLL (w_max=3.5)}`):
  1. `uniform_ce`: ungated uniform cross-entropy across all assistant turns (`w = 1.0`).
  2. `naive_mild_nll`: ungated mild NLL reweighting (`w in [0.5, 1.5]`, `tau = 0.6`).
  3. `naive_high_nll`: ungated aggressive NLL upweighting (`w in [0.25, 3.5]`, `gamma = 1.6`).
  4. `error_mask_only`: locks `RECEIPT_ERR` turns strictly to `w = 0.0` (retaining them in
     context for Turn-2 recovery) with uniform `w = 1.0` on verified clean turns.
  5. `gated_mild_nll`: error-turn `0.0` gate + mild stabilized NLL weighting (`w in [0.5, 1.5]`,
     `gamma = 1.0`, `tau = 0.6`) with exact clean-token mass renormalization.
  6. `gated_aggressive_nll`: error-turn `0.0` gate + aggressive NLL upweighting
     (`w in [0.25, 3.5]`, `gamma = 1.6`), testing whether large NLL caps hurt stability.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing as mp
import os
import random
import statistics
import time
from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

WeightMode = Literal[
    "uniform_ce",
    "naive_mild_nll",
    "naive_high_nll",
    "error_mask_only",
    "gated_mild_nll",
    "gated_aggressive_nll",
    "gated_mild",
    "correctness_gated_nll",
]

DEFAULT_MODES: tuple[WeightMode, ...] = (
    "uniform_ce",
    "naive_mild_nll",
    "naive_high_nll",
    "error_mask_only",
    "gated_mild_nll",
    "gated_aggressive_nll",
)

GATED_MODES: frozenset[str] = frozenset(
    {
        "error_mask_only",
        "gated_mild_nll",
        "gated_aggressive_nll",
        "gated_mild",
        "correctness_gated_nll",
    }
)

# Mode presets: (is_gated, is_uniform, w_min, w_max, gamma, nll_floor)
_MODE_PRESETS: dict[str, tuple[bool, bool, float, float, float, float]] = {
    "uniform_ce": (False, True, 1.0, 1.0, 0.0, 0.0),
    "naive_mild_nll": (False, False, 0.5, 1.5, 1.0, 0.6),
    "naive_high_nll": (False, False, 0.25, 3.5, 1.6, 0.0),
    "error_mask_only": (True, True, 1.0, 1.0, 0.0, 0.0),
    "gated_mild_nll": (True, False, 0.5, 1.5, 1.0, 0.6),
    "gated_mild": (True, False, 0.5, 1.5, 1.0, 0.6),
    "gated_aggressive_nll": (True, False, 0.25, 3.5, 1.6, 0.0),
    "correctness_gated_nll": (True, False, 0.25, 3.5, 1.6, 0.0),
}

# Token vocabulary constants (vocab_size = 96, fixed sequence length = 28)
PAD_TOK = 0
BOS_TOK = 1
TASK_ROUTINE_TOK = 2
TASK_COMPLEX_TOK = 3
CALL_START_TOK = 5
TOOL_ROUTINE_TOK = 6
TOOL_COMPLEX_TOK = 7
TOOL_ERROR_TOK = 8
CALL_END_TOK = 9
RECEIPT_OK_TOK = 10
RECEIPT_ERR_TOK = 11
EOS_TOK = 12
PROG_OFFSET = 16  # 2 compositional routing programs: tokens 16..17
TAG_OFFSET = 20  # program verification tags: tokens 20..21
VAL_OFFSET = 24  # 16 payload symbols: tokens 24..39 (2 * 16^4 = 131,072 unique prompts)
VOCAB_SIZE = 96
SEQ_LEN = 28
EXPECTED_PARAM_COUNT = 623_232


@dataclass(frozen=True)
class ToyDataset:
    tokens: torch.Tensor  # [N, SEQ_LEN] long
    turn1_mask: torch.Tensor  # [N, SEQ_LEN] float (1.0 on Turn-1 assistant tokens)
    turn2_mask: torch.Tensor  # [N, SEQ_LEN] float (1.0 on Turn-2 assistant tokens)
    payload_mask: torch.Tensor  # [N, SEQ_LEN] float (excludes format delimiters CALL_START/END)
    turn1_is_error: torch.Tensor  # [N] bool
    is_complex: torch.Tensor  # [N] bool
    clean_turn1_targets: torch.Tensor  # [N, 7] long ground-truth valid action
    error_context_prefix: torch.Tensor  # [N, 17] long (Prompt + Error Turn 1 + RECEIPT_ERR)


@dataclass(frozen=True)
class ArmMetrics:
    mode: WeightMode
    param_count: int
    routine_acc: float
    rare_complex_acc: float
    recovery_acc: float
    error_emission_rate: float
    elapsed_sec: float


@dataclass(frozen=True)
class MultiSeedArmSummary:
    mode: WeightMode
    param_count: int
    n_seeds: int
    routine_acc_mean: float
    routine_acc_std: float
    rare_complex_acc_mean: float
    rare_complex_acc_std: float
    recovery_acc_mean: float
    recovery_acc_std: float
    error_emission_mean: float
    error_emission_std: float
    mean_elapsed_sec: float


def _valid_action_tokens(
    is_complex: bool, prog: int, k0: int, k1: int, k2: int, k3: int
) -> list[int]:
    """Deterministic 7-token valid tool call for routine copy vs rare multi-program routing."""
    if not is_complex:
        return [
            CALL_START_TOK,
            TOOL_ROUTINE_TOK,
            VAL_OFFSET + k0,
            VAL_OFFSET + k1,
            VAL_OFFSET + k2,
            VAL_OFFSET + k3,
            CALL_END_TOK,
        ]
    routed = (k3, k2, k1) if prog == 0 else (k2, k0, k3)
    return [
        CALL_START_TOK,
        TOOL_COMPLEX_TOK,
        TAG_OFFSET + prog,
        VAL_OFFSET + routed[0],
        VAL_OFFSET + routed[1],
        VAL_OFFSET + routed[2],
        CALL_END_TOK,
    ]


def _noisy_error_action_tokens(rng: random.Random) -> list[int]:
    """Injected corrupted Turn-1 tool call with high-entropy random arguments."""
    return [
        CALL_START_TOK,
        TOOL_ERROR_TOK,
        VAL_OFFSET + rng.randrange(16),
        VAL_OFFSET + rng.randrange(16),
        VAL_OFFSET + rng.randrange(16),
        VAL_OFFSET + rng.randrange(16),
        CALL_END_TOK,
    ]


def _pack_dataset(
    specs: Sequence[tuple[tuple[int, int, int, int, int], bool, bool]],
    rng: random.Random,
) -> ToyDataset:
    """Pack prompt keys and error-injection specs into fixed-length causal sequence tensors."""
    n = len(specs)
    tokens = torch.full((n, SEQ_LEN), PAD_TOK, dtype=torch.long)
    t1_mask = torch.zeros((n, SEQ_LEN), dtype=torch.float32)
    t2_mask = torch.zeros((n, SEQ_LEN), dtype=torch.float32)
    pay_mask = torch.zeros((n, SEQ_LEN), dtype=torch.float32)
    t1_err = torch.zeros(n, dtype=torch.bool)
    comp = torch.zeros(n, dtype=torch.bool)
    clean_targets = torch.zeros((n, 7), dtype=torch.long)
    err_prefix = torch.zeros((n, 17), dtype=torch.long)
    noop_commit = [CALL_START_TOK, TOOL_ROUTINE_TOK, 84, 84, 84, 84, CALL_END_TOK]

    for i, ((prog, k0, k1, k2, k3), is_comp, inject_err) in enumerate(specs):
        task_tok = TASK_COMPLEX_TOK if is_comp else TASK_ROUTINE_TOK
        prompt = [
            BOS_TOK,
            task_tok,
            PROG_OFFSET + prog,
            VAL_OFFSET + k0,
            VAL_OFFSET + k1,
            VAL_OFFSET + k2,
            VAL_OFFSET + k3,
        ]
        valid_act = _valid_action_tokens(is_comp, prog, k0, k1, k2, k3)
        err_act = _noisy_error_action_tokens(rng)

        if inject_err:
            t1_act, rec1, t2_act, t2_active = err_act, [RECEIPT_ERR_TOK, 80, 81], valid_act, True
        else:
            t1_act, rec1, t2_act, t2_active = valid_act, [RECEIPT_OK_TOK, 82, 83], noop_commit, False

        seq = prompt + t1_act + rec1 + t2_act + [RECEIPT_OK_TOK, 82, 83, EOS_TOK]
        tokens[i] = torch.tensor(seq, dtype=torch.long)
        t1_mask[i, 7:14] = 1.0
        pay_mask[i, 8:13] = 1.0  # exclude CALL_START (7) and CALL_END (13)
        if t2_active:
            t2_mask[i, 17:24] = 1.0
            pay_mask[i, 18:23] = 1.0
        t1_err[i] = inject_err
        comp[i] = is_comp
        clean_targets[i] = torch.tensor(valid_act, dtype=torch.long)
        err_prefix[i] = torch.tensor(
            prompt + err_act + [RECEIPT_ERR_TOK, 80, 81], dtype=torch.long
        )

    return ToyDataset(
        tokens=tokens,
        turn1_mask=t1_mask,
        turn2_mask=t2_mask,
        payload_mask=pay_mask,
        turn1_is_error=t1_err,
        is_complex=comp,
        clean_turn1_targets=clean_targets,
        error_context_prefix=err_prefix,
    )


def build_synthetic_splits(
    *,
    n_train: int = 1024,
    n_test_per_type: int = 160,
    seed: int = 0,
) -> tuple[ToyDataset, ToyDataset]:
    """Build disjoint train/test multi-turn trajectory datasets (0% prompt tuple overlap)."""
    rng = random.Random(seed)
    seen: set[tuple[int, int, int, int, int]] = set()
    needed = n_train + 2 * n_test_per_type
    unique_keys: list[tuple[int, int, int, int, int]] = []
    while len(unique_keys) < needed:
        cand = (
            rng.randrange(2),
            rng.randrange(16),
            rng.randrange(16),
            rng.randrange(16),
            rng.randrange(16),
        )
        if cand not in seen:
            seen.add(cand)
            unique_keys.append(cand)

    train_keys = unique_keys[:n_train]
    test_routine_keys = unique_keys[n_train : n_train + n_test_per_type]
    test_complex_keys = unique_keys[n_train + n_test_per_type : needed]

    train_specs: list[tuple[tuple[int, int, int, int, int], bool, bool]] = []
    for k in train_keys:
        # Rare complex tasks are 14% of prompts; ~35% of trajectories have an injected Turn-1 error.
        is_comp = rng.random() < 0.14
        inject_err = rng.random() < (0.42 if is_comp else 0.34)
        train_specs.append((k, is_comp, inject_err))

    test_specs = [(k, False, False) for k in test_routine_keys] + [
        (k, True, False) for k in test_complex_keys
    ]
    return _pack_dataset(train_specs, rng), _pack_dataset(test_specs, rng)


class _CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class TinyCausalTransformer(nn.Module):
    """0.62M-parameter (623,232-parameter) Pre-LN causal Transformer for CPU SFT experiments."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = SEQ_LEN,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 512,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [_CausalBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _bsz, seqlen = idx.shape
        pos = torch.arange(seqlen, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count (623,232 for default TinyCausalTransformer)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_turn_token_weights(
    per_token_nll_detached: torch.Tensor,
    turn1_mask: torch.Tensor,
    turn2_mask: torch.Tensor,
    payload_mask: torch.Tensor,
    turn1_is_error: torch.Tensor,
    *,
    mode: WeightMode,
    w_min: float | None = None,
    w_max: float | None = None,
    gamma: float | None = None,
    nll_floor: float | None = None,
) -> torch.Tensor:
    """Vectorized per-token loss weights [B, T] with exact eligible-token renormalization."""
    if mode not in _MODE_PRESETS:
        raise ValueError(f"Unsupported weight mode: {mode}")

    is_gated, is_uniform, def_wmin, def_wmax, def_gamma, def_floor = _MODE_PRESETS[mode]
    eff_wmin = def_wmin if w_min is None else w_min
    eff_wmax = def_wmax if w_max is None else w_max
    eff_gamma = def_gamma if gamma is None else gamma
    eff_floor = def_floor if nll_floor is None else nll_floor

    err_f = turn1_is_error.to(dtype=per_token_nll_detached.dtype).unsqueeze(-1)
    t1_elig = turn1_mask * (1.0 - err_f) if is_gated else turn1_mask
    t2_elig = turn2_mask
    eligible_mask = t1_elig + t2_elig

    if is_uniform:
        return eligible_mask.clone()

    target_mass = float(eligible_mask.sum())
    if target_mass <= 0.0:
        return torch.zeros_like(per_token_nll_detached)

    p1 = t1_elig * payload_mask
    p2 = t2_elig * payload_mask
    act1 = t1_elig.sum(dim=-1) > 0.0
    act2 = t2_elig.sum(dim=-1) > 0.0
    s1 = (per_token_nll_detached * p1).sum(dim=-1) / p1.sum(dim=-1).clamp_min(1.0)
    s2 = (per_token_nll_detached * p2).sum(dim=-1) / p2.sum(dim=-1).clamp_min(1.0)

    n_active_turns = int(act1.sum()) + int(act2.sum())
    if n_active_turns == 0:
        return torch.zeros_like(per_token_nll_detached)

    mean_score = max(float((s1[act1].sum() + s2[act2].sum()) / float(n_active_turns)), 1e-6)
    ratio1 = (s1 + eff_floor) / (mean_score + eff_floor)
    ratio2 = (s2 + eff_floor) / (mean_score + eff_floor)

    m1 = torch.where(
        act1,
        torch.clamp(ratio1.pow(eff_gamma), min=eff_wmin, max=eff_wmax),
        torch.zeros_like(s1),
    )
    m2 = torch.where(
        act2,
        torch.clamp(ratio2.pow(eff_gamma), min=eff_wmin, max=eff_wmax),
        torch.zeros_like(s2),
    )
    raw_weights = m1.unsqueeze(-1) * t1_elig + m2.unsqueeze(-1) * t2_elig
    raw_mass = float(raw_weights.sum())
    if raw_mass <= 1e-12:
        return torch.zeros_like(per_token_nll_detached)
    return raw_weights * (target_mass / raw_mass)


def weighted_token_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
) -> torch.Tensor:
    """Numerically stable weighted cross-entropy (safe on all-zero masks and extreme logits)."""
    flat_logits = logits.reshape(-1, logits.size(-1)).to(dtype=torch.float32)
    flat_targets = targets.reshape(-1)
    per_tok_nll = F.cross_entropy(flat_logits, flat_targets, reduction="none").view_as(targets)
    w = token_weights.to(dtype=torch.float32)
    denom = w.sum()
    if float(denom) <= 1e-12:
        return (flat_logits * 0.0).sum()
    return (per_tok_nll * w).sum() / denom


@torch.no_grad()
def _greedy_complete(
    model: TinyCausalTransformer, prefix: torch.Tensor, steps: int
) -> torch.Tensor:
    """Autoregressively decode `steps` greedy tokens after `prefix` [B, P]."""
    cur = prefix.clone()
    for _ in range(steps):
        logits = model(cur)
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur = torch.cat([cur, next_tok], dim=1)
    return cur[:, -steps:]


@torch.no_grad()
def evaluate_arm(
    model: TinyCausalTransformer,
    test_data: ToyDataset,
    mode: WeightMode,
    elapsed_sec: float,
) -> ArmMetrics:
    """Evaluate greedy Turn-1 accuracy, error-turn emission rate, and Turn-2 recovery accuracy."""
    model.eval()
    prompts = test_data.tokens[:, :7]
    pred_t1 = _greedy_complete(model, prompts, steps=7)
    exact_t1 = (pred_t1 == test_data.clean_turn1_targets).all(dim=-1)
    emitted_error_tool = pred_t1[:, 1] == TOOL_ERROR_TOK

    routine_idx = ~test_data.is_complex
    complex_idx = test_data.is_complex
    routine_acc = float(exact_t1[routine_idx].float().mean())
    complex_acc = float(exact_t1[complex_idx].float().mean())
    err_rate = float(emitted_error_tool.float().mean())

    pred_rec = _greedy_complete(model, test_data.error_context_prefix, steps=7)
    rec_acc = float((pred_rec == test_data.clean_turn1_targets).all(dim=-1).float().mean())

    return ArmMetrics(
        mode=mode,
        param_count=count_parameters(model),
        routine_acc=routine_acc,
        rare_complex_acc=complex_acc,
        recovery_acc=rec_acc,
        error_emission_rate=err_rate,
        elapsed_sec=elapsed_sec,
    )


def train_single_arm(
    mode: WeightMode,
    init_state: dict[str, torch.Tensor],
    train_data: ToyDataset,
    test_data: ToyDataset,
    *,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 3e-3,
    seed: int = 0,
) -> ArmMetrics:
    """Train one weighting regime from shared initial model weights."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = TinyCausalTransformer()
    model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    n = train_data.tokens.size(0)
    gen = torch.Generator().manual_seed(seed + 17)

    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            seq = train_data.tokens[idx]
            inp = seq[:, :-1]
            tgt = seq[:, 1:]
            t1_m = train_data.turn1_mask[idx, 1:]
            t2_m = train_data.turn2_mask[idx, 1:]
            pay_m = train_data.payload_mask[idx, 1:]
            t1_err = train_data.turn1_is_error[idx]

            logits = model(inp)
            with torch.no_grad():
                tok_nll = F.cross_entropy(
                    logits.detach().reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                    reduction="none",
                ).view_as(tgt)
                weights = compute_turn_token_weights(
                    tok_nll, t1_m, t2_m, pay_m, t1_err, mode=mode
                )

            loss = weighted_token_ce_loss(logits, tgt, weights)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    elapsed = time.perf_counter() - t0
    return evaluate_arm(model, test_data, mode=mode, elapsed_sec=elapsed)


def run_comparison(
    *,
    seed: int = 0,
    epochs: int = 12,
    n_train: int = 1024,
    n_test_per_type: int = 160,
    modes: Sequence[WeightMode] = DEFAULT_MODES,
) -> list[ArmMetrics]:
    """Run all SFT weighting arms for a single seed on pure CPU and return metrics."""
    torch.manual_seed(seed)
    base_model = TinyCausalTransformer()
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    train_data, test_data = build_synthetic_splits(
        n_train=n_train, n_test_per_type=n_test_per_type, seed=seed
    )
    return [
        train_single_arm(m, init_state, train_data, test_data, epochs=epochs, seed=seed)
        for m in modes
    ]


def _seed_worker(
    args: tuple[int, int, int, int, tuple[WeightMode, ...], int],
) -> list[ArmMetrics]:
    """Isolated process worker for multi-seed CPU execution."""
    seed, epochs, n_train, n_test_per_type, modes, num_threads = args
    torch.set_num_threads(num_threads)
    return run_comparison(
        seed=seed,
        epochs=epochs,
        n_train=n_train,
        n_test_per_type=n_test_per_type,
        modes=modes,
    )


def summarize_multi_seed(
    per_seed_results: Sequence[Sequence[ArmMetrics]],
) -> list[MultiSeedArmSummary]:
    """Aggregate per-seed ArmMetrics lists into mean +- sample-std summaries."""
    if not per_seed_results or not per_seed_results[0]:
        return []

    n_seeds = len(per_seed_results)
    modes = [r.mode for r in per_seed_results[0]]
    param_count = per_seed_results[0][0].param_count

    def _mean_std(vals: list[float]) -> tuple[float, float]:
        mean_v = statistics.mean(vals)
        std_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        return mean_v, std_v

    summaries: list[MultiSeedArmSummary] = []
    for arm_idx, mode in enumerate(modes):
        arm_runs = [seed_res[arm_idx] for seed_res in per_seed_results]
        rout_m, rout_s = _mean_std([r.routine_acc for r in arm_runs])
        rare_m, rare_s = _mean_std([r.rare_complex_acc for r in arm_runs])
        rec_m, rec_s = _mean_std([r.recovery_acc for r in arm_runs])
        err_m, err_s = _mean_std([r.error_emission_rate for r in arm_runs])
        mean_sec = statistics.mean([r.elapsed_sec for r in arm_runs])
        summaries.append(
            MultiSeedArmSummary(
                mode=mode,
                param_count=param_count,
                n_seeds=n_seeds,
                routine_acc_mean=rout_m,
                routine_acc_std=rout_s,
                rare_complex_acc_mean=rare_m,
                rare_complex_acc_std=rare_s,
                recovery_acc_mean=rec_m,
                recovery_acc_std=rec_s,
                error_emission_mean=err_m,
                error_emission_std=err_s,
                mean_elapsed_sec=mean_sec,
            )
        )
    return summaries


def run_multi_seed_comparison(
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    epochs: int = 12,
    n_train: int = 1024,
    n_test_per_type: int = 160,
    modes: Sequence[WeightMode] = DEFAULT_MODES,
    max_workers: int | None = None,
) -> tuple[list[MultiSeedArmSummary], list[list[ArmMetrics]]]:
    """Run controlled multi-seed SFT ablation across all modes on CPU."""
    seed_tuple = tuple(int(s) for s in seeds)
    mode_tuple = tuple(modes)
    cpu_total = os.cpu_count() or 1
    threads_per_worker = min(4, cpu_total)
    if max_workers is None:
        workers = min(len(seed_tuple), max(1, cpu_total // max(1, threads_per_worker)))
    else:
        workers = max(1, min(len(seed_tuple), max_workers))

    tasks = [
        (s, epochs, n_train, n_test_per_type, mode_tuple, threads_per_worker) for s in seed_tuple
    ]
    if workers <= 1 or len(seed_tuple) <= 1:
        torch.set_num_threads(threads_per_worker)
        per_seed = [_seed_worker(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            per_seed = list(ex.map(_seed_worker, tasks))
    return summarize_multi_seed(per_seed), per_seed


def format_metrics_table(results: Sequence[ArmMetrics]) -> str:
    """Format single-seed SFT weighting comparison metrics as a Markdown table."""
    header = (
        "| SFT Weighting Regime | Routine Acc | Rare Complex Acc "
        "| Turn-2 Recovery Acc | Error-Turn Emission | CPU Time |"
    )
    lines = [header, "|---|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(
            f"| `{r.mode}` | {r.routine_acc * 100:.1f}% "
            f"| **{r.rare_complex_acc * 100:.1f}%** "
            f"| {r.recovery_acc * 100:.1f}% "
            f"| **{r.error_emission_rate * 100:.1f}%** "
            f"| {r.elapsed_sec:.2f}s |"
        )
    return "\n".join(lines)


def format_multi_seed_table(summaries: Sequence[MultiSeedArmSummary]) -> str:
    """Format multi-seed mean +- std SFT ablation summary as a Markdown table."""
    header = (
        "| SFT Weighting Regime | Routine Acc | Rare Complex Acc "
        "| Turn-2 Recovery Acc | Error-Turn Emission |"
    )
    lines = [header, "|---|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(
            f"| `{s.mode}` "
            f"| {s.routine_acc_mean * 100:.1f} ± {s.routine_acc_std * 100:.1f}% "
            f"| **{s.rare_complex_acc_mean * 100:.1f} ± {s.rare_complex_acc_std * 100:.1f}%** "
            f"| {s.recovery_acc_mean * 100:.1f} ± {s.recovery_acc_std * 100:.1f}% "
            f"| **{s.error_emission_mean * 100:.1f} ± {s.error_emission_std * 100:.1f}%** |"
        )
    return "\n".join(lines)


def _parse_seeds_arg(raw_seeds: str) -> list[int]:
    parts = [p.strip() for p in raw_seeds.split(",") if p.strip()]
    if not parts:
        raise ValueError("--seeds must specify at least one integer seed")
    return [int(p) for p in parts]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CPU PyTorch 6-arm causal-Transformer SFT weighting ablation."
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated random seeds for mean ± std summary (default: 0,1,2,3,4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional single random seed for a fast 1-seed run (overrides --seeds)",
    )
    parser.add_argument(
        "--epochs", type=int, default=12, help="Training epochs per arm (default: 12)"
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.seed is not None:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        results = run_comparison(seed=args.seed, epochs=args.epochs)
        total_sec = time.perf_counter() - t_start
        p_cnt = results[0].param_count if results else 0
        print(
            f"=== Weighted SFT Causal-Transformer Toy ({p_cnt / 1e6:.2f}M / {p_cnt:,} params, "
            f"CPU-only, seed={args.seed}, total={total_sec:.2f}s) ==="
        )
        print(format_metrics_table(results))
        return

    seeds = _parse_seeds_arg(args.seeds)
    summaries, _per_seed = run_multi_seed_comparison(seeds=seeds, epochs=args.epochs)
    total_sec = time.perf_counter() - t_start
    p_cnt = summaries[0].param_count if summaries else 0
    seed_label = ",".join(str(s) for s in seeds)
    print(
        f"=== Weighted SFT 6-Arm Ablation ({p_cnt / 1e6:.2f}M / {p_cnt:,} params, "
        f"CPU-only, seeds={seed_label}, total={total_sec:.2f}s) ==="
    )
    print(format_multi_seed_table(summaries))


if __name__ == "__main__":
    main()

"""Minimal (<200 LOC) pure-PyTorch RLVR / GRPO family policy-gradient losses.

Implements:
- Schulman k1 / k2 / k3 KL estimators (k3: unbiased and strictly non-negative).
- Group / batch / unscaled advantage computation (GRPO vs Dr.GRPO).
- Vanilla GRPO, Dr.GRPO, DAPO (Clip-Higher + token-level normalization),
  GSPO (sequence-level geometric ratio), GSPO-token (stop-gradient token attribution),
  and CISPO (stopped-gradient clipped IS weight).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

LossMode = Literal["grpo", "dr_grpo", "dapo", "gspo", "gspo_token", "cispo"]
ScaleMode = Literal["group", "batch", "none"]
KLKind = Literal["k1", "k2", "k3"]


@dataclass
class LossOutput:
    loss: torch.Tensor
    pg_loss: torch.Tensor
    kl_mean: torch.Tensor
    clip_low_frac: torch.Tensor
    clip_high_frac: torch.Tensor
    effective_token_weights: torch.Tensor


def schulman_kl(
    logp: torch.Tensor,
    ref_logp: torch.Tensor,
    kind: KLKind = "k3",
    clamp_log_ratio: float = 20.0,
) -> torch.Tensor:
    """Per-token KL(pi || pi_ref) estimator using Schulman (2020) k1/k2/k3."""
    log_r = torch.clamp(ref_logp - logp, min=-clamp_log_ratio, max=clamp_log_ratio)
    if kind == "k1":
        return -log_r
    if kind == "k2":
        return 0.5 * log_r.pow(2)
    if kind == "k3":
        return torch.expm1(log_r) - log_r  # (r - 1) - log r >= 0, unbiased
    raise ValueError(f"Unsupported KL kind: {kind}")


def compute_advantages(
    rewards: torch.Tensor,
    group_size: int,
    scale_rewards: ScaleMode = "group",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute group-centered advantages with configurable std scaling."""
    if rewards.ndim != 1 or rewards.numel() % group_size != 0:
        raise ValueError("rewards must be 1-D with length divisible by group_size")
    grouped = rewards.view(-1, group_size)
    centered = grouped - grouped.mean(dim=-1, keepdim=True)
    if scale_rewards == "none":
        adv = centered
    elif scale_rewards == "group":
        std = grouped.std(dim=-1, keepdim=True, unbiased=False)
        adv = torch.where(std > eps, centered / (std + eps), torch.zeros_like(centered))
    elif scale_rewards == "batch":
        std = rewards.std(unbiased=False)
        adv = centered / (std + eps) if std > eps else torch.zeros_like(centered)
    else:
        raise ValueError(f"Unsupported scale_rewards: {scale_rewards}")
    return adv.reshape(-1)


def policy_entropy_from_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean per-token Shannon entropy over active response tokens."""
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    token_entropy = -(probs * log_probs).sum(dim=-1)
    denom = mask.sum().clamp_min(1.0)
    return (token_entropy * mask).sum() / denom


def grpo_family_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    ref_logp: torch.Tensor | None = None,
    *,
    mode: LossMode = "dapo",
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    beta_kl: float = 0.01,
    kl_kind: KLKind = "k3",
    max_completion_length: int | None = None,
    clamp_log_ratio: float = 20.0,
) -> LossOutput:
    """Compute GRPO / Dr.GRPO / DAPO / GSPO / GSPO-token / CISPO loss.

    Args:
        logp: Current policy token log-probs, shape [B, T].
        old_logp: Behavior policy token log-probs, shape [B, T].
        advantages: Sequence advantages [B] or token-level advantages [B, T].
        response_mask: Binary float mask of trainable assistant tokens, shape [B, T].
        ref_logp: Reference policy token log-probs, shape [B, T] (optional if beta_kl=0).
        mode: Loss formulation selector.
        eps_low: Lower clipping bound (1 - eps_low).
        eps_high: Upper clipping bound (1 + eps_high); set > eps_low for DAPO Clip-Higher.
        beta_kl: Reverse KL regularization coefficient.
        kl_kind: Schulman KL estimator ('k1', 'k2', 'k3').
        max_completion_length: Global constant denominator used by Dr.GRPO.
    """
    mask = response_mask.to(dtype=logp.dtype)
    adv = advantages.unsqueeze(-1).expand_as(logp) if advantages.ndim == 1 else advantages
    seq_lens = mask.sum(dim=-1).clamp_min(1.0)  # [B]
    log_ratio = torch.clamp(logp - old_logp, min=-clamp_log_ratio, max=clamp_log_ratio)

    if mode in ("gspo", "gspo_token"):
        seq_log_ratio = (log_ratio * mask).sum(dim=-1) / seq_lens  # [B]
        seq_ratio = torch.exp(torch.clamp(seq_log_ratio, -clamp_log_ratio, clamp_log_ratio))
        if mode == "gspo":
            seq_adv = (adv * mask).sum(dim=-1) / seq_lens
            clipped = torch.clamp(seq_ratio, 1.0 - eps_low, 1.0 + eps_high)
            surr = torch.minimum(seq_ratio * seq_adv, clipped * seq_adv)
            pg_loss = -surr.mean()
            clip_low = ((seq_ratio < 1.0 - eps_low) & (seq_adv < 0)).float().mean()
            clip_high = ((seq_ratio > 1.0 + eps_high) & (seq_adv > 0)).float().mean()
            eff_w = mask / (logp.size(0) * seq_lens.unsqueeze(-1))
        else:
            # GSPO-token: forward ratio = seq_ratio, backward grad flows strictly through token logp.
            s_i = seq_ratio.unsqueeze(-1)
            tok_ratio = s_i.detach() * torch.exp(logp - logp.detach())
            clipped = torch.clamp(tok_ratio, 1.0 - eps_low, 1.0 + eps_high)
            surr = torch.minimum(tok_ratio * adv, clipped * adv)
            pg_loss = -(((surr * mask).sum(dim=-1) / seq_lens).mean())
            clip_low = (((s_i < 1.0 - eps_low) & (adv < 0)) * mask).sum() / mask.sum().clamp_min(1.0)
            clip_high = (((s_i > 1.0 + eps_high) & (adv > 0)) * mask).sum() / mask.sum().clamp_min(1.0)
            eff_w = mask / (logp.size(0) * seq_lens.unsqueeze(-1))
    else:
        ratio = torch.exp(log_ratio)
        clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
        if mode == "cispo":
            per_token_obj = clipped.detach() * adv * logp
        else:
            per_token_obj = torch.minimum(ratio * adv, clipped * adv)

        if mode == "grpo":
            # Response-level normalization: 1/(B * |y_i|) induces length bias.
            pg_loss = -(((per_token_obj * mask).sum(dim=-1) / seq_lens).mean())
            eff_w = mask / (logp.size(0) * seq_lens.unsqueeze(-1))
        elif mode == "dr_grpo":
            # Constant-length normalization: eliminates per-sample 1/|y_i| length bias.
            norm_len = float(max_completion_length or logp.size(1))
            denom = logp.size(0) * norm_len
            pg_loss = -(per_token_obj * mask).sum() / denom
            eff_w = mask / denom
        elif mode in ("dapo", "cispo"):
            # Token-level normalization across all active tokens in the batch.
            total_tokens = mask.sum().clamp_min(1.0)
            pg_loss = -(per_token_obj * mask).sum() / total_tokens
            eff_w = mask / total_tokens
        else:
            raise ValueError(f"Unsupported loss mode: {mode}")

        active = mask.sum().clamp_min(1.0)
        clip_low = (((ratio < 1.0 - eps_low) & (adv < 0)) * mask).sum() / active
        clip_high = (((ratio > 1.0 + eps_high) & (adv > 0)) * mask).sum() / active

    if beta_kl > 0.0 and ref_logp is not None:
        per_token_kl = schulman_kl(logp, ref_logp, kind=kl_kind, clamp_log_ratio=clamp_log_ratio)
        kl_mean = (per_token_kl * mask).sum() / mask.sum().clamp_min(1.0)
    else:
        kl_mean = logp.new_zeros(())

    total_loss = pg_loss + beta_kl * kl_mean
    return LossOutput(
        loss=total_loss,
        pg_loss=pg_loss,
        kl_mean=kl_mean,
        clip_low_frac=clip_low,
        clip_high_frac=clip_high,
        effective_token_weights=eff_w,
    )

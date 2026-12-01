"""Runnable autoregressive comparison of Vanilla GRPO vs Dr.GRPO vs DAPO.

Models a genuine autoregressive policy with two coupled decisions per trajectory:
  1. Token 0 (strategy head): picks among 3 branches
       - common_valid  (reward = 1.0, fixed length 12, high initial prob)
       - rare_valid    (reward = 1.0, fixed length 20, low initial prob ~0.04)
       - wrong_branch  (reward = 0.0, variable length via geometric CONTINUE/STOP head)
  2. Tokens 1..T-1 on wrong_branch: autoregressive Bernoulli CONTINUE vs STOP head.

Directly reproduces the two classic RLVR optimization phenomena:
  - Length bias (Dr.GRPO, arXiv:2503.20783): Vanilla GRPO's per-sequence 1/|y_i|
    normalization penalizes long wrong completions less per token than short wrong
    completions, inflating wrong-response length. Dr.GRPO and DAPO remove this artifact.
  - Clip-Higher (DAPO, arXiv:2503.14476): Asymmetric eps_high=0.28 unblocks rare
    positive exploration branches during multi-epoch updates, preserving higher
    strategy entropy than symmetric clipping (eps_high=0.20).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn

from lab.grpo_losses import compute_advantages, grpo_family_loss


@dataclass
class RunMetrics:
    mode: str
    init_wrong_len: float
    final_wrong_len: float
    init_entropy: float
    final_entropy: float
    final_valid_prob: float
    final_rare_valid_prob: float


class AutoregressiveCadPolicy(nn.Module):
    """Minimal autoregressive policy with a 3-way strategy head + wrong-branch length head."""

    def __init__(self) -> None:
        super().__init__()
        # Strategy logits: [common_valid, rare_valid (~4%), wrong_branch (~55%)]
        self.strategy_logits = nn.Parameter(torch.tensor([0.15, -2.05, 0.45], dtype=torch.float32))
        # Continuation logit for wrong trajectories: sigmoid(1.386) ~= 0.80 -> E[len] ~ 6
        self.wrong_continue_logit = nn.Parameter(torch.tensor(1.386, dtype=torch.float32))

    def strategy_probs(self) -> torch.Tensor:
        return torch.softmax(self.strategy_logits, dim=-1)

    def expected_wrong_length(self, max_len: int = 48) -> float:
        p = float(torch.sigmoid(self.wrong_continue_logit))
        # Token 0 (strategy) + geometric continuation steps capped at max_len - 1
        exp_len = 1.0
        surv = 1.0
        for _ in range(1, max_len):
            exp_len += surv
            surv *= p
        return exp_len

    def sample_group(
        self,
        group_size: int,
        max_len: int,
        generator: torch.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample G trajectories and return (branch_ids, lengths, actions, rewards)."""
        with torch.no_grad():
            probs = self.strategy_probs()
            p_cont = float(torch.sigmoid(self.wrong_continue_logit))
            branches = torch.multinomial(probs, num_samples=group_size, replacement=True, generator=generator)
            actions = torch.zeros(group_size, max_len, dtype=torch.long)
            mask = torch.zeros(group_size, max_len, dtype=torch.float32)
            rewards = torch.zeros(group_size, dtype=torch.float32)

            for i in range(group_size):
                b = int(branches[i])
                actions[i, 0] = b
                if b == 0:  # common_valid
                    length = 12
                    mask[i, :length] = 1.0
                    rewards[i] = 1.0
                elif b == 1:  # rare_valid
                    length = 20
                    mask[i, :length] = 1.0
                    rewards[i] = 1.0
                else:  # wrong_branch: autoregressive CONTINUE (1) until STOP (0) or max_len
                    mask[i, 0] = 1.0
                    for t in range(1, max_len - 1):
                        u = float(torch.rand((), generator=generator))
                        cont = 1 if u < p_cont else 0
                        actions[i, t] = cont
                        mask[i, t] = 1.0
                        if cont == 0:
                            break
                    else:
                        actions[i, max_len - 1] = 0
                        mask[i, max_len - 1] = 1.0
                    rewards[i] = 0.0
            return branches, actions, mask, rewards

    def token_logprobs(self, branches: torch.Tensor, actions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute exact autoregressive per-token log-probabilities for sampled batch."""
        bsz, max_len = actions.shape
        logp = torch.zeros(bsz, max_len, dtype=torch.float32)
        strat_logp = torch.log_softmax(self.strategy_logits, dim=-1)
        log_cont = torch.nn.functional.logsigmoid(self.wrong_continue_logit)
        log_stop = torch.nn.functional.logsigmoid(-self.wrong_continue_logit)

        # Token 0: exact strategy choice log-prob
        logp[:, 0] = strat_logp[branches]
        # Tokens 1..T-1: for wrong trajectories, exact Bernoulli CONTINUE/STOP log-probs;
        # valid trajectories emit deterministic body tokens (logp = 0, masked active).
        is_wrong = (branches == 2).unsqueeze(-1)
        body_logp = torch.where(actions[:, 1:] == 1, log_cont, log_stop)
        logp[:, 1:] = torch.where(is_wrong, body_logp, torch.zeros_like(body_logp)) * mask[:, 1:]
        return logp


def run_variant(
    mode: str,
    *,
    scale_rewards: str,
    eps_low: float,
    eps_high: float,
    steps: int = 80,
    prompts_per_step: int = 16,
    group_size: int = 8,
    inner_epochs: int = 4,
    max_len: int = 48,
    lr: float = 0.06,
    seed: int = 2026,
) -> RunMetrics:
    gen = torch.Generator().manual_seed(seed)
    policy = AutoregressiveCadPolicy()
    ref_policy = AutoregressiveCadPolicy()
    ref_policy.load_state_dict(policy.state_dict())
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    def stats() -> Tuple[float, float, float, float]:
        with torch.no_grad():
            sp = policy.strategy_probs()
            ent = float(-(sp * sp.clamp_min(1e-12).log()).sum())
            return policy.expected_wrong_length(max_len), ent, float(sp[0] + sp[1]), float(sp[1])

    init_wlen, init_ent, _, _ = stats()
    total_batch = prompts_per_step * group_size

    for _ in range(steps):
        branches, actions, mask, rewards = policy.sample_group(total_batch, max_len, gen)
        adv = compute_advantages(rewards, group_size=group_size, scale_rewards=scale_rewards)  # type: ignore[arg-type]
        if mode == "dapo":
            # Dynamic Sampling: drop zero-variance groups where all samples share identical reward.
            keep = adv.abs() > 1e-8
            if keep.sum() < group_size:
                continue
            branches, actions, mask, adv = branches[keep], actions[keep], mask[keep], adv[keep]

        with torch.no_grad():
            old_logp = policy.token_logprobs(branches, actions, mask)
            ref_logp = ref_policy.token_logprobs(branches, actions, mask)

        for _ in range(inner_epochs):
            opt.zero_grad()
            logp = policy.token_logprobs(branches, actions, mask)
            out = grpo_family_loss(
                logp=logp,
                old_logp=old_logp,
                advantages=adv,
                response_mask=mask,
                ref_logp=ref_logp,
                mode=mode,  # type: ignore[arg-type]
                eps_low=eps_low,
                eps_high=eps_high,
                beta_kl=0.0,
                max_completion_length=max_len,
            )
            out.loss.backward()
            opt.step()

    final_wlen, final_ent, final_valid, final_rare = stats()
    return RunMetrics(
        mode=mode,
        init_wrong_len=init_wlen,
        final_wrong_len=final_wlen,
        init_entropy=init_ent,
        final_entropy=final_ent,
        final_valid_prob=final_valid,
        final_rare_valid_prob=final_rare,
    )


def main() -> None:
    configs = [
        ("grpo", "group", 0.20, 0.20),
        ("dr_grpo", "none", 0.20, 0.20),
        ("dapo", "none", 0.20, 0.28),
    ]
    results: List[RunMetrics] = [
        run_variant(mode, scale_rewards=scale, eps_low=el, eps_high=eh)
        for mode, scale, el, eh in configs
    ]
    print("| Variant | Wrong E[Len] (Init -> Final) | Strategy Entropy (Init -> Final) | Valid Prob | Rare-Alt Prob |")
    print("|---|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| `{r.mode}` | {r.init_wrong_len:.2f} -> **{r.final_wrong_len:.2f}** "
            f"| {r.init_entropy:.3f} -> {r.final_entropy:.3f} "
            f"| {r.final_valid_prob:.4f} | {r.final_rare_valid_prob:.4f} |"
        )


if __name__ == "__main__":
    main()

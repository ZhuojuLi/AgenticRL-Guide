"""Unit tests verifying mathematical invariants of lab/grpo_losses.py."""

import math
import torch

from lab.grpo_losses import (
    compute_advantages,
    grpo_family_loss,
    policy_entropy_from_logits,
    schulman_kl,
)


def test_schulman_k3_nonnegative_and_zero_at_identity() -> None:
    torch.manual_seed(0)
    logp = torch.randn(8, 32) - 2.0
    ref_logp = torch.randn(8, 32) - 2.0
    k3 = schulman_kl(logp, ref_logp, kind="k3")
    assert torch.all(k3 >= -1e-6), "Schulman k3 must be strictly non-negative"
    k3_same = schulman_kl(logp, logp, kind="k3")
    assert torch.allclose(k3_same, torch.zeros_like(k3_same), atol=1e-7)


def test_schulman_k3_unbiased_against_exact_kl() -> None:
    """Monte Carlo expectation of k3 over pi_theta matches exact categorical KL(pi || ref)."""
    torch.manual_seed(42)
    logits_p = torch.tensor([1.2, -0.3, 0.5, -1.1, 0.0], dtype=torch.float64)
    logits_q = torch.tensor([0.4, 0.2, -0.1, -0.5, 0.3], dtype=torch.float64)
    log_p = torch.log_softmax(logits_p, dim=-1)
    log_q = torch.log_softmax(logits_q, dim=-1)
    p = log_p.exp()
    exact_kl = float((p * (log_p - log_q)).sum())

    samples = torch.multinomial(p, num_samples=200_000, replacement=True)
    k3_est = float(schulman_kl(log_p[samples], log_q[samples], kind="k3").mean())
    assert abs(k3_est - exact_kl) < 0.01


def test_grpo_length_bias_vs_dr_grpo_invariance() -> None:
    """Vanilla GRPO weights short samples more heavily per token; Dr.GRPO keeps per-token weight equal."""
    logp = torch.zeros(2, 16, requires_grad=True)
    old_logp = logp.detach().clone()
    mask = torch.zeros(2, 16)
    mask[0, :4] = 1.0   # short sample (len 4)
    mask[1, :16] = 1.0  # long sample (len 16)
    adv = torch.tensor([-1.0, -1.0])

    out_grpo = grpo_family_loss(logp, old_logp, adv, mask, mode="grpo", beta_kl=0.0)
    out_grpo.loss.backward()
    g_grpo = logp.grad.detach().clone()
    # Short wrong token receives 4x larger penalty magnitude than long wrong token.
    assert math.isclose(abs(float(g_grpo[0, 0])) / abs(float(g_grpo[1, 0])), 4.0, rel_tol=1e-5)

    logp2 = torch.zeros(2, 16, requires_grad=True)
    out_dr = grpo_family_loss(logp2, old_logp, adv, mask, mode="dr_grpo", beta_kl=0.0, max_completion_length=16)
    out_dr.loss.backward()
    g_dr = logp2.grad.detach().clone()
    assert math.isclose(abs(float(g_dr[0, 0])), abs(float(g_dr[1, 0])), rel_tol=1e-5)


def test_dapo_clip_higher_unblocks_rare_positive_token() -> None:
    """At ratio=1.24 with adv>0, symmetric eps=0.2 clips grad to 0 while eps_high=0.28 keeps grad."""
    old_logp = torch.full((1, 4), -2.0)
    delta = math.log(1.24)
    mask = torch.ones(1, 4)
    adv = torch.tensor([1.0])

    logp_sym = (old_logp + delta).detach().requires_grad_(True)
    out_sym = grpo_family_loss(logp_sym, old_logp, adv, mask, mode="dapo", eps_low=0.2, eps_high=0.2, beta_kl=0.0)
    out_sym.loss.backward()
    assert torch.allclose(logp_sym.grad, torch.zeros_like(logp_sym.grad))
    assert math.isclose(float(out_sym.clip_high_frac), 1.0, rel_tol=1e-6)

    logp_high = (old_logp + delta).detach().requires_grad_(True)
    out_high = grpo_family_loss(logp_high, old_logp, adv, mask, mode="dapo", eps_low=0.2, eps_high=0.28, beta_kl=0.0)
    out_high.loss.backward()
    assert torch.all(logp_high.grad < 0.0)  # minimizing loss pushes logp up
    assert math.isclose(float(out_high.clip_high_frac), 0.0, abs_tol=1e-6)


def test_gspo_token_forward_matches_sequence_ratio_and_preserves_token_grad() -> None:
    """GSPO-token shares sequence-level ratio forward value while routing per-token advantages backward."""
    old_logp = torch.tensor([[-1.0, -1.0, -1.0, -1.0]])
    logp = torch.tensor([[-0.9999, -1.0001, -0.9999, -1.0001]], requires_grad=True)
    mask = torch.ones(1, 4)
    token_adv = torch.tensor([[1.0, 0.0, -0.5, 0.0]])  # turn-level masked advantage

    out = grpo_family_loss(
        logp, old_logp, token_adv, mask, mode="gspo_token", eps_low=3e-4, eps_high=4e-4, beta_kl=0.0
    )
    out.loss.backward()
    assert float(logp.grad[0, 0]) < 0.0
    assert math.isclose(float(logp.grad[0, 1]), 0.0, abs_tol=1e-7)
    assert float(logp.grad[0, 2]) > 0.0


def test_compute_advantages_group_vs_none_difficulty_bias() -> None:
    """Dividing by group std amplifies extreme-difficulty groups relative to Dr.GRPO ('none')."""
    # Group 0: 50% solve rate (max variance); Group 1: 1/8 solve rate (low variance)
    rewards = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
    adv_group = compute_advantages(rewards, group_size=8, scale_rewards="group")
    adv_none = compute_advantages(rewards, group_size=8, scale_rewards="none")
    # In group-scaled GRPO, the lone winner in the hard group gets a much larger spike than 50/50 winners.
    assert float(adv_group[8]) > 2.5 * float(adv_group[0])
    # Without std division, advantages stay bounded by reward scale.
    assert abs(float(adv_none[8]) - 0.875) < 1e-6
    assert abs(float(adv_none[:8].sum())) < 1e-6


def test_policy_entropy_from_logits() -> None:
    logits = torch.zeros(2, 4, 8)  # uniform over 8 tokens -> entropy = ln(8)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.float32)
    ent = float(policy_entropy_from_logits(logits, mask))
    assert math.isclose(ent, math.log(8.0), rel_tol=1e-5)


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"PASSED {_name}")
    print("ALL TORCH TESTS PASSED")


"""Regression tests for GBRBM training from torch.inference_mode() tensors."""

import numpy as np
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


class _FixedSampler:  # pylint: disable=too-few-public-methods
    """Deterministic Ising sampler for offline tests."""

    def solve(self, ising_mat):
        """Return two valid spin rows matching ising_mat width."""
        width = ising_mat.shape[0]
        rows = np.ones((2, width), dtype=np.float64)
        rows[1, 0] = -1.0
        return rows


def test_gbrbm_positive_phase_and_energy_accept_inference_mode_tensors():
    """GBRBM energy, forward, objective, and positive_phase_energy_expectation must backprop."""
    torch.manual_seed(0)
    bm_inf = GaussianBernoulliRestrictedBoltzmannMachine(
        3, 2, device=torch.device("cpu")
    )
    bm_ref = GaussianBernoulliRestrictedBoltzmannMachine(
        3, 2, device=torch.device("cpu")
    )
    bm_ref.load_state_dict(bm_inf.state_dict())

    sampler = _FixedSampler()
    with torch.inference_mode():
        s_gauss_inf = torch.randn(4, 3)
        s_neg_inf = bm_inf.gibbs_sample(n_step=2, n_sample=4)
        s_sampled_inf = bm_inf.sample(sampler)
    assert s_gauss_inf.is_inference()
    assert s_neg_inf.is_inference()
    assert s_sampled_inf.is_inference()

    loss_inf = (
        bm_inf.positive_phase_energy_expectation(s_gauss_inf).mean()
        - bm_inf.energy(s_neg_inf, enable_grad=True).mean()
    )
    loss_inf.backward()

    loss_ref = (
        bm_ref.positive_phase_energy_expectation(s_gauss_inf.clone()).mean()
        - bm_ref.energy(s_neg_inf.clone(), enable_grad=True).mean()
    )
    loss_ref.backward()

    torch.testing.assert_close(loss_inf, loss_ref)
    for (name, p_inf), (_, p_ref) in zip(
        bm_inf.named_parameters(), bm_ref.named_parameters()
    ):
        assert p_inf.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_inf.grad, p_ref.grad)

    # objective() with inference-mode positive and sampled negative states.
    bm_inf.zero_grad()
    bm_ref.zero_grad()
    obj_inf = bm_inf.objective(s_neg_inf, s_sampled_inf)
    obj_inf.backward()
    obj_ref = bm_ref.objective(s_neg_inf.clone(), s_sampled_inf.clone())
    obj_ref.backward()
    torch.testing.assert_close(obj_inf, obj_ref)
    for (_, p_inf), (_, p_ref) in zip(
        bm_inf.named_parameters(), bm_ref.named_parameters()
    ):
        torch.testing.assert_close(p_inf.grad, p_ref.grad)


def test_gbrbm_preserves_gradients_for_normal_grad_requiring_inputs():
    """Regular grad-requiring inputs must still receive gradients."""
    torch.manual_seed(1)
    bm = GaussianBernoulliRestrictedBoltzmannMachine(
        2, 2, device=torch.device("cpu")
    )
    x = torch.randn(3, 2, requires_grad=True)
    bm.positive_phase_energy_expectation(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    s_all = torch.randn(3, 4, requires_grad=True)
    bm(s_all).sum().backward()
    assert s_all.grad is not None and torch.isfinite(s_all.grad).all()

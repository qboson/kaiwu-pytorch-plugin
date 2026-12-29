"""Regression tests for training BM and RBM from torch.inference_mode() tensors."""

import numpy as np
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine


class _FixedSampler:  # pylint: disable=too-few-public-methods
    """Deterministic Ising sampler for offline tests."""

    def solve(self, ising_mat):
        """Return two valid spin rows matching ising_mat width."""
        width = ising_mat.shape[0]
        rows = np.ones((2, width), dtype=np.float64)
        rows[1, 0] = -1.0
        return rows


def test_bm_objective_and_forward_accept_inference_mode_states():
    """BoltzmannMachine.objective and forward must backprop from inference-mode samples."""
    torch.manual_seed(0)
    bm_inf = BoltzmannMachine(4, device=torch.device("cpu"))
    bm_ref = BoltzmannMachine(4, device=torch.device("cpu"))
    bm_ref.load_state_dict(bm_inf.state_dict())

    sampler = _FixedSampler()
    with torch.inference_mode():
        s_pos_inf = bm_inf.gibbs_sample(num_steps=2, s_visible=torch.ones(2, 2))
        s_neg_inf = bm_inf.sample(sampler)
    assert s_pos_inf.is_inference()
    assert s_neg_inf.is_inference()

    loss_inf = bm_inf.objective(s_pos_inf, s_neg_inf)
    loss_inf.backward()

    loss_ref = bm_ref.objective(s_pos_inf.clone(), s_neg_inf.clone())
    loss_ref.backward()

    torch.testing.assert_close(loss_inf, loss_ref)
    torch.testing.assert_close(bm_inf.quadratic_coef.grad, bm_ref.quadratic_coef.grad)
    torch.testing.assert_close(bm_inf.linear_bias.grad, bm_ref.linear_bias.grad)

    # Direct forward() on an inference tensor must also backprop cleanly.
    bm_inf.zero_grad()
    bm_inf(s_pos_inf).mean().backward()
    assert bm_inf.quadratic_coef.grad is not None
    assert torch.isfinite(bm_inf.quadratic_coef.grad).all()


def test_rbm_objective_forward_and_get_hidden_accept_inference_mode_tensors():
    """RestrictedBoltzmannMachine must backprop from inference-mode visible/sampled states."""
    torch.manual_seed(1)
    rbm_inf = RestrictedBoltzmannMachine(3, 2, device=torch.device("cpu"))
    rbm_ref = RestrictedBoltzmannMachine(3, 2, device=torch.device("cpu"))
    rbm_ref.load_state_dict(rbm_inf.state_dict())

    sampler = _FixedSampler()
    with torch.inference_mode():
        s_vis_inf = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        s_pos_inf = rbm_inf.get_hidden(s_vis_inf)
        s_neg_inf = rbm_inf.sample(sampler)
    assert s_vis_inf.is_inference()
    assert s_pos_inf.is_inference()
    assert s_neg_inf.is_inference()

    loss_inf = rbm_inf.objective(s_pos_inf, s_neg_inf)
    loss_inf.backward()

    loss_ref = rbm_ref.objective(s_pos_inf.clone(), s_neg_inf.clone())
    loss_ref.backward()

    torch.testing.assert_close(loss_inf, loss_ref)
    torch.testing.assert_close(rbm_inf.quadratic_coef.grad, rbm_ref.quadratic_coef.grad)
    torch.testing.assert_close(rbm_inf.linear_bias.grad, rbm_ref.linear_bias.grad)

    # get_hidden(..., requires_grad=True) with inference-mode visible input.
    rbm_inf.zero_grad()
    rbm_ref.zero_grad()
    rbm_inf.get_hidden(s_vis_inf, requires_grad=True).sum().backward()
    rbm_ref.get_hidden(s_vis_inf.clone(), requires_grad=True).sum().backward()
    torch.testing.assert_close(rbm_inf.quadratic_coef.grad, rbm_ref.quadratic_coef.grad)
    torch.testing.assert_close(rbm_inf.linear_bias.grad, rbm_ref.linear_bias.grad)


def test_bm_and_rbm_preserve_gradients_for_normal_grad_requiring_inputs():
    """Non-inference grad-requiring inputs must still receive input gradients."""
    torch.manual_seed(2)
    bm = BoltzmannMachine(4, device=torch.device("cpu"))
    rbm = RestrictedBoltzmannMachine(2, 2, device=torch.device("cpu"))

    x_bm = torch.randn(2, 4, requires_grad=True)
    bm(x_bm).sum().backward()
    assert x_bm.grad is not None and torch.isfinite(x_bm.grad).all()

    x_rbm = torch.randn(2, 2, requires_grad=True)
    rbm.get_hidden(x_rbm, requires_grad=True).sum().backward()
    assert x_rbm.grad is not None and torch.isfinite(x_rbm.grad).all()

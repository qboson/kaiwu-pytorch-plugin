"""Regression tests for RestrictedBoltzmannMachine 1D and shape-validated layer propagation."""

import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


def test_get_hidden_1d_input_returns_single_row_matching_2d():
    """1D visible input (num_visible,) should return (1, num_nodes) matching 2D (1, num_visible)."""
    rbm = RestrictedBoltzmannMachine(3, 2)
    s_vis_1d = torch.tensor([1.0, 0.0, 1.0])
    s_vis_2d = s_vis_1d.unsqueeze(0)

    out_1d = rbm.get_hidden(s_vis_1d)
    out_2d = rbm.get_hidden(s_vis_2d)

    assert out_1d.shape == (1, 5)
    assert torch.allclose(out_1d, out_2d)


def test_get_visible_1d_input_returns_single_row_matching_2d():
    """1D hidden input (num_hidden,) should return (1, num_nodes) matching 2D (1, num_hidden)."""
    rbm = RestrictedBoltzmannMachine(3, 2)
    s_hid_1d = torch.tensor([1.0, 0.0])
    s_hid_2d = s_hid_1d.unsqueeze(0)

    out_1d = rbm.get_visible(s_hid_1d)
    out_2d = rbm.get_visible(s_hid_2d)

    assert out_1d.shape == (1, 5)
    assert torch.allclose(out_1d, out_2d)


@pytest.mark.parametrize("outer_grad_enabled", [True, False])
def test_get_hidden_preserves_autograd_for_1d_input(outer_grad_enabled):
    """Explicit gradient tracking covers the reshape even inside no_grad."""
    rbm = RestrictedBoltzmannMachine(3, 2)
    s_vis_1d = torch.tensor([1.0, 0.0, 1.0], requires_grad=True)

    with torch.set_grad_enabled(outer_grad_enabled):
        out = rbm.get_hidden(s_vis_1d, requires_grad=True)
    assert out.shape == (1, 5)
    out.sum().backward()
    assert s_vis_1d.grad is not None
    assert s_vis_1d.grad.shape == (3,)


def test_get_hidden_and_get_visible_reject_invalid_rank_or_width():
    """3D+ inputs or mismatched feature widths must raise ValueError."""
    rbm = RestrictedBoltzmannMachine(3, 2)
    with pytest.raises(ValueError):
        rbm.get_hidden(torch.ones(2, 2, 3))
    with pytest.raises(ValueError):
        rbm.get_hidden(torch.ones(2, 4))
    with pytest.raises(ValueError):
        rbm.get_visible(torch.ones(2, 2, 2))
    with pytest.raises(ValueError):
        rbm.get_visible(torch.ones(2, 3))

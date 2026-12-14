"""Regression tests for BoltzmannMachine.gibbs_sample visible input shape handling."""

import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine


def test_gibbs_sample_accepts_1d_visible_input():
    """1D visible input (num_visible,) should sample a single (1, num_nodes) state."""
    bm = BoltzmannMachine(4)
    s_vis = torch.tensor([1.0, 0.0])

    samples = bm.gibbs_sample(num_steps=3, s_visible=s_vis)
    assert samples.shape == (1, 4)
    assert torch.equal(samples[0, :2], s_vis)
    assert torch.all((samples == 0) | (samples == 1))


def test_gibbs_sample_rejects_invalid_visible_rank_or_width():
    """3D+ s_visible or s_visible wider than num_nodes must raise ValueError."""
    bm = BoltzmannMachine(4)
    with pytest.raises(ValueError):
        bm.gibbs_sample(num_steps=3, s_visible=torch.ones(2, 3, 2))
    with pytest.raises(ValueError):
        bm.gibbs_sample(num_steps=3, s_visible=torch.ones(1, 5))

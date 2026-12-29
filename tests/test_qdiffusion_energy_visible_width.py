"""Regression tests for EnergyModel visible width validation."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qdiffusion import EnergyModel


class _OneSpinSampler:
    def solve(self, mat):
        k = mat.shape[0] - 1
        return np.ones((1, k + 1), dtype=int)


@pytest.mark.parametrize("shape", [(2, 1), (2, 3), (2, 4), (2,), (2, 1, 2)])
def test_score_visible_logits_rejects_mismatched_shape(shape):
    """score_visible_logits must reject non-2D or wrong-width visible logits."""
    em = EnergyModel(bm_num_visible=2, bm_num_hidden=2, sampler=_OneSpinSampler())
    with pytest.raises(ValueError, match="visible_logits must have shape"):
        em.score_visible_logits(torch.randn(*shape))


@pytest.mark.parametrize("shape", [(2, 1), (2, 3), (2,)])
def test_sample_hidden_state_rejects_mismatched_shape(shape):
    """sample_hidden_state must reject non-2D or wrong-width visible states."""
    em = EnergyModel(bm_num_visible=2, bm_num_hidden=2, sampler=_OneSpinSampler())
    with pytest.raises(ValueError, match="visible_state must have shape"):
        em.sample_hidden_state(torch.randn(*shape))


def test_score_visible_logits_accepts_matching_width():
    """Valid [batch, bm_num_visible] inputs still score normally."""
    torch.manual_seed(0)
    em = EnergyModel(bm_num_visible=2, bm_num_hidden=2, sampler=_OneSpinSampler())
    with torch.no_grad():
        energy = em.score_visible_logits(torch.randn(2, 2))
    assert energy.shape == (2, 1)
    assert torch.isfinite(energy).all()

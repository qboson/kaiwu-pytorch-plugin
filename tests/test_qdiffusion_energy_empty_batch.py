"""Regression tests for empty batch handling in EnergyModel."""

import numpy as np
import torch

from kaiwu.torch_plugin.quantum_ai.qdiffusion import EnergyModel


class _DummySampler:
    def solve(self, mat):
        k = mat.shape[0] - 1
        return np.ones((1, k + 1), dtype=int)


def test_energy_model_handles_empty_batch():
    """Empty [0, bm_num_visible] inputs must return empty tensors instead of torch.cat error."""
    em = EnergyModel(bm_num_visible=2, bm_num_hidden=2, sampler=_DummySampler())

    full_states, split_sizes = em.sample_hidden_state(torch.zeros(0, 2))
    assert full_states.shape == (0, 4)
    assert split_sizes.shape == (0,)

    scores = em.score_visible_logits(torch.zeros(0, 2))
    assert scores.shape == (0, 1)

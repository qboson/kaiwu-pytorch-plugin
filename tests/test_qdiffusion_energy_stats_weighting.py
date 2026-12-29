"""Regression tests for equal-weight candidate diagnostics in EnergyModel."""

import numpy as np
import torch

from kaiwu.torch_plugin.quantum_ai.qdiffusion import EnergyModel


class _UnequalRowSampler:
    def __init__(self) -> None:
        self.call = 0

    def solve(self, mat):
        k = mat.shape[0] - 1
        self.call += 1
        if self.call == 1:
            # 8 rows of all +1 spins (hidden_on_ratio = 1.0)
            return np.ones((8, k + 1), dtype=int)
        # 2 rows of all -1 spins (with aux=+1 -> hidden_on_ratio = 0.0)
        rows = -np.ones((2, k + 1), dtype=int)
        rows[:, -1] = 1
        return rows


def test_score_visible_logits_weights_stats_equally_per_candidate():
    """Candidates returning different solver row counts must weight diagnostics equally."""
    em = EnergyModel(bm_num_visible=2, bm_num_hidden=2, sampler=_UnequalRowSampler())
    with torch.no_grad():
        em.score_visible_logits(torch.zeros(2, 2))
    stats = em.get_last_stats()
    # Equal-weight mean of (1.0, 0.0) is 0.5, NOT row-weighted 8/10 = 0.8
    assert torch.isclose(stats["hidden_on_ratio"], torch.tensor(0.5), atol=1e-5)

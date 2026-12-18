"""Bound QDEQ state history without changing the forward search basis."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.quantum_ai import qdeq


@pytest.mark.parametrize("width, depth", [(1, 8), (3, 8), (8, 4), (7, 1)])
def test_directions_agree_with_full_history(monkeypatch, width, depth):
    config = qdeq.QDEQConfig(num_basis=width, history_size=depth)
    directions = qdeq._search_directions
    full_r, full_dz, full_dr = [], [], []
    retained = []

    def observe(residual, old_r, old_dz, old_dr, num_basis):
        retained.append(len(old_r) + len(old_dz) + len(old_dr))
        if full_r:
            full_dr.append(residual - full_r[-1])
        with torch.random.fork_rng(devices=[]):
            reference = directions(residual, full_r[-depth:], full_dz[-depth:],
                                   full_dr[-depth:], num_basis)
        actual = directions(residual, old_r, old_dz, old_dr, num_basis)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        full_r.append(residual)
        full_dz.append(actual[0] * 0.125)
        return actual

    def coefficients(*args):
        return np.array([0.125] + [0.0] * (width - 1))

    monkeypatch.setattr(qdeq, "_search_directions", observe)
    monkeypatch.setattr(qdeq, "_sample_coefficients", coefficients)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(18)
        qdeq._ising_fixed_point_solver(lambda z: 0.5 * z + 1, torch.zeros(2, 4),
                                       None, config, 10, 1e-8)
    assert len(retained) == 10
    assert retained[-1] <= min(3 * depth, width)
    if width == 1:
        assert max(retained) == 0

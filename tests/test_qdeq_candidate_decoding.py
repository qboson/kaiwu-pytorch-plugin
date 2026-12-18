"""Large spin pools should be scored blockwise in their original order."""
from types import SimpleNamespace

import numpy as np
import torch

from kaiwu.torch_plugin.quantum_ai import qdeq


def test_late_best_row_and_bounded_workspace(monkeypatch):
    config = qdeq.QDEQConfig(num_basis=2, coeff_bits=2, coeff_range=1)
    residual = torch.tensor([1., -1.], dtype=torch.double)
    rows = np.ones((4099, 10), dtype=np.int8)[:, ::2]
    rows[-1] = [1, 1, -1, -1, -1]
    mapped = rows[:, :-1] * rows[:, -1:]
    decoded = mapped.reshape(len(rows), 2, 2) @ np.array([1., 2.]) / 3
    expected = decoded[np.square(decoded + residual.numpy()).sum(axis=1).argmin()]
    blocks = []
    original = np.einsum

    def traced(formula, *args, **kwargs):
        if formula == "bi,ij,bj->b":
            blocks.append(len(args[0]))
        return original(formula, *args, **kwargs)

    monkeypatch.setattr(np, "einsum", traced)
    result = qdeq._sample_coefficients(
        torch.eye(2, dtype=torch.double), residual, residual.norm().item(),
        SimpleNamespace(solve=lambda _: rows), config,
    )
    np.testing.assert_allclose(result, expected)
    assert sum(blocks) == len(rows) and max(blocks) <= 1024
    assert result.base is None


def test_first_minimum_wins_across_blocks():
    config = qdeq.QDEQConfig(num_basis=1, coeff_bits=1, coeff_range=1)
    rows = np.ones((2049, 2), dtype=np.int8)
    rows[0, 0] = -1
    result = qdeq._sample_coefficients(
        torch.tensor([[1., 0.]], dtype=torch.double), torch.tensor([0., 1.], dtype=torch.double),
        1., SimpleNamespace(solve=lambda _: rows), config,
    )
    np.testing.assert_array_equal(result, [-1.])

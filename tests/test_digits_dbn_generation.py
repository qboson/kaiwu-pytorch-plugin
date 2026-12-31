"""Check DBN digit generation against known top states and lower conditionals."""

from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("stack, width", [([1], 2), ([2, 1], 3)])
def test_sample_uses_top_visible_coordinates(monkeypatch, stack, width):
    pytest.importorskip("sklearn")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example/dbn_digits"))
    from dbn_trainer import DBNPretrainer

    pretrainer = DBNPretrainer(hidden_layers_structure=stack)
    with pytest.raises(ValueError, match="Fit"):
        pretrainer.sample_visible()
    dbn = pretrainer._dbn
    dbn.create_rbm_layer(width).mark_as_trained()
    if len(stack) == 2:
        bottom = pretrainer.get_rbm_layer(0)
        with torch.no_grad():
            bottom.quadratic_coef.copy_(torch.tensor([[200., 0.], [0., 200.], [-200., -200.]]))
            bottom.linear_bias[:3].copy_(torch.tensor([-100., -100., 100.]))

    class Solver:
        def solve(self, matrix):
            assert matrix.shape == (4, 4)
            return np.array([[-1, 1, -1, 1], [1, -1, 1, 1]])

    expected = [[0, 1], [1, 0]] if len(stack) == 1 else [[0, 1, 0], [1, 0, 0]]
    np.testing.assert_array_equal(pretrainer.sample_visible(sampler=Solver()), expected)

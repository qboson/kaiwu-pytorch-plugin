"""Verify the shared BM sampler boundary and auxiliary-spin decoding."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


def test_decodes_a_single_vector_and_a_pool_in_either_gauge():
    model = RestrictedBoltzmannMachine(2, 1, device="cpu")
    positive = np.array([1, -1, 1, 1])
    expected = torch.tensor([[1., 0., 1.]])
    torch.testing.assert_close(model.sample(SimpleNamespace(solve=lambda _: positive)), expected)
    pool = np.stack((positive, -positive))
    torch.testing.assert_close(model.sample(SimpleNamespace(solve=lambda _: pool)), expected.repeat(2, 1))


@pytest.mark.parametrize(("solution", "error"), [
    (np.ones((0, 4)), "length 4"),
    (np.ones((1, 5)), "length 4"),
    (np.ones((1, 1, 4)), "length 4"),
    (np.array([[1., 0., 1., 1.]]), "only -1 and"),
    (np.array([[1., -1., 1., np.nan]]), "only -1 and"),
])
def test_rejects_invalid_solver_state_before_decoding(solution, error):
    model = RestrictedBoltzmannMachine(2, 1, device="cpu")
    with pytest.raises(RuntimeError, match=error):
        model.sample(SimpleNamespace(solve=lambda _: solution))

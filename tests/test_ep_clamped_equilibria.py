import itertools

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import EquilibriumPropagation


class AllSpinRows:
    def __init__(self):
        self.widths = []

    def solve(self, matrix):
        self.widths.append(len(matrix))
        return np.array(list(itertools.product((-1., 1.), repeat=len(matrix))))


def test_reduced_solves_match_brute_force_with_nudging_and_mixed_clamps():
    model = EquilibriumPropagation(layer_sizes=[2, 2, 2], output_penalty=0.8).double()
    inputs = torch.tensor([[1., 0.2], [-0.1, 0.7], [-1., 0.]], dtype=torch.float64)
    fixed = torch.tensor([[1, 0, -1, 0], [0, 0, 0, 0], [1, -1, 1, -1]])
    target = torch.ones_like(inputs)
    sampler = AllSpinRows()
    output = torch.cat(model.equilibrate(inputs, sampler, target, 0.4, fixed_spins=fixed), 1)
    assert sampler.widths == [3, 5]
    assert torch.equal(output[fixed != 0], fixed[fixed != 0].double())
    for i, row in enumerate(output):
        matrix = model.ising_matrix(inputs[i], target[i], 0.4)
        valid = np.array([s for s in itertools.product((-1., 1.), repeat=4)
                          if all(v == 0 or v == bit for v, bit in zip(fixed[i].tolist(), s))])
        spins = np.column_stack((valid, np.ones(len(valid))))
        best = np.einsum("bi,ij,bj->b", spins, matrix, spins).max()
        returned = np.append(row.numpy(), 1.)
        np.testing.assert_allclose(returned @ matrix @ returned, best)


@pytest.mark.parametrize("fixed", [torch.zeros(1, 4), torch.tensor([[2, 0]])])
def test_invalid_clamps_fail_before_solver(fixed):
    model = EquilibriumPropagation(layer_sizes=[1, 2])
    with pytest.raises(ValueError, match="fixed_spins"):
        model.equilibrate(torch.ones(1, 1), None, fixed_spins=fixed)


def test_empty_clamps_follow_the_shared_batch_path(monkeypatch):
    model = EquilibriumPropagation(layer_sizes=[1, 2])
    inputs = torch.tensor([[1.], [-1.]])
    original = model._batch_ising_components
    calls = []

    def record(*args):
        calls.append(args[0].shape)
        return original(*args)

    monkeypatch.setattr(model, "_batch_ising_components", record)
    reference = model.equilibrate(inputs, AllSpinRows())
    actual = model.equilibrate(inputs, AllSpinRows(), fixed_spins=torch.zeros(2, 2))
    torch.testing.assert_close(actual[0], reference[0])
    assert calls == [(2, 1), (2, 1)]

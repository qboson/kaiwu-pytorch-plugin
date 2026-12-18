"""Solver-side preprocessing must not redefine the EP objective."""
import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import EquilibriumPropagation


@pytest.mark.parametrize("reference", [-1, 1])
@pytest.mark.parametrize("beta", [0., 0.5])
def test_in_place_quantization_cannot_change_candidate_ranking(beta, reference):
    model = EquilibriumPropagation(layer_sizes=[1, 1])
    with torch.no_grad():
        model.layers[0].weight.zero_()
        model.layers[0].bias.fill_(0.125)
    inputs = torch.zeros(1, 1)
    target = -torch.ones_like(inputs)
    candidates = torch.tensor([[-1.], [1.]])
    energies = model.energy(inputs.expand(2, 1), [candidates])
    energies = energies + beta / 2 * (candidates - target).square().flatten()
    winner = candidates[energies.argmin()].item()

    class Solver:
        def __init__(self, quantize):
            self.quantize = quantize

        def solve(self, matrix):
            if self.quantize:
                np.rint(matrix, out=matrix)
                assert not matrix.any()
            return reference * np.array([[-winner, 1], [winner, 1]])

    for quantize in (False, True):
        state, = model.equilibrate(inputs, Solver(quantize), target, beta)
        assert state.item() == winner

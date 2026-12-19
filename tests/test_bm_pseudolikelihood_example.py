"""Check the conditional training example against the model Hamiltonian."""

from itertools import product
from pathlib import Path
import runpy

import torch


EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                             "example/bm_generation/fit_pseudolikelihood.py"))


def test_conditional_logits_are_single_bit_energy_differences():
    states = torch.tensor(list(product((0., 1.), repeat=2)), dtype=torch.float64)
    model = EXAMPLE["fit_observations"](states.repeat_interleave(torch.tensor([9, 1, 2, 8]), dim=0))
    logits = EXAMPLE["conditional_logits"](model, states)
    for node in range(2):
        off, on = states.clone(), states.clone()
        off[:, node], on[:, node] = 0, 1
        torch.testing.assert_close(logits[:, node], model(off) - model(on))
    assert model.quadratic_coef[0, 1] > 0


def test_fit_recovers_independent_bit_odds():
    observations = torch.tensor([[0], [1], [1], [1]])
    model = EXAMPLE["fit_observations"](observations)
    torch.testing.assert_close(model.linear_bias.sigmoid(), torch.tensor([0.75]).double(),
                               rtol=0, atol=1e-4)

import itertools

import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine


@pytest.mark.parametrize("neighbors", [[], [0], [0, 3]])
def test_elimination_preserves_all_marginal_weights(neighbors):
    weights = torch.zeros(4, 4, dtype=torch.float64)
    weights[0, 2] = 0.6
    for index in neighbors:
        weights[min(1, index), max(1, index)] = (index - 2) * 0.7
    model = BoltzmannMachine(4, weights, torch.tensor([0.4, -1.3, 0.5, 0.9]).double())
    smaller, offset = model.marginalize_node(1)
    states = torch.tensor(list(itertools.product((0., 1.), repeat=3))).double()
    energies = []
    for bit in (0., 1.):
        full = torch.cat((states[:, :1], torch.full_like(states[:, :1], bit), states[:, 1:]), 1)
        energies.append(model(full))
    torch.testing.assert_close(smaller(states) + offset, -torch.logsumexp(-torch.stack(energies), 0))
    with torch.no_grad():
        smaller.linear_bias.fill_(99)
    assert model.linear_bias[0] != 99


def test_three_neighbors_would_require_a_higher_order_interaction():
    model = BoltzmannMachine(4, torch.ones(4, 4))
    with pytest.raises(ValueError, match="at most two"):
        model.marginalize_node(0)

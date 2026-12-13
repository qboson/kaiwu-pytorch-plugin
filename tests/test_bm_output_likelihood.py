"""Score coupled output blocks against full-state energy enumeration."""
from itertools import product

import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine


@pytest.mark.parametrize("width", [1, 2, 4])
def test_joint_log_probability_and_parameter_gradients(width):
    weights = torch.arange(-8., 8.).reshape(4, 4) / 5
    model = BoltzmannMachine(4, weights, torch.tensor([-0.1, 0.2, -0.4, 0.8]),
                              device=torch.device("cpu")).double()
    rows = torch.tensor([[1, 0, 0, 1], [1, 1, 1, 0], [0, 0, 1, 1]])
    actual = model.conditional_log_prob(rows, width)
    expected = []
    for row in rows.double():
        choices = row.new_tensor(list(product([0, 1], repeat=width)))
        full = torch.cat((row[:-width].expand(len(choices), -1), choices), dim=1)
        expected.append(-model(row[None])[0] - torch.logsumexp(-model(full), 0))
    expected = torch.stack(expected)
    torch.testing.assert_close(actual, expected)
    params = tuple(model.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual.mean(), params),
                               torch.autograd.grad(expected.mean(), params))


def test_normalization_and_budget():
    model = BoltzmannMachine(3, torch.zeros(3, 3), torch.tensor([1e9, -2000., 500.]),
                              device=torch.device("cpu"))
    rows = torch.tensor([[1, a, b] for a, b in product([0, 1], repeat=2)])
    scores = model.conditional_log_prob(rows, 2)
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores.exp().sum(), torch.tensor(1.))
    with pytest.raises(ValueError, match="budget"):
        model.conditional_log_prob(rows, 2, max_outputs=1)
    with pytest.raises(ValueError, match="binary"):
        model.conditional_log_prob(rows + 0.5, 2)

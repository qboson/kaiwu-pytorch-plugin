"""Check a sparse RBM reduction against the complete joint distribution."""
import itertools

import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine as RBM


def log_weight(model, visible):
    hidden = list(itertools.product([0., 1.], repeat=model.num_hidden))
    states = model.linear_bias.new_tensor([visible + code for code in hidden])
    return torch.logsumexp(-model(states), dim=0)


@pytest.mark.parametrize("weights, expected", [
    ([[0., 1., -2., 1., 0.], [0., 0., 0., -1., 2.]], [3]),
    ([[0., 0.], [0., 0.]], []),
    ([[0.5, 1.], [1., 1e-24]], [0, 1]),
])
def test_log_weight_for_every_visible_state(weights, expected):
    width = len(weights[0])
    model = RBM(2, width, torch.tensor(weights, dtype=torch.double),
                torch.linspace(-1., 1., 2 + width, dtype=torch.double), device="cpu").eval()
    small, indices, offset = model.collapse_unary_hidden()
    assert indices.tolist() == expected
    assert not small.training and small.num_hidden == len(expected)
    for visible in itertools.product([0., 1.], repeat=2):
        torch.testing.assert_close(log_weight(small, visible) + offset, log_weight(model, visible))
    before = model.linear_bias.detach().clone()
    with torch.no_grad():
        small.linear_bias.add_(1)
    torch.testing.assert_close(model.linear_bias, before)


def test_large_positive_hidden_bias_still_folds_small_coupling():
    model = RBM(1, 1, torch.tensor([[0.25]]), torch.tensor([0., 1.e8]), device="cpu")
    small, _, _ = model.collapse_unary_hidden()
    assert small.visible_bias.item() == pytest.approx(0.25)

import itertools

import pytest
import torch

from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


@pytest.mark.parametrize("visible_gaussian", [True, False])
def test_collapsed_log_odds_match_numerical_gaussian_integration(visible_gaussian):
    sizes = (1, 2) if visible_gaussian else (2, 1)
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        *sizes, is_visible_gaussian=visible_gaussian, dtype=torch.float64,
        quadratic_coef=torch.tensor([[0.8, -1.2]]), linear_bias=torch.tensor([0.3, -0.4]),
    )
    with torch.no_grad():
        model.mu.fill_(0.7)
        model.log_var.fill_(-0.4)
    states = torch.tensor(list(itertools.product((0., 1.), repeat=2))).double()
    grid = torch.linspace(-12, 12, 2001, dtype=torch.float64)
    masses = {}
    for row in states:
        joint = torch.cat((grid[:, None], row.expand(len(grid), -1)), dim=1)
        masses[tuple(row.tolist())] = torch.trapezoid(torch.exp(-model(joint)), grid).log()
    logits = model.bernoulli_conditional_logits(states)
    for i, (a, b) in enumerate(states.tolist()):
        torch.testing.assert_close(logits[i, 0], masses[1., b] - masses[0., b])
        torch.testing.assert_close(logits[i, 1], masses[a, 1.] - masses[a, 0.])
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())

"""Independent score matching oracle using the joint Hamiltonian."""
import itertools

import pytest
import torch

from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine as GBRBM


def enumerated_loss(model, x):
    binary = x.new_tensor(list(itertools.product([0, 1], repeat=model.num_bernoulli)))
    joint = torch.cat([x.expand(len(binary), -1), binary], dim=1)
    log_density = torch.logsumexp(-model(joint), dim=0)
    score, = torch.autograd.grad(log_density, x, create_graph=True)
    trace = sum(torch.autograd.grad(s, x, create_graph=True)[0][i]
                for i, s in enumerate(score))
    return 0.5 * score.square().sum() + trace


@pytest.mark.parametrize("visible", [True, False])
def test_score_and_training_gradients(visible):
    model = GBRBM(2 if visible else 3, 3 if visible else 2, visible,
                  dtype=torch.float64, device=torch.device("cpu"),
                  quadratic_coef=torch.tensor([[0.3, -0.4, 0.6], [-0.7, 0.8, 0.2]]),
                  linear_bias=torch.tensor([0.1, -0.2, 0.3]))
    with torch.no_grad():
        model.mu.copy_(torch.tensor([0.2, -0.5]))
        model.log_var.copy_(torch.tensor([-0.5, 0.3]))
    batch = torch.tensor([[0.8, 0.1], [-0.6, 0.2]], dtype=torch.float64)
    actual = model.score_matching_loss(batch)
    expected = torch.stack([enumerated_loss(model, row.requires_grad_()) for row in batch])
    torch.testing.assert_close(actual, expected)
    params = tuple(model.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual.mean(), params),
                               torch.autograd.grad(expected.mean(), params))


def test_uncoupled_gaussian_and_feature_width():
    model = GBRBM(2, 1, device=torch.device("cpu"), quadratic_coef=torch.zeros(2, 1))
    with torch.no_grad():
        batch = model.mu + torch.tensor([[0., 0.], [3., 4.]])
        torch.testing.assert_close(model.score_matching_loss(batch), torch.tensor([-2., 10.5]))
    with pytest.raises(ValueError, match="width"):
        model.score_matching_loss(batch[:, :1])

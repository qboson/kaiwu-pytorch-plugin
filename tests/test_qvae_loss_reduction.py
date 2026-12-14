"""Nonuniform weighting must act before the positive energy is averaged."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine, QVAE
from kaiwu.torch_plugin.qvae_dist_util import MixtureGeneric


class FixedSampler:
    calls = 0

    def solve(self, matrix):
        self.calls += 1
        return np.array([[-1, -1, 1], [1, -1, 1]])


@pytest.mark.parametrize("kind", ["bernoulli", "mse"])
def test_weighting_matches_individual_observations(kind):
    config = SimpleNamespace(num_latent_units=2, loss_type=kind, dist_beta=1.,
                             kl_beta=0.4, weight_decay=0.03)
    bm = BoltzmannMachine(2, torch.tensor([[0., 1.2], [0., 0.]]),
                          torch.tensor([0.3, -0.4]), device=torch.device("cpu"))
    model = QVAE(2, None, config, encoder=torch.nn.Identity(), decoder=torch.nn.Identity(),
                 bm=bm, sampler=FixedSampler())
    x = torch.tensor([[0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([[1., -1.], [0., -2.], [0.2, 0.7]], requires_grad=True)
    q = torch.tensor([[0.1, 0.4], [2., -0.2], [-1., 0.2]], requires_grad=True)
    weights = torch.tensor([0.8, 0., 0.2])
    posterior = MixtureGeneric(q, 1.)
    with pytest.raises(ValueError, match="reduction"):
        model.loss(x, y, posterior, reduction="other")
    rows = model.loss(x, y, posterior, reduction="none")
    assert model.sampler.calls == 1
    for metric in (model.last_recon_loss, model.last_kl_loss):
        assert metric.ndim == 0 and not metric.requires_grad
    torch.testing.assert_close(rows.mean(), model.loss(x, y, posterior))
    expected = torch.stack([model.loss(x[i:i+1], y[i:i+1], MixtureGeneric(q[i:i+1], 1.))
                            for i in range(len(x))])
    torch.testing.assert_close(rows, expected)
    params = (q, y, *bm.parameters())
    actual = torch.autograd.grad(rows @ weights, params)
    torch.testing.assert_close(actual, torch.autograd.grad(expected @ weights, params))
    assert actual[0][1].count_nonzero() == 0

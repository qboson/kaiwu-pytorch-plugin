"""A reconstruction must have an independent logit for each target."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import BoltzmannMachine, QVAE


def make_model(loss_type):
    config = SimpleNamespace(num_latent_units=2, loss_type=loss_type, dist_beta=1.,
                             kl_beta=0.1, weight_decay=0.)
    return QVAE(3, None, config, encoder=nn.Linear(3, 2), decoder=nn.Linear(2, 3),
                bm=BoltzmannMachine(2, device=torch.device("cpu")), sampler=object())


@pytest.mark.parametrize("kind", ["mse", "bernoulli"])
@pytest.mark.parametrize("shape", [(2, 1), (1, 3)])
def test_bad_decoder_output_stops_before_kl(monkeypatch, kind, shape):
    model = make_model(kind)
    calls = []

    def kl(posterior):
        calls.append(posterior)
        return torch.zeros(2)

    monkeypatch.setattr(model, "_kl_dist_from", kl)
    x = torch.ones(2, 3)
    with pytest.raises(ValueError, match="recon_x must have shape"):
        model.loss(x, torch.zeros(shape), None)
    assert not calls
    good = torch.zeros_like(x, requires_grad=True)
    model.loss(x, good, None).backward()
    assert torch.isfinite(good.grad).all()
    assert len(calls) == 1

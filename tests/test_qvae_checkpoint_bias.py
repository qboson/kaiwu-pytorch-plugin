"""Component setup must not rewrite an independently restored decoder bias."""

from types import SimpleNamespace

import torch
from torch import nn

from kaiwu.torch_plugin import BoltzmannMachine, QVAE


def make_model(loss_type):
    config = SimpleNamespace(num_latent_units=2, loss_type=loss_type, dist_beta=1.,
                             kl_beta=0.1, weight_decay=0.)
    return QVAE(3, None, config, encoder=nn.Linear(3, 2), decoder=nn.Linear(2, 3),
                bm=BoltzmannMachine(2, device=torch.device("cpu")), sampler=object())


def test_setup_after_checkpoint_roundtrip(monkeypatch):
    original = make_model("bernoulli")
    original.set_dataset_mean(torch.tensor([0.1, 0.5, 0.8]))
    original.set_train_bias(0.25)
    restored = make_model("bernoulli").eval()
    restored.load_state_dict(original.state_dict())
    decoder = restored.decoder
    monkeypatch.setattr(restored, "posterior", lambda q, beta: (None, q))
    x = torch.ones(2, 3)
    before = restored(x)[0]
    restored.create_networks()
    assert restored.decoder is decoder
    torch.testing.assert_close(restored(x)[0], before)
    torch.testing.assert_close(restored._train_bias, original._train_bias)

    restored.decoder = None
    monkeypatch.setattr(restored, "_create_decoder", lambda: nn.Linear(2, 3))
    restored.create_networks()
    torch.testing.assert_close(restored._train_bias, torch.logit(original._dataset_mean))

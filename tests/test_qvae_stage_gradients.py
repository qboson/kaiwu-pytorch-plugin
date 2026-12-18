"""Two-stage QVAE optimizers should accumulate their own gradients only."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def load(path):
    file = Path(__file__).resolve().parents[1] / "example" / path
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TwoStageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Parameter(torch.tensor(2.0))
        self.frozen = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        self.bm = nn.Parameter(torch.tensor(3.0))

    def forward(self, x, batch=None):
        q = self.encoder * x
        return q * self.bm, None, q, None

    def loss(self, x, output, posterior):
        self.last_kl_loss = torch.tensor(0.0)
        self.last_recon_loss = output.detach().mean()
        return output.mean()

    def bm_loss(self, q, decay):
        return self.bm * q.detach().mean() * 2


@pytest.mark.parametrize("path", ["mnist", "cell", "single"])
def test_gradient_ownership(monkeypatch, path):
    model = TwoStageModel()
    observed = []
    model.bm.register_hook(lambda gradient: observed.append(gradient.item()))
    vae = torch.optim.SGD([{"params": [model.encoder]}, {"params": [model.frozen]}], lr=0.1)
    bm = torch.optim.SGD([model.bm], lr=0.1)
    loader = DataLoader(TensorDataset(torch.ones(2, 1), torch.zeros(2)), batch_size=2)
    if path == "cell":
        monkeypatch.setitem(sys.modules, "models", load("qvae_cell/models.py"))
        trainer = load("qvae_cell/trainer.py").Trainer(SimpleNamespace(bm_weight_decay=0), "cpu")
        trainer.run_epoch(model, loader, vae, bm)
    else:
        monkeypatch.setitem(sys.modules, "utils.logging", SimpleNamespace(get_logger=Mock()))
        monkeypatch.setitem(sys.modules, "utils.exception",
                            SimpleNamespace(ValueError=ValueError, TypeError=TypeError))
        tuner = load("qvae_mnist/trainer/model_tuner.py").ModelTuner(SimpleNamespace(type="QVAE"))
        tuner.register_model(model)
        tuner.register_dataLoaders(loader, loader)
        if path == "single":
            tuner.register_optimiser(torch.optim.SGD(model.parameters(), lr=0.1))
        else:
            tuner.register_two_optimisers(vae, bm)
        tuner.train(1)
    assert model.encoder.item() == pytest.approx(1.7)
    assert model.frozen.grad is None
    assert model.bm.item() == pytest.approx(2.8 if path == "single" else 2.6)
    assert observed == ([2.0] if path == "single" else [4.0])

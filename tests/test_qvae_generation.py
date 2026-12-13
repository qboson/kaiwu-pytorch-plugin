"""Regression coverage for MNIST QVAE generation output modes."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import types

import pytest
import torch
from torch import nn

_HELPERS_PATH = (
    Path(__file__).resolve().parents[1]
    / "example"
    / "qvae_mnist"
    / "utils"
    / "helpers.py"
)
@pytest.fixture
def helpers(monkeypatch):
    gif = types.ModuleType("gif")
    gif.frame = lambda function: function
    monkeypatch.setitem(sys.modules, "gif", gif)
    torchmetrics = types.ModuleType("torchmetrics")
    image = types.ModuleType("torchmetrics.image")
    fid = types.ModuleType("torchmetrics.image.fid")
    fid.FrechetInceptionDistance = object
    torchvision = types.ModuleType("torchvision")
    torchvision.transforms = SimpleNamespace(Resize=object)
    monkeypatch.setitem(sys.modules, "torchvision", torchvision)
    monkeypatch.setitem(sys.modules, "torchmetrics", torchmetrics)
    monkeypatch.setitem(sys.modules, "torchmetrics.image", image)
    monkeypatch.setitem(sys.modules, "torchmetrics.image.fid", fid)
    classical = types.ModuleType("kaiwu.classical")
    classical.SimulatedAnnealingOptimizer = object
    cim = types.ModuleType("kaiwu.cim")
    cim.CIMOptimizer = object
    cim.PrecisionReducer = object
    common = types.ModuleType("kaiwu.common")
    common.CheckpointManager = SimpleNamespace(save_dir=".")
    compat = types.ModuleType("kaiwu.torch_plugin._kaiwu_compat")
    compat.PrecisionReducer = object
    for name, dependency in (
        ("kaiwu.classical", classical),
        ("kaiwu.cim", cim),
        ("kaiwu.common", common),
        ("kaiwu.torch_plugin._kaiwu_compat", compat),
    ):
        monkeypatch.setitem(sys.modules, name, dependency)
    spec = importlib.util.spec_from_file_location("qvae_mnist_helpers", _HELPERS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FixedBoltzmannMachine:
    def sample(self, _sampler):
        return torch.zeros((2, 3))


class _FixedDecoder(nn.Module):
    def forward(self, zeta):
        return torch.tensor([[0.0, 1.0]], device=zeta.device).expand(zeta.shape[0], -1)


class _QVAE:
    def __init__(self, loss_type):
        self.config = SimpleNamespace(loss_type=loss_type)
        self.bm = _FixedBoltzmannMachine()
        self.decoder = _FixedDecoder()
        self.dist_beta = 1.0
        self._train_bias = torch.tensor([0.5, -0.5])

    def eval(self):
        return self


@pytest.mark.parametrize("generator", ["images", "samples"])
@pytest.mark.parametrize("loss_type", ["mse", "bernoulli"])
def test_generation_respects_qvae_reconstruction_mode(
    generator, loss_type, tmp_path, monkeypatch, helpers
):
    model = _QVAE(loss_type)
    monkeypatch.setattr(helpers, "init_qvae_sampler", lambda _model: object())
    monkeypatch.setattr(helpers, "tqdm", lambda values: values)
    monkeypatch.setattr(helpers, "plot_flattened_images_grid", lambda *args, **kwargs: None)

    if generator == "images":
        images, _ = helpers.generate_qvae_images(model, str(tmp_path), grid_size=1)
    else:
        images = helpers.generate_qvae_samples(
            model, dist_beta=1.0, n_images=2, batch_size=2
        )

    expected = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    if loss_type == "bernoulli":
        expected = torch.sigmoid(expected + model._train_bias)
    torch.testing.assert_close(images, expected)

"""The generation helpers should respect an explicitly selected sampler."""

from unittest.mock import Mock

import torch
from kaiwu.torch_plugin import RestrictedBoltzmannMachine

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest


@pytest.fixture
def helpers(monkeypatch):
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/helpers.py"
    spec = importlib.util.spec_from_file_location("mnist_helpers", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gif", SimpleNamespace(frame=lambda fn: fn))
    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torchmetrics.image.fid",
                        SimpleNamespace(FrechetInceptionDistance=None))
    spec.loader.exec_module(module)
    before = set(plt.get_fignums())
    try:
        yield module
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


@pytest.mark.parametrize("loss_type", ["bernoulli", "mse"])
def test_generation_can_share_one_optimizer(helpers, monkeypatch, tmp_path, loss_type):
    model = torch.nn.Module()
    model.bm = RestrictedBoltzmannMachine(1, 1, device=torch.device("cpu"))
    model.decoder = torch.nn.Linear(2, 784)
    model.dist_beta = 2.0
    model.config = SimpleNamespace(loss_type=loss_type)
    model._train_bias = torch.full((784,), 0.25)
    with torch.no_grad():
        model.decoder.weight.zero_()
        model.decoder.bias.fill_(0.5)
    model.sampler_type = "cim"
    sampler = Mock()
    sampler.solve.return_value = np.ones((4, 3))
    factory = Mock(return_value=sampler)
    monkeypatch.setattr(helpers, "init_qvae_sampler", factory)
    monkeypatch.setattr(helpers, "plot_flattened_images_grid", Mock())
    preview, _ = helpers.generate_qvae_images(model, tmp_path, grid_size=2, sampler=sampler)
    draws = helpers.generate_qvae_samples(model, 2., n_images=8, batch_size=4, sampler=sampler)
    assert preview.shape == (4, 784) and draws.shape == (8, 784)
    expected = torch.full((784,), 0.5)
    if loss_type == "bernoulli":
        expected = torch.sigmoid(expected + model._train_bias)
    torch.testing.assert_close(preview, expected.expand_as(preview))
    torch.testing.assert_close(draws, expected.expand_as(draws))
    assert sampler.solve.call_count == 3
    factory.assert_not_called()
    helpers.generate_qvae_images(model, tmp_path, grid_size=2)
    factory.assert_called_once_with(model)

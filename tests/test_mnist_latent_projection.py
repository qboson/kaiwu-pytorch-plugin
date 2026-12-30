"""Exercise the MNIST t-SNE helper with narrow latent representations."""

import importlib
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@pytest.mark.parametrize("width", [1, 2])
def test_mnist_tsne_projects_narrow_latents(width, monkeypatch, tmp_path):
    """Use enough observations for the default perplexity even at width one."""
    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn.manifold")
    pytest.importorskip("torchvision")
    pytest.importorskip("tqdm")
    root = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(plt, "show", lambda: None)
    # The plotting helper shares a module with animation and FID utilities.
    extras = {
        "gif": SimpleNamespace(frame=lambda fn: fn),
        "imageio": SimpleNamespace(),
        "torchmetrics.image.fid": SimpleNamespace(FrechetInceptionDistance=None),
    }
    with patch.dict(sys.modules, extras):
        for name in tuple(sys.modules):
            if name == "model" or name.startswith("model."):
                del sys.modules[name]
        mnist = importlib.import_module("model")
        project = runpy.run_path(str(root / "utils/helpers.py"))["t_SNE"]

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        config = mnist.Config(
            num_latent_units=width, bm_type="bm", encoder_hidden_nodes=[4], decoder_hidden_nodes=[4]
        )
        model = mnist.MnistQVAE(784, config.activation_fct, config).cpu()
        dataset = TensorDataset(torch.rand(32, 784), torch.arange(32) % 10)
        path = tmp_path / "projection.png"
        result, _, _ = project(DataLoader(dataset, batch_size=16), model, save_path=path, show=False)

    assert result.filter(regex="^dim_").shape == (32, width)
    assert np.isfinite(result[["x-tsne", "y-tsne"]].to_numpy()).all()
    assert path.stat().st_size > 0

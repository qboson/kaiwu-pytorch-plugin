"""Custom MNIST data can include flipped images and reversed row views."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


@pytest.fixture
def example(monkeypatch):
    """Import the trainer without plotting, downloading data or calling a sampler."""
    for name in ("pandas", "matplotlib", "seaborn", "tqdm"):
        pytest.importorskip(name)
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    monkeypatch.syspath_prepend(str(path))
    helpers = SimpleNamespace(plot_MNIST_output=None, t_SNE=None, create_tsne_animation=None)
    loader = SimpleNamespace(loadMNIST=None)
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name.split(".", 1)[0] in {"model", "trainer", "utils"}:
                del sys.modules[name]
        sys.modules.update({"utils.helpers": helpers, "utils.loadMNIST": loader})
        return importlib.import_module("trainer.trainer")


@pytest.mark.parametrize(
    "view",
    [
        lambda x, y: (x[:, :, ::-1], y),
        lambda x, y: (x[::-1], y[::-1]),
        lambda x, y: (x, y[::-1]),
        lambda x, y: (x[:1][::-1], y[:1]),
        lambda x, y: (x[::2], y[::2]),
    ],
    ids=["flip-pixels", "reverse-rows", "reverse-labels", "single-row", "positive-stride"],
)
@pytest.mark.parametrize("split", ["train", "test"])
def test_views_preserve_sample_and_pixel_order(example, tmp_path, split, view):
    rows = np.arange(20, dtype=np.float32).reshape(5, 2, 2) / 20
    labels = np.arange(5, dtype=np.int64)
    train = test = (rows, labels)
    if split == "train":
        train = view(rows, labels)
    else:
        test = view(rows, labels)
    trainer = example.Trainer(example.Config(output_dir=str(tmp_path), batch_size=2), train, test)
    train_loader, test_loader = trainer._setup_data()
    for loader, (x, y) in [(train_loader, train), (test_loader, test)]:
        images, targets = loader.dataset.tensors
        torch.testing.assert_close(images, torch.from_numpy(x.copy()))
        torch.testing.assert_close(targets, torch.from_numpy(y.copy()))
    expected_mean = torch.from_numpy(train[0].copy()).mean(0).flatten()
    torch.testing.assert_close(trainer.dataset_mean, expected_mean)

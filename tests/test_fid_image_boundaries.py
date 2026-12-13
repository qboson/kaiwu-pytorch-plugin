"""FID must neither fuse separate examples nor count channels as digits."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def preprocess(monkeypatch):
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/helpers.py"
    spec = importlib.util.spec_from_file_location("mnist_helpers", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gif", SimpleNamespace(frame=lambda fn: fn))
    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torchmetrics.image.fid",
                        SimpleNamespace(FrechetInceptionDistance=None))
    spec.loader.exec_module(module)
    return module.FIDImagePreprocessor(target_size=(14, 14))


@pytest.mark.parametrize("shape", [(2, 392), (2, 3, 28, 28), (2, 14, 56)])
def test_malformed_rows(preprocess, shape):
    with pytest.raises(ValueError, match="28x28"):
        preprocess(torch.zeros(shape))


def test_valid_layouts(preprocess):
    images = torch.stack([torch.zeros(28, 28), torch.ones(28, 28)])
    expected = torch.tensor([0.0, 1.0]).reshape(2, 1, 1, 1).expand(2, 3, 14, 14)
    for layout in (images, images.flatten(1), images.unsqueeze(1)):
        torch.testing.assert_close(preprocess(layout), expected)
    torch.testing.assert_close(preprocess(images[1]), expected[1:])
    torch.testing.assert_close(preprocess(images[1].flatten()), expected[1:])

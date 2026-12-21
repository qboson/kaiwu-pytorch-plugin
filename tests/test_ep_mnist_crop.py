"""Regression tests for bounding-box cropping in example/ep_mnist/train_mnist.py."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest
import torch


def _load_entry(monkeypatch):
    """Load train_mnist without requiring torchvision to be installed."""
    if "torchvision" not in sys.modules:
        try:
            import torchvision  # noqa: F401
        except ImportError:
            tv = ModuleType("torchvision")
            tv_datasets = ModuleType("torchvision.datasets")
            tv_datasets.MNIST = object
            tv.datasets = tv_datasets
            monkeypatch.setitem(sys.modules, "torchvision", tv)
            monkeypatch.setitem(sys.modules, "torchvision.datasets", tv_datasets)

    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_mnist_crop_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_crop_images_single_pixel_zero_padding_does_not_crash(monkeypatch):
    """A 1x1 foreground pixel with padding=0 must resize cleanly instead of empty crop."""
    entry = _load_entry(monkeypatch)
    img = torch.zeros((1, 28, 28), dtype=torch.uint8)
    img[0, 10, 10] = 255

    cropped = entry._crop_images(img, padding=0)
    assert cropped.shape == (1, 784)
    np.testing.assert_allclose(cropped, np.ones((1, 784), dtype=np.float32), atol=1e-6)


def test_crop_images_preserves_even_two_row_bounding_box_without_clipping(monkeypatch):
    """Distinct intensities on the bottom row of a 2x2 box must not be clipped off."""
    entry = _load_entry(monkeypatch)
    img = torch.zeros((1, 28, 28), dtype=torch.uint8)
    # Row 10 has intensity 255, row 11 has intensity 51 (~0.2).
    # Old (y_min + y_max) // 2 +/- (size // 2) sliced rows 9:11, dropping row 11.
    img[0, 10, 10:12] = 255
    img[0, 11, 10:12] = 51

    cropped = entry._crop_images(img, padding=0).reshape(28, 28)
    # Top row must reflect intensity 1.0, bottom row must reflect intensity 0.2 (not 1.0).
    assert cropped[0].mean() == pytest.approx(1.0, abs=1e-4)
    assert cropped[-1].mean() == pytest.approx(51.0 / 255.0, abs=1e-4)


def test_crop_images_preserves_aspect_ratio_and_centering_near_border(monkeypatch):
    """A vertical stroke near the image border must match the same stroke centered."""
    entry = _load_entry(monkeypatch)
    centered = torch.zeros((1, 28, 28), dtype=torch.uint8)
    centered[0, 2:26, 14] = 255

    border = torch.zeros((1, 28, 28), dtype=torch.uint8)
    border[0, 2:26, 27] = 255

    out_centered = entry._crop_images(centered, padding=2)
    out_border = entry._crop_images(border, padding=2)
    np.testing.assert_allclose(out_border, out_centered, atol=1e-6)


def test_crop_images_empty_and_negative_padding(monkeypatch):
    """Empty images remain zero and negative padding raises ValueError."""
    entry = _load_entry(monkeypatch)
    empty = torch.zeros((1, 28, 28), dtype=torch.uint8)
    out = entry._crop_images(empty, padding=2)
    assert out.shape == (1, 784)
    assert np.all(out == 0.0)

    with pytest.raises(ValueError, match="nonnegative"):
        entry._crop_images(empty, padding=-1)

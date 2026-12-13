"""EP MNIST must select byte images before allocating normalized matrices."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch


@pytest.fixture
def entry(monkeypatch):
    """Load the real data path without requiring the unrelated Kaiwu solver SDK."""
    pytest.importorskip("torchvision", reason="install example/ep_mnist/requirements.txt")
    classical = ModuleType("kaiwu.classical")
    classical.SimulatedAnnealingOptimizer = Mock()
    plugin = ModuleType("kaiwu.torch_plugin")
    plugin.EPConv2d = plugin.EPLinear = plugin.EquilibriumPropagation = Mock()
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_mnist_subsets", path)
    module = importlib.util.module_from_spec(spec)
    # Restore all shared import state before running the test. NumPy, PyTorch,
    # torchvision and the example's loader functions remain real.
    with patch.dict(sys.modules, {"kaiwu.classical": classical, "kaiwu.torch_plugin": plugin}):
        spec.loader.exec_module(module)

    loaded = []

    class SyntheticMNIST:
        def __init__(self, _path, train, download):
            assert download
            loaded.append(train)
            offset = 0 if train else 17
            self.data = ((torch.arange(8 * 784) + offset) % 256).to(torch.uint8).reshape(8, 28, 28)
            self.targets = torch.arange(8) + (0 if train else 2)

        def __len__(self):
            return len(self.targets)

    monkeypatch.setattr(module, "MNIST", SyntheticMNIST)
    converted = []
    original_numpy = torch.Tensor.numpy

    class TrackedImages(np.ndarray):
        def astype(self, dtype, *args, **kwargs):
            if np.dtype(dtype) == np.dtype(np.float32):
                converted.append(len(self))
            return super().astype(dtype, *args, **kwargs)

    def tracked_numpy(tensor, *args, **kwargs):
        array = original_numpy(tensor, *args, **kwargs)
        return array.view(TrackedImages) if tensor.dtype == torch.uint8 else array

    monkeypatch.setattr(torch.Tensor, "numpy", tracked_numpy)
    return module, loaded, converted


def assert_dataset(dataset, indices, train=True):
    """Compare with the original full-conversion semantics at the selected rows."""
    offset = 0 if train else 17
    images = ((np.arange(8 * 784) + offset) % 256).astype(np.float32).reshape(8, 784) / 255.0
    labels = np.arange(8) + (0 if train else 2)
    features, targets = dataset.tensors
    assert features.dtype == torch.float32
    assert targets.dtype == torch.int64
    assert features.shape == (len(indices), 784)
    np.testing.assert_array_equal(features.numpy(), images[indices])
    np.testing.assert_array_equal(targets.numpy(), labels[indices])


@pytest.mark.parametrize("include_test", [True, False])
@pytest.mark.parametrize("limit_train,limit_eval", [
    (2, 1), (None, None), (20, 20), (1, None), (None, 1),
])
def test_loaders_normalize_only_selected_images(entry, include_test, limit_train, limit_eval):
    """Preserve split order, values and labels for limited and unlimited runs."""
    module, loaded, converted = entry
    config = argparse.Namespace(n_val=3, split_seed=7, limit_train=limit_train,
                                limit_eval=limit_eval, batch_size=2)
    train, val, test = module._loaders(config, "unused", include_test)
    order = np.random.default_rng(config.split_seed).permutation(8)
    fit = order[3:][:limit_train]
    held_out = order[:3][:limit_eval]
    test_indices = np.arange(8)[:limit_eval]
    expected_counts = [len(fit), len(held_out)]
    if include_test:
        expected_counts.append(len(test_indices))
    assert converted == expected_counts
    assert loaded == ([True, False] if include_test else [True])
    assert_dataset(train.dataset, fit)
    assert_dataset(val.dataset, held_out)
    assert set(fit).isdisjoint(held_out)
    if include_test:
        assert_dataset(test.dataset, test_indices, train=False)
    else:
        assert test is None


def test_checkpoint_evaluation_uses_saved_limits_before_normalization(entry, monkeypatch, tmp_path):
    """Saved small limits must bound conversions despite conflicting CLI limits."""
    module, loaded, converted = entry
    checkpoint = {
        "config": {"n_val": 3, "split_seed": 7, "limit_train": 2, "limit_eval": 1,
                   "batch_size": 2, "validation_only": False},
        "state_dict": {}, "eval_sampler": {}, "epoch": 1,
    }
    args = argparse.Namespace(device="cpu", data_dir="unused", validation_only=False,
                              limit_train=8, limit_eval=8, evaluate="checkpoint.pt")
    model = Mock()
    parameter = torch.nn.Parameter(torch.zeros(1))
    model.parameters.side_effect = lambda: iter([parameter])
    monkeypatch.setattr(module, "_build_model", lambda config: model)
    sizes = []

    def accuracy(_model, _settings, loader):
        sizes.append(len(loader.dataset))
        return 1.0

    monkeypatch.setattr(module, "_accuracy", accuracy)
    module._evaluate(args, checkpoint, tmp_path)
    assert converted == [2, 1, 1]
    assert loaded == [True, False]
    assert sizes == [2, 1, 1]
    model.load_state_dict.assert_called_once_with(checkpoint["state_dict"])
    result = json.loads((tmp_path / "evaluation.json").read_text())
    assert result["epoch"] == 1
    assert result["train_accuracy"] == result["val_accuracy"] == result["test_accuracy"] == 1.0

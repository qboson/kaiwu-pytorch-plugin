"""Flattening must snapshot batches before the next collate call."""
import importlib.util
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader


@pytest.fixture
def flatten(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/run_pipeline.py"
    for name in ("model", "downstream", "utils.loadMNIST"):
        monkeypatch.setitem(sys.modules, name, Mock())
    spec = importlib.util.spec_from_file_location("mnist_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.flatten_dataloader


@pytest.mark.parametrize("drop", [True, False])
def test_reusable_collation_buffers(flatten, drop):
    x = torch.empty(2, 2)
    y = torch.empty(2, dtype=torch.long)

    def collate(rows):
        n = len(rows)
        y[:n] = torch.tensor(rows)
        x[:n] = y[:n, None]
        return x[:n], y[:n]

    loader = DataLoader(range(5), batch_size=2, collate_fn=collate, drop_last=drop)
    features, labels = flatten(loader)
    expected = np.arange(4 if drop else 5)
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(features, np.column_stack([expected, expected]))


def test_transposed_unsized_stream(flatten):
    x = torch.arange(18.).reshape(3, 2, 3).transpose(1, 2)
    batches = iter([(x[:2], torch.tensor([2, 0])), (x[2:], torch.tensor([1]))])
    features, labels = flatten(batches)
    np.testing.assert_array_equal(features, x.numpy().reshape(3, 6))
    np.testing.assert_array_equal(labels, [2, 0, 1])

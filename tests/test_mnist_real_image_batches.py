"""Collect the observed MNIST images even when a loader reuses storage."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader


@pytest.mark.parametrize("requested, expected_rows, batches", [(3, 3, 2), (9, 6, 3)])
def test_real_images_survive_reused_collate_storage(monkeypatch, requested, expected_rows, batches):
    """Keep earlier observations and stop as soon as the prefix is complete."""
    # Collection needs neither animation encoders nor an Inception model.
    monkeypatch.setitem(sys.modules, "gif", SimpleNamespace(frame=lambda fn: fn))
    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace())
    fid = SimpleNamespace(FrechetInceptionDistance=None)
    monkeypatch.setitem(sys.modules, "torchmetrics.image.fid", fid)
    helpers = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/helpers.py"
    collect = runpy.run_path(str(helpers))["get_real_images"]

    buffer = torch.empty(2, 1, 28, 28)
    calls = []

    def collate(indices):
        calls.append(indices)
        buffer.copy_(torch.tensor(indices).view(-1, 1, 1, 1))
        return buffer, torch.tensor(indices)

    loader = DataLoader(range(6), batch_size=2, collate_fn=collate, generator=torch.Generator())
    actual = collect(loader, n_images=requested)
    assert len(calls) == batches
    expected = torch.arange(expected_rows, dtype=buffer.dtype).view(-1, 1, 1, 1)
    torch.testing.assert_close(actual, expected.expand(-1, 1, 28, 28), rtol=0, atol=0)

"""Train and validation loaders preserve whole AnnData observation groups."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def trainer(monkeypatch):
    pytest.importorskip("pandas", exc_type=ImportError)
    pytest.importorskip("sklearn", exc_type=ImportError)
    folder = Path(__file__).resolve().parents[1] / "example" / "qvae_cell"
    monkeypatch.syspath_prepend(str(folder))
    names = ("models", "trainer")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("trainer")
    args = SimpleNamespace(seed=9, val_percentage=0.5, batch_size=4, loss_type="mse")
    yield module.Trainer(args, "cpu")
    for name in names:
        sys.modules.pop(name, None)


def test_grouped_split_is_reproducible_and_preserves_batch_alignment(trainer):
    groups = np.repeat(["a", "b", "c", "d"], [5, 3, 4, 2])
    rows = np.arange(len(groups), dtype=np.float32)
    samples, batch_indices = rows[:, None], rows.astype(int) % 3
    first = trainer.make_loaders(samples, batch_indices, validation_groups=groups)
    second = trainer.make_loaders(samples, batch_indices, validation_groups=groups)
    indices = [loader.dataset.tensors[0][:, 0].numpy().astype(int) for loader in first]
    train, val, full = indices
    assert set(groups[train]).isdisjoint(groups[val])
    assert len(set(groups[val])) == 2
    np.testing.assert_array_equal(np.sort(np.r_[train, val]), full)
    for idx, actual, repeated in zip(indices, first, second):
        np.testing.assert_array_equal(actual.dataset.tensors[1], batch_indices[idx])
        np.testing.assert_array_equal(actual.dataset.tensors[0], repeated.dataset.tensors[0])


@pytest.mark.parametrize("groups", [["a", "b"], ["a", None, "b"]])
def test_grouped_split_requires_one_valid_group_per_observation(trainer, groups):
    with pytest.raises(ValueError, match="nonmissing"):
        trainer.make_loaders(np.zeros((3, 2)), np.zeros(3), validation_groups=groups)

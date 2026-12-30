"""Fine-tuning preserves observations across NumPy storage layouts."""

import importlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("layout", ["reversed", "swapped"])
def test_fit_matches_native_copy(layout, monkeypatch):
    """Equivalent feature matrices must yield the same supervised update."""
    for package in ("sklearn", "scipy", "matplotlib", "seaborn"):
        pytest.importorskip(package)
    root = Path(__file__).resolve().parents[1] / "example/dbn_digits"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with patch.dict(sys.modules):
        sys.modules.pop("dbn_trainer", None)
        sys.modules.pop("supervised_dbn_digits", None)
        digits = importlib.import_module("supervised_dbn_digits")

    features = np.arange(24, dtype=np.float32).reshape(6, 4) / 24
    labels = np.array([0, 1, 1, 0, 1, 0])
    if layout == "reversed":
        features = features[::-1, ::-1]
        labels = labels[::-1]
    else:
        features = features.astype(features.dtype.newbyteorder("S"))
    native = features.astype(np.float32, order="C", copy=True)

    def train(rows):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            model = digits.SupervisedDBNClassification(
                hidden_layers_structure=[3], n_iter_backprop=1, batch_size=2, verbose=False
            )
            model.unsupervised_dbn._dbn.create_rbm_layer(4).mark_as_trained()
            model.fit(rows, labels, pre_train=False)
            return model.fine_tune_network.state_dict()

    expected = train(native)
    torch.testing.assert_close(train(features), expected, rtol=0, atol=0)

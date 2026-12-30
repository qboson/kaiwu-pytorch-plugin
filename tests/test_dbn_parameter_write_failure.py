"""A failed parameter dump must not mix files from successive DBN runs."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def example(monkeypatch):
    """Load the digits example without starting a solver."""
    for name in ("sklearn", "scipy", "matplotlib", "seaborn"):
        pytest.importorskip(name)
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/supervised_dbn_digits.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("supervised_digits", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(example, fine_tuning):
    from types import SimpleNamespace

    model = example.SupervisedDBNClassification(fine_tuning=fine_tuning, verbose=False)
    rbm = SimpleNamespace(
        quadratic_coef=torch.ones(2, 2), linear_bias=torch.arange(4.0), num_visible=2,
    )
    model.unsupervised_dbn = SimpleNamespace(_n_layers=1, get_rbm_layer=lambda index: rbm)
    if fine_tuning:
        model.fine_tune_network = torch.nn.Sequential(torch.nn.Linear(2, 2))
    else:
        model.classifier = {"version": 1}
    return model, rbm


def _snapshot(directory):
    return {file.name: file.read_bytes() for file in directory.iterdir()}


@pytest.mark.parametrize("fine_tuning", [True, False])
def test_failed_export_retains_every_previous_file(example, tmp_path, monkeypatch, fine_tuning):
    import joblib

    monkeypatch.chdir(tmp_path)
    model, rbm = _model(example, fine_tuning)
    model.save_parameters("digits")
    directory = tmp_path / "data"
    original = _snapshot(directory)
    rbm.quadratic_coef.fill_(7)

    def fail_after_writing(*args):
        from pathlib import Path
        path = args[0] if fine_tuning else args[1]
        if fine_tuning and "finetune" not in str(path):
            return save(*args)
        Path(path).write_bytes(b"incomplete")
        raise OSError("interrupted")

    save = np.save
    with monkeypatch.context() as patch:
        if fine_tuning:
            patch.setattr(np, "save", fail_after_writing)
        else:
            patch.setattr(joblib, "dump", fail_after_writing)
        with pytest.raises(OSError, match="interrupted"):
            model.save_parameters("digits")
    assert _snapshot(directory) == original

    model.save_parameters("digits")
    np.testing.assert_array_equal(np.load(directory / "digits_pretrain_layer0_weights.npy"), 7)
    assert _snapshot(directory).keys() == original.keys()

"""CPU regression tests for the DBN example's NumPy parameter exports."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("sklearn")
pytest.importorskip("seaborn")


@pytest.mark.parametrize(
    "dtype, numpy_dtype",
    [
        (torch.bfloat16, np.float32),
        (torch.float16, np.float16),
        (torch.float32, np.float32),
        (torch.float64, np.float64),
    ],
)
def test_export_parameters_preserves_values(tmp_path, monkeypatch, dtype, numpy_dtype):
    """Export both kinds of layers without training or changing model precision."""
    folder = Path(__file__).resolve().parents[1] / "example/dbn_digits"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location(
        "digits_export", folder / "supervised_dbn_digits.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(tmp_path)

    model = module.SupervisedDBNClassification.__new__(module.SupervisedDBNClassification)
    rbm = SimpleNamespace(
        num_visible=2,
        quadratic_coef=torch.tensor(
            [[1.25, -0.5], [0.125, 3.5]], dtype=dtype, requires_grad=True
        ),
        linear_bias=torch.tensor(
            [10.0, 20.0, -1.5, 0.75], dtype=dtype, requires_grad=True
        ),
    )
    model.unsupervised_dbn = SimpleNamespace(_n_layers=1, get_rbm_layer=lambda index: rbm)
    model.fine_tuning = True
    with torch.random.fork_rng(devices=[]):
        layer = torch.nn.Linear(2, 3, dtype=dtype)
    model.fine_tune_network = torch.nn.Sequential(layer)

    model.save_parameters("digits")

    expected = {
        "pretrain_layer0_weights": rbm.quadratic_coef,
        "pretrain_layer0_bias": rbm.linear_bias[2:],
        "finetune_layer0_weights": layer.weight,
        "finetune_layer0_bias": layer.bias,
    }
    for name, parameter in expected.items():
        actual = np.load(tmp_path / "data" / f"digits_{name}.npy")
        assert parameter.dtype == dtype
        assert actual.dtype == numpy_dtype
        np.testing.assert_array_equal(actual, parameter.detach().double().numpy())

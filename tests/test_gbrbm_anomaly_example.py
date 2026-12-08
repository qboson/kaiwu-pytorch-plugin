"""Unit tests for the GBRBM continuous-feature anomaly detection example."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = (
    PROJECT_ROOT / "example" / "gbrbm_anomaly_detection" / "gbrbm_anomaly.py"
)


def _load_example_module():
    spec = importlib.util.spec_from_file_location(
        "gbrbm_anomaly_example",
        EXAMPLE_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_load_anomaly_dataset_shapes_and_standardization():
    """Training set should be standardized normal data; test set has both classes."""
    mod = _load_example_module()
    x_train, x_test, y_test = mod.load_anomaly_dataset(
        test_normal_ratio=0.25,
        seed=42,
    )

    assert x_train.ndim == 2
    assert x_test.shape[1] == x_train.shape[1]
    assert np.allclose(x_train.mean(axis=0), 0.0, atol=1e-5)
    assert set(np.unique(y_test).tolist()) == {0, 1}


def test_train_and_evaluate_gibbs_achieves_strong_auc():
    """GBRBM trained on normal samples should separate anomalies well."""
    mod = _load_example_module()
    x_train, x_test, y_test = mod.load_anomaly_dataset(seed=42)
    config = mod.ExperimentConfig(
        num_hidden=12,
        epochs=15,
        batch_size=32,
        learning_rate=5e-3,
        sampler_type="gibbs",
        gibbs_steps=3,
        gibbs_burnin=1,
        seed=42,
        save_plot=False,
    )

    model, history = mod.train_gbrbm(x_train, config)
    metrics, scores = mod.evaluate_anomaly_detection(model, x_test, y_test)

    assert len(history["epoch"]) == 15
    assert np.all(np.isfinite(scores["marginal_energy"]))
    assert np.all(np.isfinite(scores["recon_mse"]))
    assert metrics["energy_roc_auc"] > 0.85
    assert metrics["recon_roc_auc"] > 0.85


def test_plot_results_creates_png(tmp_path: Path):
    """Plotting helper should write a non-empty PNG file."""
    mod = _load_example_module()
    history = {"epoch": [1, 2], "objective": [1.0, 0.5], "recon_mse": [1.0, 0.6]}
    scores = {
        "marginal_energy": np.array([1.0, 1.2, 5.0, 6.0], dtype=np.float32),
        "recon_mse": np.array([0.2, 0.3, 1.5, 1.8], dtype=np.float32),
    }
    y_test = np.array([0, 0, 1, 1], dtype=np.int64)
    metrics = {
        "energy_roc_auc": 1.0,
        "energy_pr_auc": 1.0,
        "recon_roc_auc": 1.0,
        "recon_pr_auc": 1.0,
    }

    out_path = tmp_path / "result.png"
    saved = mod.plot_results(history, scores, y_test, metrics, out_path)
    assert saved.exists()
    assert saved.stat().st_size > 0


def test_build_sampler_rejects_invalid_mode():
    """Invalid sampler names should raise ValueError."""
    mod = _load_example_module()
    with pytest.raises(ValueError, match="Unsupported sampler_type"):
        mod.build_sampler("unknown_backend")
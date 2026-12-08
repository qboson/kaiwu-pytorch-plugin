"""Unit tests for the offline pure-CPU MAIFS sparse regression example.

Verifies deterministic synthetic dataset generation, input validation, exact
ground-truth feature support recovery under ``cardinality_k=3``, MSE reduction,
and strict reproducibility under fixed seeds.
"""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest
import torch


def _load_example_module() -> ModuleType:
    """Load ``example/maifs_sparse_regression/run_sparse_regression.py`` via importlib."""
    repo_root = Path(__file__).resolve().parent.parent
    script_path = (
        repo_root / "example" / "maifs_sparse_regression" / "run_sparse_regression.py"
    )
    spec = importlib.util.spec_from_file_location(
        "run_sparse_regression_example",
        script_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_sparse_regression_dataset_shapes_and_validation() -> None:
    """Dataset builder returns deterministic tensors and validates arguments."""
    mod = _load_example_module()
    feat_a, target_a = mod.build_sparse_regression_dataset(
        num_samples=32,
        num_features=12,
        noise_std=0.05,
        seed=9,
    )
    feat_b, target_b = mod.build_sparse_regression_dataset(
        num_samples=32,
        num_features=12,
        noise_std=0.05,
        seed=9,
    )
    feat_c, _ = mod.build_sparse_regression_dataset(
        num_samples=32,
        num_features=12,
        noise_std=0.05,
        seed=10,
    )

    assert feat_a.shape == (32, 12)
    assert target_a.shape == (32, 1)
    assert feat_a.device.type == "cpu"
    assert target_a.device.type == "cpu"
    assert torch.equal(feat_a, feat_b)
    assert torch.equal(target_a, target_b)
    assert not torch.equal(feat_a, feat_c)

    with pytest.raises(ValueError, match="num_samples"):
        mod.build_sparse_regression_dataset(num_samples=0)
    with pytest.raises(ValueError, match="num_features"):
        mod.build_sparse_regression_dataset(num_features=8)
    with pytest.raises(ValueError, match="noise_std"):
        mod.build_sparse_regression_dataset(noise_std=-0.1)


def test_sparse_regression_recovers_support_and_is_reproducible() -> None:
    """Example recovers true support [1, 4, 8], lowers MSE, and is reproducible."""
    mod = _load_example_module()
    summary_a = mod.run_sparse_feature_selection(seed=42)
    summary_b = mod.run_sparse_feature_selection(seed=42)

    assert summary_a.selected_indices == [1, 4, 8]
    assert summary_a.true_indices == [1, 4, 8]
    assert summary_a.exact_match is True
    assert summary_a.final_mse < 0.05
    assert summary_a.final_mse < summary_a.initial_mse * 0.01

    assert summary_b.selected_indices == summary_a.selected_indices
    assert np.isclose(summary_b.initial_mse, summary_a.initial_mse)
    assert np.isclose(summary_b.final_mse, summary_a.final_mse)

    with pytest.raises(ValueError, match="train_epochs"):
        mod.run_sparse_feature_selection(train_epochs=0)
    with pytest.raises(ValueError, match="mask_update_epochs"):
        mod.run_sparse_feature_selection(mask_update_epochs=0)
    with pytest.raises(ValueError, match="batch_size"):
        mod.run_sparse_feature_selection(batch_size=0)
    with pytest.raises(ValueError, match="learning_rate"):
        mod.run_sparse_feature_selection(learning_rate=0.0)

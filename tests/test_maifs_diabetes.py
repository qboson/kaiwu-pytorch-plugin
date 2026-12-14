# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for the MAIFS Diabetes feature-selection example."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest
import torch


def _load_diabetes_module() -> ModuleType:
    """Load ``example/maifs_diabetes/train_diabetes.py`` without mutating ``sys.path``."""
    pytest.importorskip(
        "sklearn.datasets",
        reason="install example/maifs_diabetes/requirements.txt",
    )
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "example" / "maifs_diabetes" / "train_diabetes.py"
    spec = importlib.util.spec_from_file_location("maifs_diabetes_example", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    before_path = list(sys.path)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert sys.path == before_path, "importing the example must not mutate sys.path"
    return module


def test_diabetes_splits_are_deterministic_and_leakage_free() -> None:
    """Verify split shapes, determinism, and strictly train-only standardization."""
    mod = _load_diabetes_module()
    splits_a = mod.load_diabetes_splits(test_size=0.2, val_size=0.2, split_seed=42)
    splits_b = mod.load_diabetes_splits(test_size=0.2, val_size=0.2, split_seed=42)
    splits_c = mod.load_diabetes_splits(test_size=0.2, val_size=0.2, split_seed=7)

    assert splits_a.feature_names == (
        "age",
        "sex",
        "bmi",
        "bp",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "s6",
    )
    assert splits_a.train_x.shape == (282, 10)
    assert splits_a.train_y_norm.shape == (282, 1)
    assert splits_a.val_x.shape == (71, 10)
    assert splits_a.test_x.shape == (89, 10)
    assert splits_a.train_x.device.type == "cpu"

    assert torch.equal(splits_a.train_x, splits_b.train_x)
    assert torch.equal(splits_a.val_x, splits_b.val_x)
    assert torch.equal(splits_a.test_x, splits_b.test_x)
    assert not torch.equal(splits_a.train_x, splits_c.train_x)

    # StandardScaler and target normalization must be fit strictly on train.
    train_mean = splits_a.train_x.mean(dim=0).numpy()
    train_std = splits_a.train_x.std(dim=0, unbiased=False).numpy()
    val_mean = splits_a.val_x.mean(dim=0).numpy()
    np.testing.assert_allclose(train_mean, 0.0, atol=1e-5)
    np.testing.assert_allclose(train_std, 1.0, atol=1e-5)
    assert float(np.max(np.abs(val_mean))) > 0.05

    assert splits_a.target_mean == pytest.approx(float(np.mean(splits_a.train_y_raw)))
    assert splits_a.target_std == pytest.approx(float(np.std(splits_a.train_y_raw)))
    np.testing.assert_allclose(float(splits_a.train_y_norm.mean()), 0.0, atol=1e-5)
    np.testing.assert_allclose(
        float(splits_a.train_y_norm.std(unbiased=False)), 1.0, atol=1e-5
    )


@pytest.mark.parametrize("cardinality_k", [3, 4])
def test_maifs_enforces_cardinality_and_selects_clinical_features(
    cardinality_k: int,
) -> None:
    """FeatureSelectionWrapper enforces exact cardinality_k and recovers key predictors."""
    mod = _load_diabetes_module()
    cfg = mod.DiabetesConfig(
        cardinality_k=cardinality_k,
        epochs=60,
        mask_update_epochs=20,
        finetune_epochs=10,
        seed=42,
    )
    summary = mod.run_diabetes_feature_selection(cfg)
    maifs = summary["maifs_selected"]
    baseline = summary["baseline_full_features"]

    assert maifs["num_selected"] == cardinality_k
    assert len(maifs["selected_indices"]) == cardinality_k
    assert len(maifs["selected_features"]) == cardinality_k
    assert len(set(maifs["selected_indices"])) == cardinality_k
    assert set(maifs["selected_features"]).issubset(set(summary["feature_names"]))
    assert {"bmi", "bp", "s5"}.issubset(set(maifs["selected_features"]))

    assert baseline["metrics"]["val"]["r2"] > 0.30
    assert baseline["metrics"]["test"]["r2"] > 0.30
    assert maifs["metrics"]["val"]["r2"] > 0.30
    assert maifs["metrics"]["test"]["r2"] > 0.30
    assert maifs["metrics"]["test"]["mse"] < 4000.0


def test_short_epoch_run_still_triggers_mask_update_and_is_reproducible() -> None:
    """Short runs with epochs < mask_update_epochs still select exact k deterministically."""
    mod = _load_diabetes_module()
    cfg = mod.DiabetesConfig(
        cardinality_k=3,
        epochs=10,
        mask_update_epochs=25,
        finetune_epochs=5,
        seed=42,
    )
    summary_a = mod.run_diabetes_feature_selection(cfg)
    summary_b = mod.run_diabetes_feature_selection(cfg)

    maifs_a = summary_a["maifs_selected"]
    maifs_b = summary_b["maifs_selected"]
    assert maifs_a["num_selected"] == 3
    assert maifs_a["selected_indices"] == maifs_b["selected_indices"]
    assert maifs_a["selected_features"] == maifs_b["selected_features"]
    assert maifs_a["metrics"]["val"]["mse"] == pytest.approx(
        maifs_b["metrics"]["val"]["mse"]
    )
    assert maifs_a["metrics"]["test"]["r2"] == pytest.approx(
        maifs_b["metrics"]["test"]["r2"]
    )


def test_cli_smoke_writes_atomic_json_and_prints_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI smoke test runs offline, prints clinical features, and writes JSON atomically."""
    mod = _load_diabetes_module()
    output_json = tmp_path / "reports" / "diabetes_summary.json"

    summary = mod.main(
        [
            "--cardinality-k",
            "3",
            "--epochs",
            "30",
            "--mask-update-epochs",
            "15",
            "--finetune-epochs",
            "5",
            "--seed",
            "42",
            "--output-json",
            str(output_json),
        ]
    )

    captured = capsys.readouterr()
    assert "load_diabetes" in captured.out
    assert "MAIFS Selected (3/10" in captured.out
    assert output_json.exists()
    assert not output_json.with_name(f"{output_json.name}.tmp").exists()

    loaded = json.loads(output_json.read_text(encoding="utf-8"))
    assert loaded["dataset"] == "sklearn.datasets.load_diabetes"
    assert loaded["maifs_selected"]["num_selected"] == 3
    assert loaded["maifs_selected"]["selected_features"] == (
        summary["maifs_selected"]["selected_features"]
    )
    assert loaded["maifs_selected"]["metrics"]["test"]["mse"] == pytest.approx(
        summary["maifs_selected"]["metrics"]["test"]["mse"]
    )


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--cardinality-k", "0"],
        ["--cardinality-k", "11"],
        ["--epochs", "0"],
        ["--mask-update-epochs", "0"],
        ["--finetune-epochs", "-1"],
        ["--lr", "nan"],
        ["--test-size", "0.6"],
        ["--seed", "-1"],
    ],
)
def test_invalid_cli_arguments_fail_before_creating_output(
    tmp_path: Path,
    bad_args: list[str],
) -> None:
    """Invalid CLI flags exit cleanly without creating output directories or files."""
    mod = _load_diabetes_module()
    output_json = tmp_path / "never_created" / "summary.json"
    with pytest.raises(SystemExit):
        mod.main(["--output-json", str(output_json), *bad_args])
    assert not output_json.exists()
    assert not output_json.parent.exists()


def test_build_solver_kwargs_supports_local_search_and_sa() -> None:
    """Solver kwargs factory formats options for local_search and sa without solving."""
    mod = _load_diabetes_module()
    ls_kwargs = mod.build_solver_kwargs(
        mod.DiabetesConfig(solver="local_search", solver_max_iter=500)
    )
    assert ls_kwargs == {"max_iter": 500}

    sa_kwargs = mod.build_solver_kwargs(
        mod.DiabetesConfig(solver="sa", solver_max_iter=750, seed=19)
    )
    assert sa_kwargs == {"max_iter": 750, "random_state": 19, "size_limit": 1}

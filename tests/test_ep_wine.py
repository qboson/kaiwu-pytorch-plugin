# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for the UCI Wine Equilibrium Propagation example."""

from __future__ import annotations

import importlib.util
import itertools
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch


def _load_wine_module() -> ModuleType:
    """Load ``example/ep_wine/train_wine.py`` without altering ``sys.path``."""
    pytest.importorskip("sklearn.datasets", reason="install example/ep_wine/requirements.txt")
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "example" / "ep_wine" / "train_wine.py"
    spec = importlib.util.spec_from_file_location("ep_wine_example", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    before_path = list(sys.path)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert sys.path == before_path, "importing the example must not mutate sys.path"
    return module


def test_wine_splits_are_stratified_deterministic_and_leakage_free() -> None:
    """Verify split shapes, determinism, validation-only omission, and train-only scaling."""
    mod = _load_wine_module()
    splits_a = mod.load_wine_splits(test_size=0.2, val_size=0.2, split_seed=42, include_test=True)
    splits_b = mod.load_wine_splits(test_size=0.2, val_size=0.2, split_seed=42, include_test=True)

    assert splits_a.train_x.shape == (113, 13)
    assert splits_a.val_x.shape == (29, 13)
    assert splits_a.test_x is not None and splits_a.test_x.shape == (36, 13)
    assert splits_a.test_y is not None and splits_a.test_y.shape == (36,)
    assert splits_a.train_targets.shape == (113, 3)
    assert set(np.unique(splits_a.train_targets.numpy()).tolist()) == {-1.0, 1.0}

    assert torch.equal(splits_a.train_x, splits_b.train_x)
    assert torch.equal(splits_a.val_x, splits_b.val_x)
    assert splits_b.test_x is not None and torch.equal(splits_a.test_x, splits_b.test_x)

    # StandardScaler must be fit strictly on train_x (mean ~ 0, std ~ 1).
    train_mean = splits_a.train_x.mean(dim=0).numpy()
    train_std = splits_a.train_x.std(dim=0, unbiased=False).numpy()
    val_mean = splits_a.val_x.mean(dim=0).numpy()
    np.testing.assert_allclose(train_mean, 0.0, atol=1e-5)
    np.testing.assert_allclose(train_std, 1.0, atol=1e-5)
    assert float(np.max(np.abs(val_mean))) > 0.05

    val_only = mod.load_wine_splits(test_size=0.2, val_size=0.2, split_seed=42, include_test=False)
    assert val_only.test_x is None
    assert val_only.test_y is None


def test_exact_ising_solver_finds_ground_state_and_enforces_spin_limit() -> None:
    """ExactIsingSolver matches brute-force minimum, tracks calls, and enforces max_spins."""
    mod = _load_wine_module()
    solver = mod.ExactIsingSolver(max_spins=6)
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(5, 5))
    ising_mat = 0.5 * (raw + raw.T)

    best_row = solver.solve(ising_mat)
    assert best_row.shape == (1, 5)
    assert best_row[0, -1] == 1.0
    assert solver.solve_calls == 1

    all_rows = np.array(
        [list(bits) + [1.0] for bits in itertools.product((-1.0, 1.0), repeat=4)],
        dtype=np.float64,
    )
    all_energies = -np.sum((all_rows @ ising_mat) * all_rows, axis=1)
    chosen_energy = float(-(best_row @ ising_mat @ best_row.T).item())
    assert chosen_energy == pytest.approx(float(np.min(all_energies)), abs=1e-12)

    solver.reset_calls()
    assert solver.solve_calls == 0

    with pytest.raises(ValueError, match="supports at most"):
        solver.solve(np.zeros((8, 8), dtype=np.float64))


def test_train_wine_ep_converges_reproducibly_and_compares_baseline() -> None:
    """Compact Wine EP training converges reproducibly and records LogReg baseline."""
    mod = _load_wine_module()
    cfg = mod.WineConfig(hidden=6, epochs=12, batch_size=16, lr=0.05, beta=1.5, seed=42)
    summary_a = mod.train_wine_ep(cfg)
    summary_b = mod.train_wine_ep(cfg)

    assert len(summary_a["history"]) == 12
    assert summary_a["final_val"]["accuracy"] >= 0.85
    assert summary_a["final_test"]["accuracy"] >= 0.80
    assert summary_a["final_val"]["accuracy"] >= summary_a["initial_val"]["accuracy"]
    assert summary_a["final_val"]["accuracy"] == summary_b["final_val"]["accuracy"]
    assert summary_a["final_test"]["accuracy"] == summary_b["final_test"]["accuracy"]
    assert summary_a["solve_calls"] > 0

    baseline = summary_a["logreg_baseline"]
    assert 0.85 <= baseline["val_accuracy"] <= 1.0
    assert 0.85 <= baseline["test_accuracy"] <= 1.0


def test_cli_checkpoint_round_trip_and_validation_only(tmp_path: Path) -> None:
    """Validation-only CLI saves atomic checkpoint/summary and --evaluate restores metrics."""
    mod = _load_wine_module()
    train_dir = tmp_path / "run"
    eval_dir = tmp_path / "eval"

    mod.main(
        [
            "--hidden",
            "6",
            "--epochs",
            "8",
            "--validation-only",
            "--output-dir",
            str(train_dir),
        ]
    )
    assert (train_dir / "summary.json").exists()
    assert (train_dir / "checkpoint.pt").exists()
    assert not (train_dir / "summary.tmp").exists()
    assert not (train_dir / "checkpoint.tmp").exists()

    summary = json.loads((train_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_test"] == 0
    assert "final_test" not in summary
    assert "test_accuracy" not in summary["logreg_baseline"]

    mod.main(
        [
            "--evaluate",
            str(train_dir / "checkpoint.pt"),
            "--output-dir",
            str(eval_dir),
        ]
    )
    restored = json.loads((eval_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert restored["n_test"] == 0
    assert "test" not in restored
    assert restored["train"]["accuracy"] == pytest.approx(summary["final_train"]["accuracy"])
    assert restored["val"]["accuracy"] == pytest.approx(summary["final_val"]["accuracy"])


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--epochs", "0"],
        ["--beta", "0"],
        ["--lr", "nan"],
        ["--hidden", "15", "--sampler", "exact"],
        ["--seed", "-1"],
    ],
)
def test_invalid_arguments_create_no_output(tmp_path: Path, bad_args: list[str]) -> None:
    """Invalid hyperparameters fail before creating the output directory."""
    mod = _load_wine_module()
    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(SystemExit):
        mod.main(["--output-dir", str(out_dir), *bad_args])
    assert not out_dir.exists()


def test_existing_nonempty_output_dir_raises(tmp_path: Path) -> None:
    """Training refuses to overwrite a non-empty output directory."""
    mod = _load_wine_module()
    marker = tmp_path / "existing.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        mod.train_wine_ep(mod.WineConfig(hidden=6, epochs=1), output_dir=tmp_path)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_sa_sampler_factory_passes_settings_without_live_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--sampler sa configures SimulatedAnnealingOptimizer without invoking solve()."""
    mod = _load_wine_module()
    captured: dict[str, Any] = {}

    class StubSA:
        """Stub replacing SimulatedAnnealingOptimizer to verify init arguments."""

        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(mod.kaiwu.classical, "SimulatedAnnealingOptimizer", StubSA)
    cfg = mod.WineConfig(sampler="sa", sa_iterations=35, seed=19)
    sampler = mod.build_sampler(cfg)

    assert isinstance(sampler, StubSA)
    assert captured["iterations_per_t"] == 35
    assert captured["rand_seed"] == 19
    assert captured["process_num"] == 1

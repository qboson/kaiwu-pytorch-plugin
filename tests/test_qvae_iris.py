# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for the UCI Iris QVAE representation learning example."""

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


def _load_iris_module() -> ModuleType:
    """Load ``example/qvae_iris/train_iris.py`` without altering ``sys.path``."""
    pytest.importorskip("sklearn.datasets", reason="install example/qvae_iris/requirements.txt")
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "example" / "qvae_iris" / "train_iris.py"
    spec = importlib.util.spec_from_file_location("qvae_iris_example", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    before_path = list(sys.path)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert sys.path == before_path, "importing the example must not mutate sys.path"
    return module


def test_iris_splits_are_stratified_deterministic_and_leakage_free() -> None:
    """Verify 90/30/30 split shapes, determinism, validation-only omission, and scaling."""
    mod = _load_iris_module()
    splits_a = mod.load_iris_splits(test_size=0.2, val_size=0.25, split_seed=42, include_test=True)
    splits_b = mod.load_iris_splits(test_size=0.2, val_size=0.25, split_seed=42, include_test=True)

    assert splits_a.train_x.shape == (90, 4)
    assert splits_a.val_x.shape == (30, 4)
    assert splits_a.test_x is not None and splits_a.test_x.shape == (30, 4)
    assert splits_a.test_y is not None and splits_a.test_y.shape == (30,)

    assert torch.equal(splits_a.train_x, splits_b.train_x)
    assert torch.equal(splits_a.val_x, splits_b.val_x)
    assert splits_b.test_x is not None and torch.equal(splits_a.test_x, splits_b.test_x)

    train_mean = splits_a.train_x.mean(dim=0).numpy()
    train_std = splits_a.train_x.std(dim=0, unbiased=False).numpy()
    val_mean = splits_a.val_x.mean(dim=0).numpy()
    np.testing.assert_allclose(train_mean, 0.0, atol=1e-5)
    np.testing.assert_allclose(train_std, 1.0, atol=1e-5)
    assert float(np.max(np.abs(val_mean))) > 0.05

    val_only = mod.load_iris_splits(test_size=0.2, val_size=0.25, split_seed=42, include_test=False)
    assert val_only.test_x is None
    assert val_only.test_y is None


def test_exact_boltzmann_sampler_contract_determinism_and_spin_limit() -> None:
    """ExactBoltzmannSampler returns valid +-1 spin rows, tracks calls, and checks limits."""
    mod = _load_iris_module()
    sampler_a = mod.ExactBoltzmannSampler(num_samples=32, temperature=0.5, seed=7, max_spins=6)
    sampler_b = mod.ExactBoltzmannSampler(num_samples=32, temperature=0.5, seed=7, max_spins=6)

    rng = np.random.default_rng(11)
    raw = rng.normal(size=(5, 5))
    ising_mat = 0.5 * (raw + raw.T)

    rows_a = sampler_a.solve(ising_mat)
    rows_b = sampler_b.solve(ising_mat)
    assert rows_a.shape == (32, 5)
    assert sampler_a.solve_calls == 1
    np.testing.assert_array_equal(rows_a, rows_b)
    np.testing.assert_array_equal(rows_a[:, -1], np.ones(32, dtype=np.float64))
    assert set(np.unique(rows_a).tolist()) == {-1.0, 1.0}

    all_rows = np.array(
        [list(bits) + [1.0] for bits in itertools.product((-1.0, 1.0), repeat=4)],
        dtype=np.float64,
    )
    all_energies = -np.sum((all_rows @ ising_mat) * all_rows, axis=1)
    sampled_energies = -np.sum((rows_a @ ising_mat) * rows_a, axis=1)
    assert float(np.mean(sampled_energies)) < float(np.mean(all_energies))

    sampler_a.reset_calls()
    assert sampler_a.solve_calls == 0

    with pytest.raises(ValueError, match="supports at most"):
        sampler_a.solve(np.zeros((8, 8), dtype=np.float64))


def test_train_iris_qvae_reduces_mse_reproducibly_and_evaluates_downstream() -> None:
    """Compact Iris QVAE reduces reconstruction MSE reproducibly and learns useful latents."""
    mod = _load_iris_module()
    cfg = mod.IrisRunConfig(
        hidden_dim=24,
        num_latent_units=8,
        epochs=60,
        lr=0.02,
        seed=42,
    )
    summary_a = mod.train_iris_qvae(cfg)
    summary_b = mod.train_iris_qvae(cfg)

    assert len(summary_a["history"]) == 60
    assert summary_a["final_val"]["mse"] < 0.5 * summary_a["initial_val"]["mse"]
    assert summary_a["final_test"]["mse"] < 0.5 * summary_a["initial_test"]["mse"]
    assert np.isfinite(summary_a["final_test"]["mean_energy"])
    assert summary_a["final_val"]["mse"] == pytest.approx(summary_b["final_val"]["mse"], abs=1e-7)
    assert summary_a["final_test"]["mse"] == pytest.approx(summary_b["final_test"]["mse"], abs=1e-7)

    downstream = summary_a["downstream"]
    assert downstream["latent_probe_val_acc"] >= 0.75
    assert downstream["latent_probe_test_acc"] >= 0.75
    assert summary_a["prior_generation"]["num_samples"] == cfg.num_samples
    assert len(summary_a["prior_generation"]["feature_mean"]) == 4


def test_cli_checkpoint_round_trip_and_validation_only(tmp_path: Path) -> None:
    """Validation-only CLI saves atomic checkpoint/summary and --evaluate restores metrics."""
    mod = _load_iris_module()
    train_dir = tmp_path / "run"
    eval_dir = tmp_path / "eval"

    mod.main(
        [
            "--hidden",
            "16",
            "--latent",
            "6",
            "--epochs",
            "20",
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
    assert "latent_probe_test_acc" not in summary["downstream"]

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
    assert restored["train"]["mse"] == pytest.approx(summary["final_train"]["mse"])
    assert restored["val"]["mse"] == pytest.approx(summary["final_val"]["mse"])


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--epochs", "0"],
        ["--latent", "1"],
        ["--lr", "nan"],
        ["--latent", "16", "--sampler", "exact"],
        ["--seed", "-1"],
    ],
)
def test_invalid_arguments_create_no_output(tmp_path: Path, bad_args: list[str]) -> None:
    """Invalid hyperparameters exit cleanly before creating the output directory."""
    mod = _load_iris_module()
    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(SystemExit):
        mod.main(["--output-dir", str(out_dir), *bad_args])
    assert not out_dir.exists()


def test_existing_nonempty_output_dir_raises(tmp_path: Path) -> None:
    """Training refuses to overwrite a non-empty output directory."""
    mod = _load_iris_module()
    marker = tmp_path / "existing.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        mod.train_iris_qvae(mod.IrisRunConfig(hidden_dim=16, num_latent_units=6, epochs=1), output_dir=tmp_path)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_sa_sampler_factory_passes_settings_without_live_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--sampler sa configures SimulatedAnnealingOptimizer without invoking solve()."""
    mod = _load_iris_module()
    captured: dict[str, Any] = {}

    class StubSA:
        """Stub replacing SimulatedAnnealingOptimizer to verify init arguments."""

        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(mod.kaiwu.classical, "SimulatedAnnealingOptimizer", StubSA)
    cfg = mod.IrisRunConfig(sampler="sa", sa_iterations=40, num_samples=24, seed=17)
    sampler = mod.build_sampler(cfg)

    assert isinstance(sampler, StubSA)
    assert captured["iterations_per_t"] == 40
    assert captured["size_limit"] == 24
    assert captured["rand_seed"] == 17
    assert captured["process_num"] == 1

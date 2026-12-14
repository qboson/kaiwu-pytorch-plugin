# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Offline pure-CPU MAIFS feature selection on scikit-learn's Diabetes dataset.

This example demonstrates ``kaiwu.torch_plugin.FeatureSelectionWrapper`` on a
real clinical regression benchmark (``sklearn.datasets.load_diabetes``, 442
patients, 10 physiological features). It splits the dataset into deterministic
``train`` / ``val`` / ``test`` folds, fits ``StandardScaler`` and target
normalization statistics strictly on ``train`` (zero data leakage), trains both
a full-feature linear regression baseline and a cardinality-constrained MAIFS
model using the built-in offline ``local_search`` QUBO solver, and reports
selected clinical features along with validation and test MSE / R^2 metrics.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from kaiwu.torch_plugin import FeatureSelectionWrapper

CPU_DEVICE = torch.device("cpu")
SUPPORTED_SOLVERS = ("local_search", "sa")


@dataclass(frozen=True)
class DiabetesConfig:
    """Validated hyperparameters for the MAIFS Diabetes feature-selection run."""

    cardinality_k: int = 3
    epochs: int = 100
    mask_update_epochs: int = 25
    finetune_epochs: int = 20
    batch_size: int = 32
    lr: float = 0.05
    lambda_reg: float = 0.0
    solver: str = "local_search"
    solver_max_iter: int = 1000
    test_size: float = 0.2
    val_size: float = 0.2
    split_seed: int = 42
    seed: int = 42


@dataclass(frozen=True)
class DiabetesSplits:
    """Leakage-free train/val/test tensors and training-fold target statistics."""

    feature_names: Tuple[str, ...]
    train_x: torch.Tensor
    train_y_norm: torch.Tensor
    train_y_raw: np.ndarray
    val_x: torch.Tensor
    val_y_raw: np.ndarray
    test_x: torch.Tensor
    test_y_raw: np.ndarray
    target_mean: float
    target_std: float


@dataclass(frozen=True)
class SplitMetrics:
    """Regression metrics evaluated in the original clinical target units."""

    mse: float
    r2: float


def validate_config(cfg: DiabetesConfig, num_features: int = 10) -> None:
    """Validate all configuration values before running training or writing files.

    Args:
        cfg: Candidate experiment configuration.
        num_features: Total number of input features in the dataset.

    Raises:
        ValueError: If any hyperparameter is out of its valid range.
    """
    if cfg.cardinality_k < 1 or cfg.cardinality_k > num_features:
        raise ValueError(
            f"cardinality_k must be between 1 and {num_features}, got {cfg.cardinality_k}."
        )
    if cfg.epochs <= 0:
        raise ValueError(f"epochs must be positive, got {cfg.epochs}.")
    if cfg.mask_update_epochs <= 0:
        raise ValueError(
            f"mask_update_epochs must be positive, got {cfg.mask_update_epochs}."
        )
    if cfg.finetune_epochs < 0:
        raise ValueError(
            f"finetune_epochs must be non-negative, got {cfg.finetune_epochs}."
        )
    if cfg.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {cfg.batch_size}.")
    if not math.isfinite(cfg.lr) or cfg.lr <= 0.0:
        raise ValueError(f"lr must be finite and positive, got {cfg.lr}.")
    if not math.isfinite(cfg.lambda_reg) or cfg.lambda_reg < 0.0:
        raise ValueError(
            f"lambda_reg must be finite and non-negative, got {cfg.lambda_reg}."
        )
    if cfg.solver not in SUPPORTED_SOLVERS:
        raise ValueError(
            f"solver must be one of {SUPPORTED_SOLVERS}, got {cfg.solver!r}."
        )
    if cfg.solver_max_iter <= 0:
        raise ValueError(
            f"solver_max_iter must be positive, got {cfg.solver_max_iter}."
        )
    if not math.isfinite(cfg.test_size) or not 0.0 < cfg.test_size < 0.5:
        raise ValueError(
            f"test_size must lie in (0, 0.5), got {cfg.test_size}."
        )
    if not math.isfinite(cfg.val_size) or not 0.0 < cfg.val_size < 0.5:
        raise ValueError(
            f"val_size must lie in (0, 0.5), got {cfg.val_size}."
        )
    if cfg.split_seed < 0:
        raise ValueError(f"split_seed must be non-negative, got {cfg.split_seed}.")
    if cfg.seed < 0:
        raise ValueError(f"seed must be non-negative, got {cfg.seed}.")


def load_diabetes_splits(
    test_size: float = 0.2,
    val_size: float = 0.2,
    split_seed: int = 42,
) -> DiabetesSplits:
    """Load scikit-learn's Diabetes dataset with strictly leakage-free scaling.

    Raw samples are partitioned into ``train`` / ``val`` / ``test`` first. Both
    ``StandardScaler`` (for features) and the target mean/std (used during
    training so MSE gradients match MAIFS QUBO penalty scaling) are fitted
    exclusively on the training fold.

    Args:
        test_size: Fraction of all samples held out for final test evaluation.
        val_size: Fraction of the remaining train+val pool held out for validation.
        split_seed: Random state shared across the two deterministic splits.

    Returns:
        ``DiabetesSplits`` containing standardized CPU tensors and raw targets.
    """
    if not math.isfinite(test_size) or not 0.0 < test_size < 0.5:
        raise ValueError(f"test_size must lie in (0, 0.5), got {test_size}.")
    if not math.isfinite(val_size) or not 0.0 < val_size < 0.5:
        raise ValueError(f"val_size must lie in (0, 0.5), got {val_size}.")
    if split_seed < 0:
        raise ValueError(f"split_seed must be non-negative, got {split_seed}.")

    dataset = dict(load_diabetes())
    features = np.asarray(dataset["data"], dtype=np.float64)
    targets = np.asarray(dataset["target"], dtype=np.float64)
    feature_names = tuple(str(name) for name in dataset["feature_names"])

    trainval_x, test_x_raw, trainval_y, test_y_raw = train_test_split(
        features,
        targets,
        test_size=test_size,
        random_state=split_seed,
    )
    train_x_raw, val_x_raw, train_y_raw, val_y_raw = train_test_split(
        trainval_x,
        trainval_y,
        test_size=val_size,
        random_state=split_seed,
    )

    scaler = StandardScaler()
    train_x_scaled = scaler.fit_transform(train_x_raw)
    val_x_scaled = scaler.transform(val_x_raw)
    test_x_scaled = scaler.transform(test_x_raw)

    target_mean = float(np.mean(train_y_raw))
    target_std = float(np.std(train_y_raw))
    train_y_norm = (train_y_raw - target_mean) / target_std

    return DiabetesSplits(
        feature_names=feature_names,
        train_x=torch.tensor(train_x_scaled, dtype=torch.float32, device=CPU_DEVICE),
        train_y_norm=torch.tensor(
            train_y_norm, dtype=torch.float32, device=CPU_DEVICE
        ).unsqueeze(1),
        train_y_raw=train_y_raw.astype(np.float64),
        val_x=torch.tensor(val_x_scaled, dtype=torch.float32, device=CPU_DEVICE),
        val_y_raw=val_y_raw.astype(np.float64),
        test_x=torch.tensor(test_x_scaled, dtype=torch.float32, device=CPU_DEVICE),
        test_y_raw=test_y_raw.astype(np.float64),
        target_mean=target_mean,
        target_std=target_std,
    )


def evaluate_regressor(
    model: nn.Module,
    features: torch.Tensor,
    targets_raw: np.ndarray,
    target_mean: float,
    target_std: float,
) -> SplitMetrics:
    """Evaluate a normalized-target regressor in original Diabetes target units."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        preds_norm = model(features).squeeze(1).detach().cpu().numpy()
    model.train(was_training)
    preds_raw = preds_norm * target_std + target_mean
    return SplitMetrics(
        mse=float(mean_squared_error(targets_raw, preds_raw)),
        r2=float(r2_score(targets_raw, preds_raw)),
    )


def _evaluate_all_splits(
    model: nn.Module,
    splits: DiabetesSplits,
) -> Dict[str, Dict[str, float]]:
    """Compute train, validation, and test metrics for a trained model."""
    return {
        "train": asdict(
            evaluate_regressor(
                model,
                splits.train_x,
                splits.train_y_raw,
                splits.target_mean,
                splits.target_std,
            )
        ),
        "val": asdict(
            evaluate_regressor(
                model,
                splits.val_x,
                splits.val_y_raw,
                splits.target_mean,
                splits.target_std,
            )
        ),
        "test": asdict(
            evaluate_regressor(
                model,
                splits.test_x,
                splits.test_y_raw,
                splits.target_mean,
                splits.target_std,
            )
        ),
    }


def build_solver_kwargs(cfg: DiabetesConfig) -> Dict[str, object]:
    """Build solver-specific keyword arguments for ``FeatureSelectionWrapper``."""
    if cfg.solver == "local_search":
        return {"max_iter": cfg.solver_max_iter}
    return {
        "max_iter": cfg.solver_max_iter,
        "random_state": cfg.seed,
        "size_limit": 1,
    }


def _train_full_baseline(
    loader: DataLoader,
    num_features: int,
    cfg: DiabetesConfig,
) -> nn.Linear:
    """Train an unmasked full-feature linear regressor with matching schedule."""
    torch.manual_seed(cfg.seed)
    model = nn.Linear(num_features, 1).to(CPU_DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    total_epochs = cfg.epochs + cfg.finetune_epochs

    model.train()
    for _ in range(total_epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    return model


def _train_maifs_selector(
    loader: DataLoader,
    num_features: int,
    cfg: DiabetesConfig,
) -> FeatureSelectionWrapper:
    """Train a MAIFS ``FeatureSelectionWrapper`` and refine weights on the mask."""
    torch.manual_seed(cfg.seed)
    base_model = nn.Linear(num_features, 1).to(CPU_DEVICE)
    selector = FeatureSelectionWrapper(
        base_model,
        feature_dim=num_features,
        lambda_reg=cfg.lambda_reg,
        cardinality_k=cfg.cardinality_k,
        min_selected_features=cfg.cardinality_k,
        max_selected_features=cfg.cardinality_k,
        solver=cfg.solver,
        solver_kwargs=build_solver_kwargs(cfg),
        mask_update_epochs=cfg.mask_update_epochs,
    ).to(CPU_DEVICE)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(selector.model.parameters(), lr=cfg.lr)
    selector.fit_weights(loader, loss_fn, optimizer, train_epochs=cfg.epochs)

    if cfg.epochs < cfg.mask_update_epochs:
        selector.update_mask(loader, loss_fn)

    if cfg.finetune_epochs > 0:
        selector.mask_update_epochs = None
        selector.fit_weights(
            loader,
            loss_fn,
            optimizer,
            train_epochs=cfg.finetune_epochs,
        )
    return selector


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write a JSON summary to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def run_diabetes_feature_selection(
    cfg: DiabetesConfig,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full-feature baseline and MAIFS feature selection on Diabetes.

    Args:
        cfg: Validated experiment configuration.
        output_json: Optional file path where the JSON summary will be written.

    Returns:
        Dictionary summarizing split sizes, selected clinical features, and
        train/val/test MSE and R^2 metrics for both models.
    """
    splits = load_diabetes_splits(
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        split_seed=cfg.split_seed,
    )
    num_features = len(splits.feature_names)
    validate_config(cfg, num_features=num_features)

    loader = DataLoader(
        TensorDataset(splits.train_x, splits.train_y_norm),
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    baseline_start = time.perf_counter()
    baseline_model = _train_full_baseline(loader, num_features, cfg)
    baseline_seconds = time.perf_counter() - baseline_start
    baseline_metrics = _evaluate_all_splits(baseline_model, splits)

    maifs_start = time.perf_counter()
    selector = _train_maifs_selector(loader, num_features, cfg)
    maifs_seconds = time.perf_counter() - maifs_start
    maifs_metrics = _evaluate_all_splits(selector, splits)

    selected_indices = [int(idx) for idx in selector.selected_indices().tolist()]
    selected_features = [splits.feature_names[idx] for idx in selected_indices]
    weights = selector.model.weight.detach().cpu().squeeze(0).tolist()
    selected_weights = {
        splits.feature_names[idx]: round(float(weights[idx]), 6)
        for idx in selected_indices
    }

    summary: Dict[str, Any] = {
        "dataset": "sklearn.datasets.load_diabetes",
        "num_features": num_features,
        "feature_names": list(splits.feature_names),
        "splits": {
            "n_train": int(splits.train_x.shape[0]),
            "n_val": int(splits.val_x.shape[0]),
            "n_test": int(splits.test_x.shape[0]),
        },
        "config": asdict(cfg),
        "baseline_full_features": {
            "num_selected": num_features,
            "runtime_seconds": round(baseline_seconds, 4),
            "metrics": baseline_metrics,
        },
        "maifs_selected": {
            "num_selected": int(selector.num_selected()),
            "selected_indices": selected_indices,
            "selected_features": selected_features,
            "selected_standardized_weights": selected_weights,
            "runtime_seconds": round(maifs_seconds, 4),
            "metrics": maifs_metrics,
        },
    }

    if output_json is not None:
        _write_json_atomic(output_json, summary)

    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the MAIFS Diabetes example."""
    parser = argparse.ArgumentParser(
        description=(
            "Offline pure-CPU MAIFS feature selection on scikit-learn's "
            "Diabetes regression dataset."
        )
    )
    parser.add_argument(
        "--cardinality-k",
        type=int,
        default=3,
        help="Target number of clinical features to select (default: 3).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of weight-training epochs with mask updates (default: 100).",
    )
    parser.add_argument(
        "--mask-update-epochs",
        type=int,
        default=25,
        help="Epoch interval between QUBO mask updates (default: 25).",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=20,
        help="Post-selection epochs with the final mask fixed (default: 20).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for Adam training (default: 32).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.05,
        help="Adam learning rate (default: 0.05).",
    )
    parser.add_argument(
        "--lambda-reg",
        type=float,
        default=0.0,
        help="Linear QUBO penalty applied to each selected feature (default: 0.0).",
    )
    parser.add_argument(
        "--solver",
        choices=SUPPORTED_SOLVERS,
        default="local_search",
        help="MAIFS QUBO solver backend (default: local_search, offline).",
    )
    parser.add_argument(
        "--solver-max-iter",
        type=int,
        default=1000,
        help="Maximum iterations passed to the QUBO solver (default: 1000).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of samples reserved for test evaluation (default: 0.2).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Fraction of train+val samples reserved for validation (default: 0.2).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Random seed controlling train/val/test partitioning (default: 42).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed controlling PyTorch initialization (default: 42).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save the full JSON summary report.",
    )
    return parser.parse_args(argv)


def _format_summary(summary: Dict[str, Any]) -> str:
    """Format a concise human-readable report for terminal output."""
    splits = summary["splits"]
    base = summary["baseline_full_features"]
    maifs = summary["maifs_selected"]
    lines = [
        (
            "Dataset: load_diabetes "
            f"(train={splits['n_train']}, val={splits['n_val']}, test={splits['n_test']}, "
            f"features={summary['num_features']})"
        ),
        (
            "Full-Feature Baseline (10/10): "
            f"val_mse={base['metrics']['val']['mse']:.2f}, "
            f"val_r2={base['metrics']['val']['r2']:.4f}, "
            f"test_mse={base['metrics']['test']['mse']:.2f}, "
            f"test_r2={base['metrics']['test']['r2']:.4f} "
            f"({base['runtime_seconds']:.2f}s)"
        ),
        (
            f"MAIFS Selected ({maifs['num_selected']}/{summary['num_features']}, "
            f"solver={summary['config']['solver']}): "
            f"features={maifs['selected_features']} (indices={maifs['selected_indices']})"
        ),
        (
            "MAIFS Metrics: "
            f"val_mse={maifs['metrics']['val']['mse']:.2f}, "
            f"val_r2={maifs['metrics']['val']['r2']:.4f}, "
            f"test_mse={maifs['metrics']['test']['mse']:.2f}, "
            f"test_r2={maifs['metrics']['test']['r2']:.4f} "
            f"({maifs['runtime_seconds']:.2f}s)"
        ),
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """CLI entrypoint for the MAIFS Diabetes feature-selection example."""
    args = parse_args(argv)
    cfg = DiabetesConfig(
        cardinality_k=args.cardinality_k,
        epochs=args.epochs,
        mask_update_epochs=args.mask_update_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lambda_reg=args.lambda_reg,
        solver=args.solver,
        solver_max_iter=args.solver_max_iter,
        test_size=args.test_size,
        val_size=args.val_size,
        split_seed=args.split_seed,
        seed=args.seed,
    )
    try:
        validate_config(cfg)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    summary = run_diabetes_feature_selection(cfg, output_json=args.output_json)
    print(_format_summary(summary))
    return summary


if __name__ == "__main__":
    main()

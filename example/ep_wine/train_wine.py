# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""UCI Wine tabular classification with Equilibrium Propagation.

This offline pure-CPU example trains a compact layered
:class:`EquilibriumPropagation` network (13 -> hidden -> 3 spins) on the
bundled ``sklearn.datasets.load_wine`` dataset (178 samples, 13 continuous
chemical features, 3 cultivars). Features are standardized strictly from the
training split to prevent data leakage, and both free (``beta == 0``) and
nudged (``beta > 0``) Ising phases are solved with either an exact ``2^n`` spin
enumerator (default, completely offline) or Kaiwu's
``SimulatedAnnealingOptimizer`` (``--sampler sa``).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F

import kaiwu.classical
from kaiwu.torch_plugin import EquilibriumPropagation

INPUT_DIM = 13
NUM_CLASSES = 3


@dataclass(frozen=True)
class WineConfig:
    """Configuration for UCI Wine Equilibrium Propagation training."""

    hidden: int = 8
    epochs: int = 20
    batch_size: int = 16
    lr: float = 0.05
    beta: float = 1.5
    weight_decay: float = 1e-3
    test_size: float = 0.2
    val_size: float = 0.2
    seed: int = 42
    split_seed: int = 42
    sampler: str = "exact"
    sa_iterations: int = 50
    max_exact_spins: int = 16
    validation_only: bool = False


@dataclass(frozen=True)
class WineDatasetSplits:
    """Leakage-free stratified train/validation/test splits for UCI Wine."""

    train_x: torch.Tensor
    train_y: torch.Tensor
    train_targets: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor | None
    test_y: torch.Tensor | None
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    scaler_mean: list[float]
    scaler_scale: list[float]


@dataclass(frozen=True)
class SplitMetrics:
    """Evaluation metrics on a dataset split."""

    accuracy: float
    macro_f1: float
    confusion_matrix: list[list[int]]


@dataclass(frozen=True)
class EpochRecord:
    """Per-epoch training and validation tracking record."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_accuracy: float
    val_macro_f1: float


class ExactIsingSolver:
    """Exact Ising solver enumerating all ``2^n`` ``+/-1`` spin configurations.

    For compact layered EP networks (default ``8 + 3 = 11`` spins, 2048 states),
    exhaustive vectorized evaluation guarantees the exact global minimum of
    ``-z^T J z`` in both free and nudged phases without external solver calls.
    """

    def __init__(self, max_spins: int = 16) -> None:
        if max_spins < 1:
            raise ValueError("max_spins must be >= 1")
        self.max_spins = int(max_spins)
        self._cache: dict[int, np.ndarray] = {}
        self.solve_calls = 0

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return the minimum-energy ``(1, n + 1)`` spin row (aux spin ``+1``)."""
        matrix = np.asarray(ising_mat, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
            raise ValueError(f"ising_mat must be square with size >= 2, got {matrix.shape}")
        num_spins = int(matrix.shape[0]) - 1
        if num_spins > self.max_spins:
            raise ValueError(
                f"exact solver supports at most {self.max_spins} spins, got {num_spins}; "
                "use --sampler sa or reduce --hidden"
            )
        self.solve_calls += 1
        if num_spins not in self._cache:
            bits = np.array(
                list(itertools.product((-1.0, 1.0), repeat=num_spins)),
                dtype=np.float64,
            )
            aux = np.ones((bits.shape[0], 1), dtype=np.float64)
            self._cache[num_spins] = np.hstack([bits, aux])
        candidates = self._cache[num_spins]
        energies = -np.sum((candidates @ matrix) * candidates, axis=1)
        best_idx = int(np.argmin(energies))
        return candidates[best_idx : best_idx + 1].copy()

    def reset_calls(self) -> None:
        """Reset the solver invocation counter to zero."""
        self.solve_calls = 0


def validate_config(config: WineConfig) -> None:
    """Validate training hyperparameters before touching disk or loading data."""
    int_checks = (
        ("hidden", config.hidden),
        ("epochs", config.epochs),
        ("batch_size", config.batch_size),
        ("sa_iterations", config.sa_iterations),
        ("max_exact_spins", config.max_exact_spins),
    )
    for name, value in int_checks:
        if int(value) < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    if not math.isfinite(config.lr) or config.lr <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {config.lr}")
    if not math.isfinite(config.beta) or config.beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {config.beta}")
    if not math.isfinite(config.weight_decay) or config.weight_decay < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0, got {config.weight_decay}")
    if not 0.0 < config.test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {config.test_size}")
    if not 0.0 < config.val_size < 1.0:
        raise ValueError(f"val_size must be in (0, 1), got {config.val_size}")
    if config.seed < 0 or config.split_seed < 0:
        raise ValueError("seed and split_seed must be >= 0")
    if config.sampler not in ("exact", "sa"):
        raise ValueError(f"sampler must be 'exact' or 'sa', got {config.sampler!r}")
    total_spins = int(config.hidden) + NUM_CLASSES
    if config.sampler == "exact" and total_spins > int(config.max_exact_spins):
        raise ValueError(
            f"hidden + {NUM_CLASSES} = {total_spins} spins exceeds max_exact_spins="
            f"{config.max_exact_spins}; use --sampler sa or reduce --hidden"
        )


def encode_spin_targets(labels: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Encode integer labels into ``{-1, +1}`` spin target vectors."""
    one_hot = F.one_hot(labels.to(torch.long), num_classes=num_classes).to(torch.float32)
    return 2.0 * one_hot - 1.0


def load_wine_splits(
    test_size: float = 0.2,
    val_size: float = 0.2,
    split_seed: int = 42,
    include_test: bool = True,
) -> WineDatasetSplits:
    """Load UCI Wine and perform a leakage-free stratified split and scaling."""
    dataset = load_wine()
    features = np.asarray(dataset["data"], dtype=np.float64)
    labels = np.asarray(dataset["target"], dtype=np.int64)
    feature_names = tuple(str(name) for name in dataset["feature_names"])
    target_names = tuple(str(name) for name in dataset["target_names"])

    x_trainval, x_test, y_trainval, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=split_seed,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval,
        y_trainval,
        test_size=val_size,
        stratify=y_trainval,
        random_state=split_seed,
    )

    scaler = StandardScaler().fit(x_train)
    train_x = torch.tensor(scaler.transform(x_train), dtype=torch.float32)
    val_x = torch.tensor(scaler.transform(x_val), dtype=torch.float32)
    train_y = torch.tensor(y_train, dtype=torch.long)
    val_y = torch.tensor(y_val, dtype=torch.long)

    test_x: torch.Tensor | None = None
    test_y: torch.Tensor | None = None
    if include_test:
        test_x = torch.tensor(scaler.transform(x_test), dtype=torch.float32)
        test_y = torch.tensor(y_test, dtype=torch.long)

    return WineDatasetSplits(
        train_x=train_x,
        train_y=train_y,
        train_targets=encode_spin_targets(train_y),
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
        feature_names=feature_names,
        target_names=target_names,
        scaler_mean=[float(val) for val in scaler.mean_],
        scaler_scale=[float(val) for val in scaler.scale_],
    )


def _create_sa_optimizer(sa_iterations: int, seed: int) -> Any:
    """Create Kaiwu's SimulatedAnnealingOptimizer on demand."""
    return kaiwu.classical.SimulatedAnnealingOptimizer(
        initial_temperature=10.0,
        alpha=0.9,
        cutoff_temperature=0.01,
        iterations_per_t=int(sa_iterations),
        size_limit=4,
        rand_seed=int(seed),
        process_num=1,
    )


def build_sampler(config: WineConfig, seed: int | None = None) -> Any:
    """Instantiate the configured Ising solver ('exact' or 'sa')."""
    if config.sampler == "exact":
        return ExactIsingSolver(max_spins=config.max_exact_spins)
    effective_seed = config.seed if seed is None else int(seed)
    return _create_sa_optimizer(config.sa_iterations, effective_seed)


def build_model(hidden: int, seed: int) -> EquilibriumPropagation:
    """Build a deterministic CPU ``EquilibriumPropagation`` network (13 -> hidden -> 3)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return EquilibriumPropagation(
            layer_sizes=(INPUT_DIM, int(hidden), NUM_CLASSES),
            device="cpu",
            dtype=torch.float32,
        )


def predict_classes(
    model: EquilibriumPropagation, sampler: Any, inputs: torch.Tensor
) -> torch.Tensor:
    """Predict class indices from free-phase output-layer fields."""
    with torch.no_grad():
        states = model.equilibrate(inputs, sampler, beta=0.0)
        output_layer = model.layers[-1]
        logits = output_layer.drive(states[-2]) + output_layer.bias_vector()
        return logits.argmax(dim=1)


def evaluate_split(
    model: EquilibriumPropagation,
    sampler: Any,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> SplitMetrics:
    """Evaluate accuracy, macro-F1, and confusion matrix on one split."""
    predicted = predict_classes(model, sampler, inputs).cpu().numpy()
    target = labels.cpu().numpy()
    return SplitMetrics(
        accuracy=float(np.mean(predicted == target)),
        macro_f1=float(f1_score(target, predicted, average="macro")),
        confusion_matrix=confusion_matrix(target, predicted, labels=[0, 1, 2]).tolist(),
    )


def evaluate_logreg_baseline(splits: WineDatasetSplits) -> dict[str, Any]:
    """Fit a classical LogisticRegression baseline on the identical train split."""
    clf = LogisticRegression(max_iter=1000, random_state=0)
    clf.fit(splits.train_x.numpy(), splits.train_y.numpy())

    val_pred = clf.predict(splits.val_x.numpy())
    val_true = splits.val_y.numpy()
    baseline: dict[str, Any] = {
        "val_accuracy": float(np.mean(val_pred == val_true)),
        "val_macro_f1": float(f1_score(val_true, val_pred, average="macro")),
    }
    if splits.test_x is not None and splits.test_y is not None:
        test_pred = clf.predict(splits.test_x.numpy())
        test_true = splits.test_y.numpy()
        baseline["test_accuracy"] = float(np.mean(test_pred == test_true))
        baseline["test_macro_f1"] = float(f1_score(test_true, test_pred, average="macro"))
    return baseline


def _ensure_clean_output_dir(output_dir: Path | None) -> None:
    """Reject non-empty existing output directories before doing any work."""
    if output_dir is not None and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON without NaN or Inf values."""
    pending = path.with_suffix(".tmp")
    pending.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Atomically save a PyTorch checkpoint."""
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    pending.replace(path)


def _solve_calls(sampler: Any) -> int | None:
    """Return tracked solve call count when provided by the sampler."""
    calls = getattr(sampler, "solve_calls", None)
    return None if calls is None else int(calls)


def _run_training_epoch(
    model: EquilibriumPropagation,
    sampler: Any,
    optimizer: torch.optim.Optimizer,
    splits: WineDatasetSplits,
    config: WineConfig,
    rng: np.random.Generator,
) -> float:
    """Run one epoch of EP mini-batch updates and return sample-weighted mean loss."""
    num_train = int(splits.train_x.shape[0])
    order = rng.permutation(num_train)
    epoch_loss_sum = 0.0
    for start in range(0, num_train, config.batch_size):
        batch_idx = torch.as_tensor(order[start : start + config.batch_size], dtype=torch.long)
        batch_x = splits.train_x[batch_idx]
        batch_targets = splits.train_targets[batch_idx]

        free_states = model.equilibrate(batch_x, sampler, beta=0.0)
        nudged_states = model.equilibrate(
            batch_x, sampler, target=batch_targets, beta=config.beta
        )
        optimizer.zero_grad()
        loss = model.objective(batch_x, free_states, nudged_states, beta=config.beta)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite EP objective encountered during training")
        loss.backward()
        optimizer.step()
        epoch_loss_sum += float(loss.detach()) * int(batch_x.shape[0])
    return epoch_loss_sum / num_train


def train_wine_ep(
    config: WineConfig,
    output_dir: Path | None = None,
    sampler: Any = None,
) -> dict[str, Any]:
    """Train and evaluate Equilibrium Propagation on UCI Wine."""
    validate_config(config)
    _ensure_clean_output_dir(output_dir)

    splits = load_wine_splits(
        test_size=config.test_size,
        val_size=config.val_size,
        split_seed=config.split_seed,
        include_test=not config.validation_only,
    )
    model = build_model(config.hidden, config.seed)
    active_sampler = build_sampler(config) if sampler is None else sampler
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    rng = np.random.default_rng(config.seed)

    started = time.perf_counter()
    initial_train = evaluate_split(model, active_sampler, splits.train_x, splits.train_y)
    initial_val = evaluate_split(model, active_sampler, splits.val_x, splits.val_y)

    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_state = {name: param.detach().clone() for name, param in model.state_dict().items()}
    history: list[EpochRecord] = []

    for epoch in range(1, config.epochs + 1):
        mean_loss = _run_training_epoch(
            model, active_sampler, optimizer, splits, config, rng
        )
        train_metrics = evaluate_split(model, active_sampler, splits.train_x, splits.train_y)
        val_metrics = evaluate_split(model, active_sampler, splits.val_x, splits.val_y)
        history.append(
            EpochRecord(
                epoch=epoch,
                train_loss=mean_loss,
                train_accuracy=train_metrics.accuracy,
                val_accuracy=val_metrics.accuracy,
                val_macro_f1=val_metrics.macro_f1,
            )
        )
        score = (val_metrics.accuracy, val_metrics.macro_f1)
        if score >= best_score:
            best_score = score
            best_epoch = epoch
            best_state = {
                name: param.detach().clone() for name, param in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    final_train = evaluate_split(model, active_sampler, splits.train_x, splits.train_y)
    final_val = evaluate_split(model, active_sampler, splits.val_x, splits.val_y)
    final_test = (
        None
        if splits.test_x is None or splits.test_y is None
        else evaluate_split(model, active_sampler, splits.test_x, splits.test_y)
    )
    elapsed_seconds = time.perf_counter() - started
    baseline = evaluate_logreg_baseline(splits)

    summary: dict[str, Any] = {
        "dataset": "sklearn.datasets.load_wine",
        "layer_sizes": list(model.layer_sizes),
        "config": asdict(config),
        "n_train": int(splits.train_x.shape[0]),
        "n_val": int(splits.val_x.shape[0]),
        "n_test": 0 if splits.test_x is None else int(splits.test_x.shape[0]),
        "best_epoch": best_epoch,
        "initial_train": asdict(initial_train),
        "initial_val": asdict(initial_val),
        "final_train": asdict(final_train),
        "final_val": asdict(final_val),
        "logreg_baseline": baseline,
        "elapsed_seconds": float(elapsed_seconds),
        "solve_calls": _solve_calls(active_sampler),
        "history": [asdict(record) for record in history],
    }
    if final_test is not None:
        summary["final_test"] = asdict(final_test)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_checkpoint(
            output_dir / "checkpoint.pt",
            {
                "config": asdict(config),
                "best_epoch": best_epoch,
                "state_dict": best_state,
            },
        )
        _write_json(output_dir / "summary.json", summary)

    return summary


def evaluate_checkpoint(
    checkpoint_path: Path,
    output_dir: Path | None = None,
    sampler_override: Any = None,
    validation_only: bool = False,
) -> dict[str, Any]:
    """Restore a saved checkpoint and evaluate it on the matching Wine split."""
    _ensure_clean_output_dir(output_dir)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = WineConfig(**checkpoint["config"])
    validate_config(config)

    include_test = not (validation_only or config.validation_only)
    splits = load_wine_splits(
        test_size=config.test_size,
        val_size=config.val_size,
        split_seed=config.split_seed,
        include_test=include_test,
    )
    model = build_model(config.hidden, config.seed)
    model.load_state_dict(checkpoint["state_dict"])
    active_sampler = build_sampler(config) if sampler_override is None else sampler_override

    train_metrics = evaluate_split(model, active_sampler, splits.train_x, splits.train_y)
    val_metrics = evaluate_split(model, active_sampler, splits.val_x, splits.val_y)
    result: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "best_epoch": int(checkpoint["best_epoch"]),
        "n_train": int(splits.train_x.shape[0]),
        "n_val": int(splits.val_x.shape[0]),
        "n_test": 0 if splits.test_x is None else int(splits.test_x.shape[0]),
        "train": asdict(train_metrics),
        "val": asdict(val_metrics),
        "solve_calls": _solve_calls(active_sampler),
    }
    if splits.test_x is not None and splits.test_y is not None:
        result["test"] = asdict(evaluate_split(model, active_sampler, splits.test_x, splits.test_y))

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / "evaluation.json", result)

    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for UCI Wine Equilibrium Propagation."""
    parser = argparse.ArgumentParser(
        description="Offline pure-CPU Equilibrium Propagation example on UCI Wine."
    )
    parser.add_argument("--hidden", type=int, default=8, help="Hidden layer spin width.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=0.05, help="SGD learning rate.")
    parser.add_argument("--beta", type=float, default=1.5, help="Nudging coefficient.")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="L2 weight decay.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out test fraction.")
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Validation fraction drawn from the train+val split.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Model and batch-shuffle seed.")
    parser.add_argument("--split-seed", type=int, default=42, help="Stratified split seed.")
    parser.add_argument(
        "--sampler",
        choices=("exact", "sa"),
        default="exact",
        help="Ising solver: exact enumerator (default) or Kaiwu SA.",
    )
    parser.add_argument(
        "--sa-iterations",
        type=int,
        default=50,
        help="SA iterations per temperature when --sampler sa is selected.",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Skip test split evaluation during training or checkpoint evaluation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional empty/new directory to save summary.json and checkpoint.pt.",
    )
    parser.add_argument(
        "--evaluate",
        type=Path,
        default=None,
        help="Evaluate a saved checkpoint.pt instead of training.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for training or evaluating UCI Wine EP classification."""
    args = parse_args(argv)
    if args.evaluate is not None:
        result = evaluate_checkpoint(
            checkpoint_path=args.evaluate,
            output_dir=args.output_dir,
            validation_only=args.validation_only,
        )
        line = (
            f"EP Wine evaluation (best_epoch={result['best_epoch']}): "
            f"train_acc={result['train']['accuracy']:.2%}, "
            f"val_acc={result['val']['accuracy']:.2%} (F1={result['val']['macro_f1']:.4f})"
        )
        if "test" in result:
            line += (
                f", test_acc={result['test']['accuracy']:.2%} "
                f"(F1={result['test']['macro_f1']:.4f})"
            )
        print(line)
        return

    config = WineConfig(
        hidden=args.hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        beta=args.beta,
        weight_decay=args.weight_decay,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
        split_seed=args.split_seed,
        sampler=args.sampler,
        sa_iterations=args.sa_iterations,
        validation_only=args.validation_only,
    )
    try:
        summary = train_wine_ep(config, output_dir=args.output_dir)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error

    baseline = summary["logreg_baseline"]
    line = (
        f"EP Wine ({summary['n_train']}/{summary['n_val']}/{summary['n_test']} split, "
        f"best_epoch={summary['best_epoch']}, {summary['elapsed_seconds']:.2f}s): "
        f"init_val={summary['initial_val']['accuracy']:.2%}, "
        f"train={summary['final_train']['accuracy']:.2%}, "
        f"val={summary['final_val']['accuracy']:.2%} (F1={summary['final_val']['macro_f1']:.4f})"
    )
    if "final_test" in summary:
        line += (
            f", test={summary['final_test']['accuracy']:.2%} "
            f"(F1={summary['final_test']['macro_f1']:.4f})"
        )
    line += f" | LogReg val={baseline['val_accuracy']:.2%}"
    if "test_accuracy" in baseline:
        line += f", test={baseline['test_accuracy']:.2%}"
    if summary["solve_calls"] is not None:
        line += f" | solve_calls={summary['solve_calls']}"
    print(line)


if __name__ == "__main__":
    main()

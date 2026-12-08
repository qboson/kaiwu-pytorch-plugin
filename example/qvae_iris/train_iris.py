# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""UCI Iris representation learning and reconstruction with QVAE.

This offline pure-CPU example subclasses :class:`QVAE` with an MLP encoder and
decoder plus a :class:`RestrictedBoltzmannMachine` prior trained on the bundled
``sklearn.datasets.load_iris`` dataset (150 samples, 4 continuous features,
3 species). Features are standardized strictly from the training split to avoid
data leakage. Both reconstruction quality, RBM prior sampling, and downstream
linear-probe / clustering metrics are reported against classical PCA and
LogisticRegression references.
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
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

import kaiwu.classical
from kaiwu.torch_plugin import QVAE, RestrictedBoltzmannMachine

INPUT_DIM = 4
NUM_CLASSES = 3


@dataclass(frozen=True)
class IrisQVAEModelConfig:
    """Model hyperparameter container passed to :class:`QVAE`."""

    num_latent_units: int = 10
    loss_type: str = "mse"
    dist_beta: float = 5.0
    kl_beta: float = 0.01
    weight_decay: float = 1e-4
    sampler_type: str = "exact"


@dataclass(frozen=True)
class IrisRunConfig:
    """Full CLI and training configuration for UCI Iris QVAE."""

    hidden_dim: int = 32
    num_latent_units: int = 10
    epochs: int = 150
    lr: float = 0.02
    dist_beta: float = 5.0
    kl_beta: float = 0.01
    weight_decay: float = 1e-4
    test_size: float = 0.2
    val_size: float = 0.25
    seed: int = 42
    split_seed: int = 42
    sampler: str = "exact"
    sa_iterations: int = 50
    num_samples: int = 64
    temperature: float = 1.0
    max_exact_spins: int = 14
    validation_only: bool = False


@dataclass(frozen=True)
class IrisDatasetSplits:
    """Leakage-free stratified train/validation/test splits for UCI Iris."""

    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor | None
    test_y: torch.Tensor | None
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    scaler_mean: list[float]
    scaler_scale: list[float]


@dataclass(frozen=True)
class EpochRecord:
    """Per-epoch training loss and validation reconstruction tracking record."""

    epoch: int
    total_loss: float
    recon_loss: float
    kl_loss: float
    val_mse: float


class ExactBoltzmannSampler:
    """Exact Boltzmann Ising sampler enumerating all ``2^n`` ``+/-1`` states.

    For compact RBM latent priors (default ``10`` spins = 1,024 states),
    exhaustive evaluation computes exact Boltzmann probabilities
    ``exp(-E / T)`` and draws ``num_samples`` spin configurations with
    auxiliary spin ``+1`` appended last, requiring no external solver license.
    """

    def __init__(
        self,
        num_samples: int = 64,
        temperature: float = 1.0,
        seed: int = 42,
        max_spins: int = 14,
    ) -> None:
        if int(num_samples) < 1:
            raise ValueError("num_samples must be >= 1")
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be finite and > 0")
        if int(max_spins) < 2:
            raise ValueError("max_spins must be >= 2")
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.max_spins = int(max_spins)
        self._rng = np.random.default_rng(int(seed))
        self._cache: dict[int, np.ndarray] = {}
        self.solve_calls = 0

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Sample ``(num_samples, n + 1)`` spin rows from the Boltzmann distribution."""
        matrix = np.asarray(ising_mat, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 3:
            raise ValueError(f"ising_mat must be square with size >= 3, got {matrix.shape}")
        num_spins = int(matrix.shape[0]) - 1
        if num_spins > self.max_spins:
            raise ValueError(
                f"exact sampler supports at most {self.max_spins} spins, got {num_spins}; "
                "use --sampler sa or reduce --latent"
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
        scaled = -(energies - float(np.min(energies))) / self.temperature
        weights = np.exp(scaled)
        probs = weights / float(np.sum(weights))
        indices = self._rng.choice(len(candidates), size=self.num_samples, replace=True, p=probs)
        return candidates[indices].copy()

    def reset_calls(self) -> None:
        """Reset the solver invocation counter to zero."""
        self.solve_calls = 0


def validate_config(config: IrisRunConfig) -> None:
    """Validate configuration parameters before creating files or loading data."""
    int_checks = (
        ("hidden_dim", config.hidden_dim, 1),
        ("num_latent_units", config.num_latent_units, 2),
        ("epochs", config.epochs, 1),
        ("sa_iterations", config.sa_iterations, 1),
        ("num_samples", config.num_samples, 1),
        ("max_exact_spins", config.max_exact_spins, 2),
    )
    for name, value, minimum in int_checks:
        if int(value) < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if not math.isfinite(config.lr) or config.lr <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {config.lr}")
    if not math.isfinite(config.dist_beta) or config.dist_beta <= 0.0:
        raise ValueError(f"dist_beta must be finite and > 0, got {config.dist_beta}")
    if not math.isfinite(config.kl_beta) or config.kl_beta < 0.0:
        raise ValueError(f"kl_beta must be finite and >= 0, got {config.kl_beta}")
    if not math.isfinite(config.weight_decay) or config.weight_decay < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0, got {config.weight_decay}")
    if not math.isfinite(config.temperature) or config.temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {config.temperature}")
    if not 0.0 < config.test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {config.test_size}")
    if not 0.0 < config.val_size < 1.0:
        raise ValueError(f"val_size must be in (0, 1), got {config.val_size}")
    if config.seed < 0 or config.split_seed < 0:
        raise ValueError("seed and split_seed must be >= 0")
    if config.sampler not in ("exact", "sa"):
        raise ValueError(f"sampler must be 'exact' or 'sa', got {config.sampler!r}")
    if config.sampler == "exact" and int(config.num_latent_units) > int(config.max_exact_spins):
        raise ValueError(
            f"latent={config.num_latent_units} exceeds max_exact_spins="
            f"{config.max_exact_spins}; use --sampler sa or reduce --latent"
        )


def load_iris_splits(
    test_size: float = 0.2,
    val_size: float = 0.25,
    split_seed: int = 42,
    include_test: bool = True,
) -> IrisDatasetSplits:
    """Load UCI Iris and perform a leakage-free stratified split and scaling."""
    dataset = load_iris()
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

    return IrisDatasetSplits(
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
        feature_names=feature_names,
        target_names=target_names,
        scaler_mean=[float(val) for val in scaler.mean_],
        scaler_scale=[float(val) for val in scaler.scale_],
    )


def build_sampler(config: IrisRunConfig, seed: int | None = None) -> Any:
    """Instantiate the configured Ising sampler ('exact' or 'sa')."""
    effective_seed = config.seed if seed is None else int(seed)
    if config.sampler == "exact":
        return ExactBoltzmannSampler(
            num_samples=config.num_samples,
            temperature=config.temperature,
            seed=effective_seed,
            max_spins=config.max_exact_spins,
        )
    if config.sampler == "sa":
        return kaiwu.classical.SimulatedAnnealingOptimizer(
            initial_temperature=10.0,
            alpha=0.9,
            cutoff_temperature=0.01,
            iterations_per_t=int(config.sa_iterations),
            size_limit=int(config.num_samples),
            rand_seed=effective_seed,
            process_num=1,
        )
    raise ValueError(f"unsupported sampler: {config.sampler!r}")


class IrisQVAE(QVAE):
    """Compact CPU QVAE with MLP encoder/decoder and RBM latent prior."""

    def __init__(self, run_config: IrisRunConfig, sampler: Any = None) -> None:
        self.run_config = run_config
        model_cfg = IrisQVAEModelConfig(
            num_latent_units=run_config.num_latent_units,
            loss_type="mse",
            dist_beta=run_config.dist_beta,
            kl_beta=run_config.kl_beta,
            weight_decay=run_config.weight_decay,
            sampler_type=run_config.sampler,
        )
        super().__init__(
            input_dimension=INPUT_DIM,
            activation_fct=nn.Tanh(),
            config=model_cfg,
            sampler=sampler,
            sampler_type=run_config.sampler,
        )

    def _create_encoder(self) -> nn.Module:
        return nn.Sequential(
            nn.Linear(self._input_dimension, self.run_config.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.run_config.hidden_dim, self.config.num_latent_units),
        )

    def _create_decoder(self) -> nn.Module:
        return nn.Sequential(
            nn.Linear(self.config.num_latent_units, self.run_config.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.run_config.hidden_dim, self._input_dimension),
        )

    def _create_bm(self) -> nn.Module:
        half = self.config.num_latent_units // 2
        return RestrictedBoltzmannMachine(
            num_visible=half,
            num_hidden=self.config.num_latent_units - half,
            device=torch.device("cpu"),
        )

    def _create_sampler(self, sampler_type: str) -> Any:
        if sampler_type != self.run_config.sampler:
            raise ValueError(f"unexpected sampler_type {sampler_type!r}")
        return build_sampler(self.run_config)


def build_model(config: IrisRunConfig, sampler: Any = None) -> IrisQVAE:
    """Build a deterministic CPU :class:`IrisQVAE` instance."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(config.seed))
        return IrisQVAE(run_config=config, sampler=sampler)


def evaluate_reconstruction(
    model: IrisQVAE, features: torch.Tensor, seed: int = 0
) -> dict[str, float]:
    """Evaluate deterministic reconstruction MSE, R^2, and RBM energy on one split."""
    model.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        with torch.no_grad():
            recon_x, _, _, _ = model(features)
            mse = float(torch.mean((recon_x - features) ** 2).item())
            variance = float(torch.var(features, unbiased=False).item())
            r2_score = 1.0 - (mse / variance if variance > 0.0 else 0.0)
            mean_energy = float(model.energy(features).mean().item())
    return {
        "mse": mse,
        "r2": float(r2_score),
        "mean_energy": mean_energy,
    }


def extract_latent_features(model: IrisQVAE, features: torch.Tensor) -> np.ndarray:
    """Extract deterministic encoder latent logits ``q`` for downstream probes."""
    model.eval()
    with torch.no_grad():
        return model.encoder(features).cpu().numpy()


def evaluate_downstream_and_baselines(
    model: IrisQVAE,
    splits: IrisDatasetSplits,
    seed: int,
) -> dict[str, Any]:
    """Evaluate downstream latent probes/clustering against PCA & raw LogReg."""
    q_train = extract_latent_features(model, splits.train_x)
    q_val = extract_latent_features(model, splits.val_x)

    latent_clf = LogisticRegression(max_iter=1000, random_state=0)
    latent_clf.fit(q_train, splits.train_y.numpy())
    val_latent_pred = latent_clf.predict(q_val)

    raw_clf = LogisticRegression(max_iter=1000, random_state=0)
    raw_clf.fit(splits.train_x.numpy(), splits.train_y.numpy())
    val_raw_pred = raw_clf.predict(splits.val_x.numpy())

    pca = PCA(n_components=2).fit(splits.train_x.numpy())
    val_pca_recon = pca.inverse_transform(pca.transform(splits.val_x.numpy()))
    val_pca_mse = float(np.mean((val_pca_recon - splits.val_x.numpy()) ** 2))

    val_clusters = KMeans(n_clusters=NUM_CLASSES, n_init=10, random_state=seed).fit_predict(q_val)
    result: dict[str, Any] = {
        "latent_probe_val_acc": float(np.mean(val_latent_pred == splits.val_y.numpy())),
        "latent_probe_val_f1": float(
            f1_score(splits.val_y.numpy(), val_latent_pred, average="macro")
        ),
        "raw_logreg_val_acc": float(np.mean(val_raw_pred == splits.val_y.numpy())),
        "pca_2d_val_mse": val_pca_mse,
        "latent_val_ari": float(adjusted_rand_score(splits.val_y.numpy(), val_clusters)),
    }

    if splits.test_x is not None and splits.test_y is not None:
        q_test = extract_latent_features(model, splits.test_x)
        test_latent_pred = latent_clf.predict(q_test)
        test_raw_pred = raw_clf.predict(splits.test_x.numpy())
        test_pca_recon = pca.inverse_transform(pca.transform(splits.test_x.numpy()))
        test_clusters = KMeans(n_clusters=NUM_CLASSES, n_init=10, random_state=seed).fit_predict(
            q_test
        )
        result["latent_probe_test_acc"] = float(np.mean(test_latent_pred == splits.test_y.numpy()))
        result["latent_probe_test_f1"] = float(
            f1_score(splits.test_y.numpy(), test_latent_pred, average="macro")
        )
        result["raw_logreg_test_acc"] = float(np.mean(test_raw_pred == splits.test_y.numpy()))
        result["pca_2d_test_mse"] = float(
            np.mean((test_pca_recon - splits.test_x.numpy()) ** 2)
        )
        result["latent_test_ari"] = float(
            adjusted_rand_score(splits.test_y.numpy(), test_clusters)
        )
    return result


def sample_from_prior(model: IrisQVAE) -> dict[str, Any]:
    """Generate synthetic Iris feature statistics from the trained RBM prior."""
    model.eval()
    with torch.no_grad():
        latent_samples = model.bm.sample(model.sampler)
        decoded = model.decoder(latent_samples)
        arr = decoded.cpu().numpy()
    return {
        "num_samples": int(arr.shape[0]),
        "feature_mean": [float(val) for val in np.mean(arr, axis=0)],
        "feature_std": [float(val) for val in np.std(arr, axis=0)],
    }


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
    model: IrisQVAE,
    optimizer: torch.optim.Optimizer,
    train_x: torch.Tensor,
    val_x: torch.Tensor,
    epoch: int,
    eval_seed: int,
) -> EpochRecord:
    """Execute one full-batch QVAE optimization step and evaluate validation MSE."""
    model.train()
    optimizer.zero_grad()
    recon_x, posterior, _, _ = model(train_x)
    total_loss = model.loss(train_x, recon_x, posterior)
    if not torch.isfinite(total_loss):
        raise RuntimeError("non-finite QVAE total_loss encountered during training")
    total_loss.backward()
    optimizer.step()

    val_metrics = evaluate_reconstruction(model, val_x, seed=eval_seed)
    return EpochRecord(
        epoch=epoch,
        total_loss=float(total_loss.detach().item()),
        recon_loss=float(model.last_recon_loss.item()),
        kl_loss=float(model.last_kl_loss.item()),
        val_mse=val_metrics["mse"],
    )


def train_iris_qvae(
    config: IrisRunConfig,
    output_dir: Path | None = None,
    sampler: Any = None,
) -> dict[str, Any]:
    """Train and evaluate QVAE representation learning on UCI Iris."""
    validate_config(config)
    _ensure_clean_output_dir(output_dir)

    splits = load_iris_splits(
        test_size=config.test_size,
        val_size=config.val_size,
        split_seed=config.split_seed,
        include_test=not config.validation_only,
    )
    model = build_model(config, sampler=sampler)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    started = time.perf_counter()
    initial_train = evaluate_reconstruction(model, splits.train_x, seed=config.seed)
    initial_val = evaluate_reconstruction(model, splits.val_x, seed=config.seed)
    initial_test = (
        None
        if splits.test_x is None
        else evaluate_reconstruction(model, splits.test_x, seed=config.seed)
    )

    best_val_mse = float("inf")
    best_epoch = 0
    best_state = {name: param.detach().clone() for name, param in model.state_dict().items()}
    history: list[EpochRecord] = []

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(config.seed))
        for epoch in range(1, config.epochs + 1):
            record = _run_training_epoch(
                model, optimizer, splits.train_x, splits.val_x, epoch, config.seed
            )
            history.append(record)
            if record.val_mse <= best_val_mse:
                best_val_mse = record.val_mse
                best_epoch = epoch
                best_state = {
                    name: param.detach().clone() for name, param in model.state_dict().items()
                }

    model.load_state_dict(best_state)
    final_train = evaluate_reconstruction(model, splits.train_x, seed=config.seed)
    final_val = evaluate_reconstruction(model, splits.val_x, seed=config.seed)
    final_test = (
        None
        if splits.test_x is None
        else evaluate_reconstruction(model, splits.test_x, seed=config.seed)
    )
    downstream = evaluate_downstream_and_baselines(model, splits, seed=config.seed)
    prior_summary = sample_from_prior(model)
    elapsed_seconds = time.perf_counter() - started

    summary: dict[str, Any] = {
        "dataset": "sklearn.datasets.load_iris",
        "config": asdict(config),
        "n_train": int(splits.train_x.shape[0]),
        "n_val": int(splits.val_x.shape[0]),
        "n_test": 0 if splits.test_x is None else int(splits.test_x.shape[0]),
        "best_epoch": best_epoch,
        "initial_train": initial_train,
        "initial_val": initial_val,
        "final_train": final_train,
        "final_val": final_val,
        "downstream": downstream,
        "prior_generation": prior_summary,
        "elapsed_seconds": float(elapsed_seconds),
        "solve_calls": _solve_calls(model.sampler),
        "history": [asdict(item) for item in history],
    }
    if initial_test is not None and final_test is not None:
        summary["initial_test"] = initial_test
        summary["final_test"] = final_test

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
    """Restore a saved checkpoint and evaluate reconstruction & downstream quality."""
    _ensure_clean_output_dir(output_dir)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = IrisRunConfig(**checkpoint["config"])
    validate_config(config)

    include_test = not (validation_only or config.validation_only)
    splits = load_iris_splits(
        test_size=config.test_size,
        val_size=config.val_size,
        split_seed=config.split_seed,
        include_test=include_test,
    )
    model = build_model(config, sampler=sampler_override)
    model.load_state_dict(checkpoint["state_dict"])

    result: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "best_epoch": int(checkpoint["best_epoch"]),
        "n_train": int(splits.train_x.shape[0]),
        "n_val": int(splits.val_x.shape[0]),
        "n_test": 0 if splits.test_x is None else int(splits.test_x.shape[0]),
        "train": evaluate_reconstruction(model, splits.train_x, seed=config.seed),
        "val": evaluate_reconstruction(model, splits.val_x, seed=config.seed),
        "downstream": evaluate_downstream_and_baselines(model, splits, seed=config.seed),
        "solve_calls": _solve_calls(model.sampler),
    }
    if splits.test_x is not None:
        result["test"] = evaluate_reconstruction(model, splits.test_x, seed=config.seed)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / "evaluation.json", result)

    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for UCI Iris QVAE representation learning."""
    parser = argparse.ArgumentParser(
        description="Offline pure-CPU QVAE representation learning example on UCI Iris."
    )
    parser.add_argument("--hidden", type=int, default=32, help="MLP hidden width.")
    parser.add_argument("--latent", type=int, default=10, help="Number of latent RBM units.")
    parser.add_argument("--epochs", type=int, default=150, help="Training epochs.")
    parser.add_argument("--lr", type=float, default=0.02, help="Adam learning rate.")
    parser.add_argument("--dist-beta", type=float, default=5.0, help="Smoothing beta.")
    parser.add_argument("--kl-beta", type=float, default=0.01, help="KL divergence weight.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="BM L2 weight decay.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out test fraction.")
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.25,
        help="Validation fraction drawn from the train+val split.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Model and sampler random seed.")
    parser.add_argument("--split-seed", type=int, default=42, help="Stratified split seed.")
    parser.add_argument(
        "--sampler",
        choices=("exact", "sa"),
        default="exact",
        help="Boltzmann sampler: exact enumerator (default) or Kaiwu SA.",
    )
    parser.add_argument(
        "--sa-iterations",
        type=int,
        default=50,
        help="SA iterations per temperature when --sampler sa is selected.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=64,
        help="Negative-phase spin samples drawn per Ising solve.",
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
    """CLI entrypoint for training or evaluating UCI Iris QVAE."""
    args = parse_args(argv)
    if args.evaluate is not None:
        try:
            result = evaluate_checkpoint(
                checkpoint_path=args.evaluate,
                output_dir=args.output_dir,
                validation_only=args.validation_only,
            )
        except ValueError as error:
            raise SystemExit(f"error: {error}") from error
        downstream = result["downstream"]
        line = (
            f"QVAE Iris evaluation (best_epoch={result['best_epoch']}): "
            f"val_mse={result['val']['mse']:.4f}, "
            f"probe_val={downstream['latent_probe_val_acc']:.2%}"
        )
        if "test" in result:
            line += (
                f", test_mse={result['test']['mse']:.4f}, "
                f"probe_test={downstream['latent_probe_test_acc']:.2%}"
            )
        print(line)
        return

    config = IrisRunConfig(
        hidden_dim=args.hidden,
        num_latent_units=args.latent,
        epochs=args.epochs,
        lr=args.lr,
        dist_beta=args.dist_beta,
        kl_beta=args.kl_beta,
        weight_decay=args.weight_decay,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
        split_seed=args.split_seed,
        sampler=args.sampler,
        sa_iterations=args.sa_iterations,
        num_samples=args.num_samples,
        validation_only=args.validation_only,
    )
    try:
        summary = train_iris_qvae(config, output_dir=args.output_dir)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error

    downstream = summary["downstream"]
    line = (
        f"QVAE Iris ({summary['n_train']}/{summary['n_val']}/{summary['n_test']} split, "
        f"best_epoch={summary['best_epoch']}, {summary['elapsed_seconds']:.2f}s): "
        f"val_mse={summary['initial_val']['mse']:.4f}->{summary['final_val']['mse']:.4f}, "
        f"probe_val={downstream['latent_probe_val_acc']:.2%}"
    )
    if "final_test" in summary:
        line += (
            f", test_mse={summary['initial_test']['mse']:.4f}->"
            f"{summary['final_test']['mse']:.4f} "
            f"(PCA2D={downstream['pca_2d_test_mse']:.4f}), "
            f"probe_test={downstream['latent_probe_test_acc']:.2%} "
            f"(raw_LogReg={downstream['raw_logreg_test_acc']:.2%}), "
            f"ARI={downstream['latent_test_ari']:.4f}, "
            f"energy={summary['final_test']['mean_energy']:.4f}"
        )
    if summary["solve_calls"] is not None:
        line += f" | solve_calls={summary['solve_calls']}"
    print(line)


if __name__ == "__main__":
    main()

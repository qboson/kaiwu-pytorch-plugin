"""Continuous-feature anomaly detection with Gaussian-Bernoulli RBM (GBRBM).

This example demonstrates how to train a
``GaussianBernoulliRestrictedBoltzmannMachine`` on continuous tabular features
using Kaiwu SDK samplers (Simulated Annealing / CIM) or Gibbs sampling, and
score anomalies via both analytical marginal free energy and reconstruction
error.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from kaiwu.classical import SimulatedAnnealingOptimizer
from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class ExperimentConfig:
    """Configuration for the GBRBM anomaly detection experiment."""

    num_hidden: int = 16
    epochs: int = 40
    batch_size: int = 32
    learning_rate: float = 5e-3
    weight_decay: float = 1e-4
    sampler_type: str = "gibbs"
    gibbs_steps: int = 5
    gibbs_burnin: int = 2
    seed: int = 42
    test_normal_ratio: float = 0.25
    output_dir: str = "example/gbrbm_anomaly_detection/outputs"
    save_plot: bool = True


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible training and evaluation."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_anomaly_dataset(
    test_normal_ratio: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare continuous tabular data for one-class anomaly detection.

    Benign samples (target == 1 in sklearn breast_cancer) are treated as normal
    data (label 0), and malignant samples (target == 0) are treated as
    anomalies (label 1). The scaler is fitted strictly on normal training data.

    Returns:
        Tuple of ``(x_train_normal, x_test, y_test)`` where ``y_test`` has 0
        for normal samples and 1 for anomalies.
    """
    dataset = load_breast_cancer()
    features = dataset.data.astype(np.float32)
    is_anomaly = (dataset.target == 0).astype(np.int64)

    normal_features = features[is_anomaly == 0]
    anomaly_features = features[is_anomaly == 1]

    x_train_raw, x_test_normal_raw = train_test_split(
        normal_features,
        test_size=test_normal_ratio,
        random_state=seed,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw).astype(np.float32)
    x_test_normal = scaler.transform(x_test_normal_raw).astype(np.float32)
    x_test_anomaly = scaler.transform(anomaly_features).astype(np.float32)

    x_test = np.vstack([x_test_normal, x_test_anomaly])
    y_test = np.concatenate(
        [
            np.zeros(len(x_test_normal), dtype=np.int64),
            np.ones(len(x_test_anomaly), dtype=np.int64),
        ]
    )
    return x_train, x_test, y_test


def build_sampler(sampler_type: str):
    """Build the requested Kaiwu sampler backend."""
    mode = sampler_type.lower()
    if mode == "sa":
        return SimulatedAnnealingOptimizer(
            initial_temperature=50.0,
            alpha=0.95,
            cutoff_temperature=0.1,
            iterations_per_t=5,
            size_limit=16,
        )
    if mode == "gibbs":
        return None
    raise ValueError(f"Unsupported sampler_type: {sampler_type}. Use 'sa' or 'gibbs'.")


def train_gbrbm(
    x_train: np.ndarray,
    config: ExperimentConfig,
) -> Tuple[GaussianBernoulliRestrictedBoltzmannMachine, Dict[str, List[float]]]:
    """Train a GBRBM on normal continuous samples."""
    set_seed(config.seed)
    device = torch.device("cpu")
    num_visible = x_train.shape[1]

    model = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=num_visible,
        num_hidden=config.num_hidden,
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    sampler = build_sampler(config.sampler_type)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train)),
        batch_size=config.batch_size,
        shuffle=True,
    )

    history: Dict[str, List[float]] = {
        "epoch": [],
        "objective": [],
        "recon_mse": [],
    }

    for epoch in range(1, config.epochs + 1):
        epoch_obj = 0.0
        epoch_mse = 0.0
        num_batches = 0

        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            pos_energy = model.positive_phase_energy_expectation(batch_x).mean()

            with torch.no_grad():
                if sampler is not None:
                    neg_samples = model.sample(sampler)
                else:
                    neg_samples = model.gibbs_sample(
                        n_step=config.gibbs_steps,
                        n_burnin=config.gibbs_burnin,
                        s_gaussian=batch_x,
                    )

            neg_energy = model.energy(neg_samples.detach(), enable_grad=True).mean()
            loss = pos_energy - neg_energy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            with torch.no_grad():
                model.log_var.clamp_(min=-2.0, max=2.0)
                hidden_all = model.infer_from_gaussian(batch_x, binarize=False)
                hidden_probs = hidden_all[:, num_visible:]
                recon_all = model.infer_from_bernoulli(hidden_probs, no_random=True)
                recon_x = recon_all[:, :num_visible]
                mse = torch.mean((batch_x - recon_x) ** 2).item()

            epoch_obj += float(loss.item())
            epoch_mse += mse
            num_batches += 1

        avg_obj = epoch_obj / max(num_batches, 1)
        avg_mse = epoch_mse / max(num_batches, 1)
        history["epoch"].append(epoch)
        history["objective"].append(avg_obj)
        history["recon_mse"].append(avg_mse)

        if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
            print(
                f"Epoch {epoch:02d}/{config.epochs:02d} | "
                f"CD Objective: {avg_obj:+.4f} | Recon MSE: {avg_mse:.4f}"
            )

    return model, history


def score_samples(
    model: GaussianBernoulliRestrictedBoltzmannMachine,
    x_data: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute anomaly scores using marginal free energy and reconstruction MSE."""
    num_visible = x_data.shape[1]
    x_tensor = torch.from_numpy(x_data.astype(np.float32))

    with torch.no_grad():
        energy_scores = model.marginal_energy(x_tensor).cpu().numpy()
        hidden_all = model.infer_from_gaussian(x_tensor, binarize=False)
        hidden_probs = hidden_all[:, num_visible:]
        recon_all = model.infer_from_bernoulli(hidden_probs, no_random=True)
        recon_x = recon_all[:, :num_visible]
        recon_mse = torch.mean((x_tensor - recon_x) ** 2, dim=-1).cpu().numpy()

    return {
        "marginal_energy": energy_scores,
        "recon_mse": recon_mse,
    }


def evaluate_anomaly_detection(
    model: GaussianBernoulliRestrictedBoltzmannMachine,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate ROC-AUC and PR-AUC for marginal energy and reconstruction error."""
    scores = score_samples(model, x_test)
    metrics = {
        "energy_roc_auc": float(roc_auc_score(y_test, scores["marginal_energy"])),
        "energy_pr_auc": float(
            average_precision_score(y_test, scores["marginal_energy"])
        ),
        "recon_roc_auc": float(roc_auc_score(y_test, scores["recon_mse"])),
        "recon_pr_auc": float(average_precision_score(y_test, scores["recon_mse"])),
    }
    return metrics, scores


def plot_results(
    history: Dict[str, List[float]],
    scores: Dict[str, np.ndarray],
    y_test: np.ndarray,
    metrics: Dict[str, float],
    output_path: Path,
) -> Path:
    """Save training curve and anomaly score distribution plots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(history["epoch"], history["recon_mse"], marker="o", markersize=3)
    axes[0].set_title("GBRBM Training Reconstruction MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)

    energy = scores["marginal_energy"]
    axes[1].hist(
        energy[y_test == 0],
        bins=25,
        alpha=0.65,
        density=True,
        label="Normal",
    )
    axes[1].hist(
        energy[y_test == 1],
        bins=25,
        alpha=0.65,
        density=True,
        label="Anomaly",
    )
    axes[1].set_title(
        f"Marginal Free Energy (ROC-AUC = {metrics['energy_roc_auc']:.3f})"
    )
    axes[1].set_xlabel("Marginal Energy (Higher = More Anomalous)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_experiment(config: ExperimentConfig) -> Dict[str, float]:
    """Run the full training, evaluation, and optional plotting workflow."""
    x_train, x_test, y_test = load_anomaly_dataset(
        test_normal_ratio=config.test_normal_ratio,
        seed=config.seed,
    )
    print(
        f"Loaded continuous dataset: train_normal={len(x_train)}, "
        f"test_normal={int((y_test == 0).sum())}, "
        f"test_anomaly={int((y_test == 1).sum())}, features={x_train.shape[1]}"
    )

    model, history = train_gbrbm(x_train, config)
    metrics, scores = evaluate_anomaly_detection(model, x_test, y_test)

    print("\n--- Anomaly Detection Results ---")
    print(
        f"Marginal Free Energy | ROC-AUC: {metrics['energy_roc_auc']:.4f} | "
        f"PR-AUC: {metrics['energy_pr_auc']:.4f}"
    )
    print(
        f"Reconstruction MSE   | ROC-AUC: {metrics['recon_roc_auc']:.4f} | "
        f"PR-AUC: {metrics['recon_pr_auc']:.4f}"
    )

    if config.save_plot:
        out_file = Path(config.output_dir) / "gbrbm_anomaly_results.png"
        plot_results(history, scores, y_test, metrics, out_file)
        print(f"Saved visualization to: {out_file}")

    return metrics


def parse_args() -> ExperimentConfig:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Continuous-feature anomaly detection with GBRBM."
    )
    parser.add_argument("--hidden", type=int, default=16, help="Number of hidden units.")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=5e-3, help="Learning rate.")
    parser.add_argument(
        "--sampler",
        type=str,
        default="gibbs",
        choices=["sa", "gibbs"],
        help="Negative-phase sampler backend.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable saving output plots.",
    )
    args = parser.parse_args()
    return ExperimentConfig(
        num_hidden=args.hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        sampler_type=args.sampler,
        seed=args.seed,
        save_plot=not args.no_plot,
    )


if __name__ == "__main__":
    run_experiment(parse_args())

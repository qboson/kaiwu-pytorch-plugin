"""Offline pure-CPU MAIFS sparse regression feature-selection example.

This walkthrough wraps a compact linear regressor in ``FeatureSelectionWrapper``
with the built-in ``local_search`` QUBO solver and ``cardinality_k=3``. It
generates a synthetic 12-feature regression dataset where only three known
features carry true signal, runs ``fit_weights`` and ``update_mask`` offline
on CPU without external datasets or SDK license setup, and verifies exact
ground-truth support recovery.
"""

import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from kaiwu.torch_plugin import FeatureSelectionWrapper

CPU_DEVICE = torch.device("cpu")
TRUE_FEATURE_INDICES = (1, 4, 8)
TRUE_FEATURE_WEIGHTS = (3.0, -2.5, 2.0)


@dataclass
class SparseSelectionSummary:
    """Summary metrics returned by ``run_sparse_feature_selection``."""

    selected_indices: List[int]
    true_indices: List[int]
    exact_match: bool
    initial_mse: float
    final_mse: float


def build_sparse_regression_dataset(
    num_samples: int = 160,
    num_features: int = 12,
    noise_std: float = 0.05,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a synthetic sparse linear regression dataset on CPU.

    Args:
        num_samples: Number of regression samples to generate.
        num_features: Total number of input features.
        noise_std: Standard deviation of Gaussian observation noise.
        seed: Random seed controlling feature and noise generation.

    Returns:
        Tuple of ``(features, targets)`` tensors on CPU.

    Raises:
        ValueError: If sample count, feature count, or noise level is invalid.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")
    if num_features <= max(TRUE_FEATURE_INDICES):
        raise ValueError(
            f"num_features must exceed {max(TRUE_FEATURE_INDICES)}."
        )
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative.")

    generator = torch.Generator(device=CPU_DEVICE).manual_seed(seed)
    features = torch.randn(
        (num_samples, num_features),
        generator=generator,
        device=CPU_DEVICE,
        dtype=torch.float32,
    )
    true_weights = torch.zeros(
        (num_features, 1),
        device=CPU_DEVICE,
        dtype=torch.float32,
    )
    for feature_idx, weight in zip(TRUE_FEATURE_INDICES, TRUE_FEATURE_WEIGHTS):
        true_weights[feature_idx, 0] = weight

    noise = torch.randn(
        (num_samples, 1),
        generator=generator,
        device=CPU_DEVICE,
        dtype=torch.float32,
    )
    targets = features @ true_weights + noise_std * noise
    return features, targets


def _evaluate_mse(
    model: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    loss_fn: nn.Module,
) -> float:
    """Evaluate MSE loss on CPU without tracking gradients."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        mse_value = float(loss_fn(model(features), targets).item())
    model.train(was_training)
    return mse_value


def run_sparse_feature_selection(
    num_samples: int = 160,
    num_features: int = 12,
    noise_std: float = 0.05,
    train_epochs: int = 40,
    mask_update_epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 0.1,
    seed: int = 42,
) -> SparseSelectionSummary:
    """Train a masked linear regressor and recover true sparse feature support.

    Args:
        num_samples: Number of synthetic samples.
        num_features: Total number of input features.
        noise_std: Standard deviation of additive Gaussian noise.
        train_epochs: Number of weight-training epochs.
        mask_update_epochs: Epoch interval between QUBO mask updates.
        batch_size: Mini-batch size for SGD training.
        learning_rate: SGD learning rate.
        seed: Random seed for dataset generation and model initialization.

    Returns:
        Summary containing selected features, ground truth, and MSE metrics.

    Raises:
        ValueError: If optimization hyperparameters are not positive.
    """
    if train_epochs <= 0:
        raise ValueError("train_epochs must be positive.")
    if mask_update_epochs <= 0:
        raise ValueError("mask_update_epochs must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive.")

    torch.manual_seed(seed)
    features, targets = build_sparse_regression_dataset(
        num_samples=num_samples,
        num_features=num_features,
        noise_std=noise_std,
        seed=seed,
    )
    loader = DataLoader(
        TensorDataset(features, targets),
        batch_size=batch_size,
        shuffle=False,
    )

    base_model = nn.Linear(num_features, 1, bias=False).to(CPU_DEVICE)
    selector = FeatureSelectionWrapper(
        base_model,
        feature_dim=num_features,
        cardinality_k=len(TRUE_FEATURE_INDICES),
        solver="local_search",
        solver_kwargs={"max_iter": 1000},
        mask_update_epochs=mask_update_epochs,
    ).to(CPU_DEVICE)

    loss_fn = nn.MSELoss()
    initial_mse = _evaluate_mse(selector, features, targets, loss_fn)

    optimizer = torch.optim.SGD(selector.model.parameters(), lr=learning_rate)
    selector.fit_weights(loader, loss_fn, optimizer, train_epochs=train_epochs)
    if train_epochs < mask_update_epochs:
        selector.update_mask(loader, loss_fn)

    final_mse = _evaluate_mse(selector, features, targets, loss_fn)
    selected_indices = [int(idx) for idx in selector.selected_indices().tolist()]
    true_indices = list(TRUE_FEATURE_INDICES)
    return SparseSelectionSummary(
        selected_indices=selected_indices,
        true_indices=true_indices,
        exact_match=selected_indices == true_indices,
        initial_mse=initial_mse,
        final_mse=final_mse,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for the sparse regression walkthrough."""
    parser = argparse.ArgumentParser(
        description="Run the offline pure-CPU MAIFS sparse regression example."
    )
    parser.add_argument("--num-samples", type=int, default=160)
    parser.add_argument("--num-features", type=int, default=12)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--train-epochs", type=int, default=40)
    parser.add_argument("--mask-update-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> SparseSelectionSummary:
    """Run the sparse regression example from CLI arguments and print summary."""
    args = parse_args(argv)
    summary = run_sparse_feature_selection(
        num_samples=args.num_samples,
        num_features=args.num_features,
        noise_std=args.noise_std,
        train_epochs=args.train_epochs,
        mask_update_epochs=args.mask_update_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(
        f"selected={summary.selected_indices}, "
        f"true={summary.true_indices}, "
        f"exact_match={summary.exact_match}, "
        f"initial_mse={summary.initial_mse:.4f}, "
        f"final_mse={summary.final_mse:.4f}"
    )
    return summary


if __name__ == "__main__":
    main()

"""Recover three informative features with the offline MAIFS local solver.

From the repository root, install the project and run:
    python example/maifs_sparse_regression/run_sparse_regression.py

The example uses a synthetic training set and an independently generated test
set. It needs no dataset download, GPU, license activation, or remote solver.
"""

from __future__ import annotations

import argparse
import json
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from kaiwu.torch_plugin import FeatureSelectionWrapper

FEATURE_COUNT = 8
SIGNAL_FEATURES = (1, 3, 6)


def make_dataset(
    seed: int,
    sample_count: int = 256,
    noise_std: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate CPU examples with three known informative features.

    A private generator makes the data independent of the caller's random state.
    """
    if seed < 0 or seed > 2**64 - 1:
        raise ValueError("seed must be between 0 and 2**64 - 1")
    if sample_count < FEATURE_COUNT:
        raise ValueError(f"sample_count must be at least {FEATURE_COUNT}")
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and non-negative")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    inputs = torch.randn(sample_count, FEATURE_COUNT, generator=generator, device="cpu")
    weights = torch.tensor(
        [0.0, 2.0, 0.0, -1.5, 0.0, 0.0, 1.0, 0.0], device="cpu"
    )
    noise = noise_std * torch.randn(
        sample_count, 1, generator=generator, device="cpu"
    )
    targets = inputs @ weights[:, None] + noise
    return inputs, targets


def run_example(seed: int = 7) -> dict[str, object]:
    """Train, select three features, and evaluate on independent CPU data."""
    if seed >= 2**64 - 1:
        raise ValueError("seed must leave room for a separate test seed")
    train_inputs, train_targets = make_dataset(seed)
    test_inputs, test_targets = make_dataset(seed + 1)
    loader = DataLoader(
        TensorDataset(train_inputs, train_targets),
        batch_size=len(train_inputs),
        shuffle=False,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    )

    # Linear initializes weights randomly; restore the caller's RNG afterward.
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        model = nn.Linear(FEATURE_COUNT, 1, bias=False)
        nn.init.zeros_(model.weight)
        selector = FeatureSelectionWrapper(
            model,
            feature_dim=FEATURE_COUNT,
            cardinality_k=len(SIGNAL_FEATURES),
            solver="local_search",
        )
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(selector.model.parameters(), lr=0.1)
    with torch.no_grad():
        initial_mse = float(loss_fn(selector(test_inputs), test_targets))

    # Fit the dense model before estimating the mask, then refit selected weights.
    selector.fit_weights(loader, loss_fn, optimizer, train_epochs=30)
    selector.update_mask(loader, loss_fn)
    selector.fit_weights(loader, loss_fn, optimizer, train_epochs=20)
    with torch.no_grad():
        final_mse = float(loss_fn(selector(test_inputs), test_targets))

    return {
        "seed": seed,
        "solver": "local_search",
        "signal_features": list(SIGNAL_FEATURES),
        "selected_features": selector.selected_indices().tolist(),
        "initial_test_mse": initial_mse,
        "final_test_mse": final_mse,
    }


def main() -> None:
    """Print the selected features and held-out MSE as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7, help="non-negative data seed")
    args = parser.parse_args()
    print(json.dumps(run_example(args.seed), sort_keys=True))


if __name__ == "__main__":
    main()

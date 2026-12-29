"""Compare feature masks on matched training rows and a disjoint evaluation set.

Each solver reports its selected coordinates, training MSE (loss), and MSE on
the same held-out rows (holdout_loss). All rows share one synthetic signal.
"""

from __future__ import annotations

from copy import deepcopy
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
LOCAL_KAIWU_PACKAGE = str(SRC_ROOT / "kaiwu")
sys.path.insert(0, str(SRC_ROOT))

import kaiwu

kaiwu_search_path = list(getattr(kaiwu, "__path__", []))
if LOCAL_KAIWU_PACKAGE not in kaiwu_search_path:
    kaiwu_search_path.append(LOCAL_KAIWU_PACKAGE)
    kaiwu.__path__ = kaiwu_search_path

from feature_selection_datasets import (
    build_linear_regression_dataset,
)
from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu_license import _init_kaiwu_license_from_env

KAIWU_PROJECT_NO = "Your PROJECT NO"


def main() -> None:
    _init_kaiwu_license_from_env()
    dataset = build_linear_regression_dataset()
    loss_fn = nn.MSELoss()
    # Compare solvers on the same trained weights at the first mask update.
    initial_model = nn.Linear(dataset.feature_dim, 1, bias=False)
    train_epochs = 20
    order = torch.randperm(len(dataset.inputs), generator=torch.Generator().manual_seed(42))
    if len(order) < 2:
        raise ValueError("The comparison needs both training and held-out rows")
    holdout_count = max(1, len(order) // 5)
    train_ids, holdout_ids = order[holdout_count:], order[:holdout_count]
    training = TensorDataset(dataset.inputs[train_ids], dataset.targets[train_ids])
    loader = DataLoader(training, batch_size=dataset.loader.batch_size, shuffle=False)
    solvers = {
        "local_search": {"max_iter": 1000},
        "sa": {"alpha": 0.99, "size_limit": 1, "rand_seed": 0},
        "kaiwu_cim": {
            "target_precision": 8, "max_bits": 1000, "max_precision": 8,
            "precision_step": 4, "sample_number": 1, "task_mode": "quota",
            "interval": 1, "project_no": KAIWU_PROJECT_NO,
        },
    }
    for solver, options in solvers.items():
        selector = FeatureSelectionWrapper(
            deepcopy(initial_model),
            feature_dim=dataset.feature_dim,
            cardinality_k=len(dataset.signal_features),
            solver=solver,
            solver_kwargs=options,
            mask_update_epochs=train_epochs,
        )
        optimizer = torch.optim.SGD(selector.model.parameters(), lr=0.05)
        selector.fit_weights(loader, loss_fn, optimizer, train_epochs=train_epochs)
        with torch.no_grad():
            train_loss = loss_fn(selector(training.tensors[0]), training.tensors[1]).item()
            holdout_loss = loss_fn(
                selector(dataset.inputs[holdout_ids]), dataset.targets[holdout_ids]
            ).item()
        print({
            "model": "linear_regression", "solver": solver, "loss": round(train_loss, 6),
            "holdout_loss": round(holdout_loss, 6), "signal_features": dataset.signal_features,
            "selected_features": selector.selected_indices().tolist(),
        })


if __name__ == "__main__":
    main()

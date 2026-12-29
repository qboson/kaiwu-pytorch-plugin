from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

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
    FeatureSelectionDataset,
    build_cnn_dataset,
    build_sequence_dataset,
)
from feature_selection_models import SimpleLSTM, SimpleRNN, TinyCNN
from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu_license import _init_kaiwu_license_from_env

KAIWU_PROJECT_NO = "Your PROJECT NO"


def _run_classifier(
    name: str,
    model: nn.Module,
    dataset: FeatureSelectionDataset,
    solver_kwargs: dict,
) -> None:
    """Fit one selector and report in-sample metrics without retaining a graph."""
    selector = FeatureSelectionWrapper(
        model,
        feature_dim=dataset.feature_dim,
        cardinality_k=len(dataset.signal_features),
        solver="kaiwu_cim",
        solver_kwargs=solver_kwargs,
        mask_update_epochs=5,
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(selector.model.parameters(), lr=0.01)
    selector.fit_weights(dataset.loader, loss_fn, optimizer, train_epochs=20)

    selector.eval()
    with torch.no_grad():
        logits = selector(dataset.inputs)
        loss = loss_fn(logits, dataset.targets).item()
        accuracy = (logits.argmax(dim=1) == dataset.targets).float().mean().item()
    print(
        {
            "model": name,
            "loss": round(loss, 6),
            "accuracy": round(accuracy, 6),
            "signal_features": dataset.signal_features,
            "selected_features": selector.selected_indices().tolist(),
        }
    )


def main() -> None:
    _init_kaiwu_license_from_env()
    cnn_dataset = build_cnn_dataset()
    sequence_dataset = build_sequence_dataset()

    kaiwu_cim_solver_kwargs = {
        "target_precision": 8,
        "max_bits": 1000,
        "max_precision": 8,
        "precision_step": 4,
        "sample_number": 1,
        "task_mode": "quota",
        "interval": 1,
        "project_no": KAIWU_PROJECT_NO,
    }

    _run_classifier("cnn", TinyCNN(image_size=8), cnn_dataset, kaiwu_cim_solver_kwargs)
    _run_classifier(
        "rnn", SimpleRNN(sequence_dataset.feature_dim), sequence_dataset, kaiwu_cim_solver_kwargs
    )
    _run_classifier(
        "lstm", SimpleLSTM(sequence_dataset.feature_dim), sequence_dataset, kaiwu_cim_solver_kwargs
    )


if __name__ == "__main__":
    main()

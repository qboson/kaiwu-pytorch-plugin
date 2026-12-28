"""Sample exact class-proportional MNIST subsets without downloading images."""

import importlib.util
from pathlib import Path

import pytest
import torch

pytest.importorskip("torchvision")


def test_stratified_loader_subsets(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/loadMNIST.py"
    spec = importlib.util.spec_from_file_location("subset_loader", path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)

    class Digits:
        def __init__(self, train, **kwargs):
            self.targets = torch.tensor(([3] * 15 + [9] * 5) if train else ([3] * 5 + [9] * 15))

        def __len__(self):
            return len(self.targets)

    monkeypatch.setattr(loader, "MNIST", Digits)
    train, test = loader.loadMNIST(num_evts_train=8, num_evts_test=4, subset_strategy="stratified")
    for dataset, expected in ((train.dataset, [6, 2]), (test.dataset, [1, 3])):
        selected = dataset.indices
        assert len(selected.unique()) == len(selected)
        assert dataset.dataset.targets[selected].unique(return_counts=True)[1].tolist() == expected
    tiny = loader._limited_subset(train.dataset.dataset, 1, "stratified")
    assert len(tiny) == 1
    _, empty = loader.loadMNIST(num_evts_test=0, subset_strategy="stratified")
    assert len(empty.dataset) == 0
    assert loader._limited_subset(train.dataset.dataset, 100, "stratified") is train.dataset.dataset

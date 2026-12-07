"""The classifier notebook must train and score the configured dataset."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("dataset", ["mnist", "fashion-mnist", "kmnist"])
def test_notebook_pipeline_uses_configured_dataset_and_loader_settings(tmp_path, dataset):
    """Run the actual notebook cell with offline datasets and a recording pipeline."""
    script = r'''
import importlib.util
import json
import sys
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

root, dataset, cache = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
notebook = root / "example/qvae_mnist/train_qvae_classifier.ipynb"

def module(name, **attributes):
    result = ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    sys.modules[name] = result
    return result

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms
    def __call__(self, value):
        for transform in self.transforms:
            value = transform(value)
        return value

class Lambda:
    def __init__(self, function):
        self.function = function
    def __call__(self, value):
        return self.function(value)

calls = []
markers = {"mnist": 0.1, "fashion-mnist": 0.5, "kmnist": 0.9}
class OfflineDataset(torch.utils.data.Dataset):
    def __init__(self, root, train, download, transform, *, name):
        calls.append((name, root, train, download))
        self.name, self.train, self.transform = name, train, transform
    def __len__(self):
        return 40
    def __getitem__(self, index):
        value = markers[self.name] + (0.01 if not self.train else 0)
        return self.transform(torch.full((1, 2, 2), value)), index % 2

datasets = module("torchvision.datasets", **{
    name: partial(OfflineDataset, name=value)
    for name, value in (("MNIST", "mnist"), ("FashionMNIST", "fashion-mnist"),
                        ("KMNIST", "kmnist"))
})
transforms = module("torchvision.transforms", Compose=Compose, Lambda=Lambda,
                    ToTensor=lambda: lambda value: value)
module("torchvision", datasets=datasets, transforms=transforms)
module("utils")
path = root / "example/qvae_mnist/utils/loadMNIST.py"
spec = importlib.util.spec_from_file_location("utils.loadMNIST", path)
loader = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = loader
spec.loader.exec_module(loader)

class RecordingPipeline:
    def fit(self, features, labels):
        self.train_features, self.train_labels = features, labels
    def score(self, features, labels):
        self.test_features, self.test_labels = features, labels
        return 0.75

pipeline = RecordingPipeline()
config = SimpleNamespace(name=dataset, data_path=cache, batch_size=4,
                         num_train_samples=12, num_test_samples=8, use_cuda=True)
module("downstream", get_full_pipeline=lambda config: pipeline)
source = json.loads(notebook.read_text())["cells"][2]["source"]
scope = {"config": config, "np": np, "torch": torch}
exec(compile("".join(source), str(notebook) + "[cell 2]", "exec"), scope)

assert calls == [(dataset, cache, True, True), (dataset, cache, False, True)]
assert scope["train_loader"].batch_size == scope["test_loader"].batch_size == 4
assert scope["train_loader"].pin_memory and scope["test_loader"].pin_memory
assert pipeline.train_features.shape == (12, 4)
assert pipeline.test_features.shape == (8, 4)
assert len(pipeline.train_labels) == 12 and len(pipeline.test_labels) == 8
np.testing.assert_allclose(pipeline.train_features, markers[dataset])
np.testing.assert_allclose(pipeline.test_features, markers[dataset] + 0.01)
assert scope["accuracy"] == 0.75
'''
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", script, str(root), dataset, str(tmp_path / "data")],
        cwd=tmp_path, env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

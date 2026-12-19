"""The classifier notebook must train and score the configured dataset."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("dataset", ["mnist", "fashion-mnist", "kmnist"])
def test_notebook_pipeline_uses_configured_dataset_and_loader_settings(tmp_path, dataset):
    """Follow each image and label through the notebook, split, and sklearn score."""
    script = r'''
import json
import sys
from functools import partial
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

root, dataset, cache = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
notebook = root / "example/qvae_mnist/train_qvae_classifier.ipynb"
sys.path.insert(0, str(notebook.parent))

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

calls = []
markers = {"mnist": 1, "fashion-mnist": 2, "kmnist": 3}

class OfflineDataset(torch.utils.data.Dataset):
    def __init__(self, root, train, download, transform, *, name):
        calls.append((name, root, train, download))
        self.name, self.train, self.transform = name, train, transform
    def __len__(self):
        return 40
    def __getitem__(self, index):
        index = int(index)
        image = torch.tensor([markers[self.name], self.train, index, 0.0]).view(1, 2, 2)
        return self.transform(image), index % 2

datasets = module("torchvision.datasets", **{
    name: partial(OfflineDataset, name=value)
    for name, value in (("MNIST", "mnist"), ("FashionMNIST", "fashion-mnist"),
                        ("KMNIST", "kmnist"))
})
transforms = module("torchvision.transforms", Compose=Compose, Lambda=lambda fn: fn,
                    ToTensor=lambda: lambda value: value)
module("torchvision", datasets=datasets, transforms=transforms)
module("utils.helpers", plot_training_curves=None)

# Keep the real pipeline's stratified split, transform loaders, and accuracy
# calculation. Pass image identifiers through in place of learned features.
class IdentityTrainer:
    def __init__(self, config, custom_train_data, custom_test_data):
        self.train_data = custom_train_data
        self.validation_data = custom_test_data

    def train(self, **kwargs):
        return None, [], []

    def extract_features(self, loader, feature_type):
        return torch.cat([images for images, _ in loader]), None

module("trainer", Trainer=IdentityTrainer)
from model import Config
from downstream import MLPClassifier

def record_fit(self, features, labels):
    self.training_data = features, labels
    return self

def predict(self, features):
    self.scored_images = features
    predictions = features[:, 2].astype(int) % 2
    predictions[-1] ^= 1  # Only the final, single-image batch is misclassified.
    return predictions

MLPClassifier.fit = record_fit
MLPClassifier.predict = predict
config = Config(name=dataset, data_path=cache, batch_size=4,
                num_train_samples=37, num_test_samples=9, use_cuda=True)
source = json.loads(notebook.read_text(encoding="utf-8"))["cells"][2]["source"]
scope = {"config": config, "np": np, "torch": torch}
exec(compile("".join(source), str(notebook) + "[cell 2]", "exec"), scope)

assert calls == [(dataset, cache, True, True), (dataset, cache, False, True)]
assert scope["train_loader"].batch_size == scope["test_loader"].batch_size == 4
assert scope["train_loader"].pin_memory and scope["test_loader"].pin_memory
pipeline = scope["pipeline"]
trainer = pipeline.named_steps["qvae"].trainer
classifier = pipeline.named_steps["classifier"]

def check_training_rows(images, labels):
    assert images.shape == (len(labels), 4)
    np.testing.assert_array_equal(images[:, 0], markers[dataset])
    np.testing.assert_array_equal(images[:, 1], 1)
    np.testing.assert_array_equal(labels, images[:, 2] % 2)
    return sorted(images[:, 2])

selected = sorted(scope["train_loader"].dataset.indices.tolist())
assert len(selected) == len(set(selected)) == 37
train = check_training_rows(*trainer.train_data)
validation = check_training_rows(*trainer.validation_data)
assert train and validation
assert sorted(train + validation) == selected
assert check_training_rows(*classifier.training_data) == selected

test_ids = scope["test_loader"].dataset.indices.numpy()
assert len(test_ids) == len(set(test_ids)) == 9
assert classifier.scored_images.shape == (9, 4)
np.testing.assert_array_equal(classifier.scored_images[:, 0], markers[dataset])
np.testing.assert_array_equal(classifier.scored_images[:, 1], 0)
np.testing.assert_array_equal(classifier.scored_images[:, 2], test_ids)
np.testing.assert_array_equal(scope["y_test_raw"], test_ids % 2)
assert scope["accuracy"] == 8 / 9
'''
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", script, str(root), dataset, str(tmp_path / "data")],
        cwd=tmp_path, env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Loading {dataset} dataset from {tmp_path / 'data'}" in result.stderr

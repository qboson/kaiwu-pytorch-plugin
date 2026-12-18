"""Preserve sklearn row cardinality across training and feature extraction."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def pipeline(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/pipeline.py"
    for name in ("model", "trainer", "downstream"):
        monkeypatch.setitem(sys.modules, name, Mock())
    spec = importlib.util.spec_from_file_location("image_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Trainer:
        def __init__(self, **kwargs):
            self.rows = kwargs["custom_train_data"][0]

        def train(self, **kwargs):
            return object(), None, None

        def extract_features(self, loader, **kwargs):
            return torch.cat([batch.view(-1, 6) for batch, _ in loader]), None

    module.Trainer = Trainer
    config = SimpleNamespace(batch_size=3, feature_type="q", run_tsne=False, compute_energy=False)
    return module.PipelineTransformer(config).fit(np.zeros((20, 2, 3)))


@pytest.mark.parametrize("width", [3, 12])
def test_transform_cannot_split_or_merge_images(pipeline, width):
    with pytest.raises(ValueError, match="6 features per image"):
        pipeline.transform(np.ones((4, width)))


def test_equivalent_layouts_and_negative_strides(pipeline):
    assert pipeline.trainer.rows.shape == (16, 6)
    images = np.arange(30).reshape(5, 2, 3)[:, :, ::-1]
    expected = images.reshape(5, 6)
    np.testing.assert_array_equal(pipeline.transform(images), expected)
    np.testing.assert_array_equal(pipeline.transform(expected), expected)

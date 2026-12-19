"""Use the encoder-only path for q features through both example APIs."""

import importlib.util
from pathlib import Path

import numpy as np
import torch


def test_encoder_logits_avoid_forward_for_dataloader_and_pipeline():
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/model/feature_extractor.py"
    spec = importlib.util.spec_from_file_location("encoder_feature_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.ones(1))
            self.full_calls = 0

        def encode_logits(self, data):
            return data + self.offset

        def forward(self, data):
            self.full_calls += 1
            return None, None, data + self.offset, data - self.offset

    model = Model()
    inputs = torch.arange(6, dtype=torch.float32).view(2, 3)
    labels = torch.tensor([1, 0])
    q_transform = example.FeatureExtractor(model, "q")
    actual, actual_labels = q_transform.extract([(inputs, labels)])
    torch.testing.assert_close(actual, inputs + 1)
    torch.testing.assert_close(actual_labels, labels)
    np.testing.assert_array_equal(q_transform.transform(inputs.numpy()), (inputs + 1).numpy())
    assert model.full_calls == 0
    zeta_transform = example.FeatureExtractor(model, "zeta")
    np.testing.assert_array_equal(zeta_transform.transform(inputs.numpy()), (inputs - 1).numpy())
    assert model.full_calls == 1

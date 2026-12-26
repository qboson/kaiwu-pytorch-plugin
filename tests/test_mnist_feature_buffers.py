"""Feature extraction must own the values retained across loader iterations."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def extractor():
    """Load just the example extractor, without samplers or datasets."""
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/model/feature_extractor.py"
    spec = importlib.util.spec_from_file_location("mnist_extractor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FeatureExtractor


class Encoder(torch.nn.Module):
    """Expose both a normal computed result and a view into the input batch."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, inputs):
        return None, None, inputs * self.scale, inputs[:, :1]


def streaming_rows():
    """Reuse CPU input and target storage, including a short final batch."""
    data = torch.empty(2, 2)
    labels = torch.empty(2, dtype=torch.long)
    for start, count in [(0, 2), (2, 1)]:
        data.copy_(torch.arange(4).reshape(2, 2) + start * 2)
        labels.copy_(torch.arange(2) + start)
        yield data[:count], labels[:count]
    data.fill_(-1)
    labels.fill_(-1)


def test_labels_stay_aligned_with_computed_features(extractor):
    features, labels = extractor(Encoder(), "q").extract(streaming_rows())
    torch.testing.assert_close(features, torch.arange(6, dtype=torch.float32).reshape(3, 2) * 2)
    torch.testing.assert_close(labels, torch.tensor([0, 1, 2]))


@pytest.mark.parametrize("with_labels", [True, False])
def test_feature_views_survive_buffer_reuse(extractor, with_labels):
    result = extractor(Encoder(), "zeta").extract(streaming_rows(), return_labels=with_labels)
    features = result[0] if with_labels else result
    torch.testing.assert_close(features, torch.tensor([[0.0], [2.0], [4.0]]))
    if with_labels:
        torch.testing.assert_close(result[1], torch.tensor([0, 1, 2]))


def test_regular_batches_keep_order_and_dtype(extractor):
    rows = [(torch.ones(2, 3), torch.tensor([3, 8], dtype=torch.int32))]
    features, labels = extractor(Encoder()).extract(rows)
    torch.testing.assert_close(features, torch.full((2, 3), 2.0))
    torch.testing.assert_close(labels, torch.tensor([3, 8], dtype=torch.int32))

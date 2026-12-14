"""FID can consume data and generation batches without retaining their images."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def helpers(monkeypatch):
    pytest.importorskip("torchvision", exc_type=ImportError)
    pytest.importorskip("torchmetrics", exc_type=ImportError)
    pytest.importorskip("imageio", exc_type=ImportError)
    pytest.importorskip("sklearn", exc_type=ImportError)
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/helpers.py"
    spec = importlib.util.spec_from_file_location("qvae_streaming_fid_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    observations = []

    class FakeCalculator:
        def __init__(self, device):
            assert device.type == "cpu"

        def update_batch(self, images, *, real):
            observations.append((real, len(images), images.dtype))

        def compute(self):
            return 2.5

    monkeypatch.setattr(module, "FIDCalculator", FakeCalculator)
    return module, observations


def test_consumes_and_updates_batches_lazily_in_order(helpers):
    module, observations = helpers

    def real():
        yield torch.zeros((2, 784), dtype=torch.uint8)
        assert observations == [(True, 2, torch.uint8)]
        yield torch.zeros((1, 784), dtype=torch.uint8)

    def fake():
        assert [item[0] for item in observations] == [True, True]
        yield torch.zeros((3, 784))

    assert module.compute_fid_from_batches(fake(), real(), torch.device("cpu")) == 2.5
    assert observations == [(True, 2, torch.uint8), (True, 1, torch.uint8), (False, 3, torch.float32)]


def test_full_tensor_adapter_uses_the_same_minibatch_updates(helpers):
    module, observations = helpers
    images = torch.ones((3, 784))
    assert module.compute_fid_in_batches(images, images, torch.device("cpu"), batch_size=2) == 2.5
    assert [item[:2] for item in observations] == [(True, 2), (True, 1), (False, 2), (False, 1)]
    with pytest.raises(ValueError, match="at least two real images"):
        module.compute_fid_from_batches([images], [images[:1]], torch.device("cpu"))

"""NumPy cannot directly represent PyTorch BF16 feature tensors."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "example/qvae_mnist"


def _load(path):
    spec = importlib.util.spec_from_file_location("mnist_features", ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Encoder(torch.nn.Module):
    """Return two distinguishable latent tensors in the requested precision."""

    def __init__(self, dtype):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.25, dtype=dtype))

    def forward(self, inputs):
        q = inputs.to(self.bias.dtype) + self.bias
        return None, None, q, -q


@pytest.mark.parametrize("feature_type", ["q", "zeta"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_direct_and_pipeline_exports(monkeypatch, dtype, feature_type):
    pytest.importorskip("sklearn")
    extractor_class = _load("model/feature_extractor.py").FeatureExtractor
    extractor = extractor_class(Encoder(dtype), feature_type)
    inputs = np.arange(6, dtype=np.float32).reshape(3, 2)
    expected = (inputs + 0.25) * (1 if feature_type == "q" else -1)
    features = extractor.transform(inputs)
    assert features.dtype == (np.float64 if dtype == torch.float64 else np.float32)
    np.testing.assert_array_equal(features, expected)

    monkeypatch.setitem(sys.modules, "model", SimpleNamespace(Config=object))
    monkeypatch.setitem(sys.modules, "trainer", SimpleNamespace(Trainer=object))
    monkeypatch.setitem(sys.modules, "downstream", SimpleNamespace(MLPClassifier=object))
    pipeline = _load("downstream/pipeline.py")
    step = pipeline.PipelineTransformer(SimpleNamespace(batch_size=2, feature_type=feature_type))

    def extract(loader, feature_type):
        tensors, labels = extractor.extract(loader)
        assert tensors.dtype == dtype
        return tensors, labels

    step.trainer = SimpleNamespace(extract_features=extract)
    result = step.transform(inputs)
    assert result.dtype == features.dtype
    np.testing.assert_array_equal(result, expected)

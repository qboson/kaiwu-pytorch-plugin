"""A flattened classifier cannot recover the image count from total size alone."""

import importlib.util
from pathlib import Path

import pytest
import torch

from kaiwu.torch_plugin import FeatureSelectionWrapper


@pytest.fixture
def cnn():
    path = Path(__file__).resolve().parents[1] / "example/feature_selection/feature_selection_models.py"
    spec = importlib.util.spec_from_file_location("feature_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TinyCNN(8)


@pytest.mark.parametrize("shape", [(2, 32), (3, 128), (2, 3, 8, 8)])
def test_wrong_image_layout_is_rejected(cnn, shape):
    with pytest.raises(ValueError, match="8x8"):
        cnn(torch.ones(shape))


def test_noncontiguous_grayscale_and_masked_gradients(cnn):
    images = torch.randn(3, 8, 8).transpose(1, 2).requires_grad_()
    rows = images.flatten(1).detach().requires_grad_()
    wrapper = FeatureSelectionWrapper(cnn, 64)
    logits = wrapper(rows)
    direct = cnn(images)
    assert logits.shape == (3, 2)
    torch.testing.assert_close(direct, logits)
    torch.testing.assert_close(cnn(images[:, None]), logits)
    torch.testing.assert_close(cnn(rows[0]), logits[:1])
    torch.testing.assert_close(cnn(images[0]), logits[:1])
    direct.sum().backward()
    logits.sum().backward()
    torch.testing.assert_close(images.grad.flatten(1), rows.grad)

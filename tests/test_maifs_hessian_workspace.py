"""The full mask Hessian should not retain a second set of derivative rows."""

import weakref

import numpy as np
import torch
from torch import nn

from kaiwu.torch_plugin.optimization import plugin


def test_full_curvature_releases_individual_chunks(monkeypatch):
    width = 12
    linear = nn.Linear(width, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        linear.weight.fill_(1)
    selector = plugin.FeatureSelectionWrapper(linear, width)
    original = torch.autograd.grad
    refs = []
    live = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("is_grads_batched"):
            refs.append(weakref.ref(result[0]))
            live.append(sum(ref() is not None for ref in refs))
        return result

    monkeypatch.setattr(torch.autograd, "grad", record)
    data = torch.arange(3 * width, dtype=torch.float64).reshape(3, width) / 8
    batch = (data, torch.zeros(3, 1, dtype=data.dtype))
    gradient, hessian = selector.compute_mask_derivatives([batch], nn.MSELoss(), hessian_chunk_size=2)
    reference = 2 * data.T @ data / len(data)
    np.testing.assert_allclose(gradient, reference.sum(1).tolist())
    np.testing.assert_allclose(hessian, reference.tolist())
    assert len(live) == width // 2 and max(live) == 1


def test_numpy_export_bounds_temporary_lists(monkeypatch):
    matrix = torch.arange(513 * 513, dtype=torch.float32).reshape(513, 513).T
    sizes = []
    original = torch.Tensor.tolist

    def record(tensor):
        sizes.append(tensor.numel())
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", record)
    array = plugin._tensor_to_numpy(matrix, dtype=float)
    assert array.dtype == np.float64
    np.testing.assert_array_equal(array, np.arange(513 * 513).reshape(513, 513).T)
    assert sum(sizes) == matrix.numel()
    assert max(sizes) <= 65536

"""Sparse connectivity should implement the same linear operator as conv2d."""
import pytest
import torch

from kaiwu.torch_plugin import EPConv2d


@pytest.mark.parametrize("stride,pad", [(1, 0), (2, 1), (3, 2)])
def test_sparse_drive_and_gradients(stride, pad):
    layer = EPConv2d((2, 5, 7), 3, 3, stride=stride, padding=pad, dtype=torch.float64)
    with torch.no_grad():
        layer.weight[0, 0].zero_()
    x = torch.linspace(-1., 1., 2 * layer.in_features, dtype=torch.float64).reshape(2, -1)
    x.requires_grad_()
    sparse = layer.sparse_coupling()
    assert sparse.is_sparse and sparse.is_coalesced()
    assert sparse.shape == (layer.in_features, layer.out_features)
    actual = torch.sparse.mm(sparse.t(), x.t()).t()
    expected = layer.drive(x)
    torch.testing.assert_close(actual, expected)
    vector = torch.linspace(-2., 3., actual.numel(), dtype=x.dtype).reshape_as(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, layer.weight), vector),
                               torch.autograd.grad(expected, (x, layer.weight), vector))


def test_sparse_export_needs_no_basis(monkeypatch):
    layer = EPConv2d((1, 64, 64), 2, 3, stride=2)
    monkeypatch.setattr(torch, "eye", lambda *a, **k: pytest.fail("dense identity"))
    edges = layer.sparse_coupling()
    assert edges._nnz() == layer.out_features * 9
    assert edges._nnz() * 400 < layer.in_features * layer.out_features

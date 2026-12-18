"""Deploy a selected input projection without the full masked input."""
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


@pytest.mark.parametrize("bias", [False, True])
def test_linear_snapshot_matches_masked_forward_and_backward(bias):
    layer = nn.Linear(5, 2, bias=bias).double().eval()
    if bias:
        layer.bias.requires_grad_(False)
    wrapper = FeatureSelectionWrapper(layer, 5)
    wrapper.mask.copy_(torch.tensor([0, 1, 1, 0, 1]))
    before = torch.random.get_rng_state()
    compact, columns = wrapper.export_linear()
    assert torch.equal(torch.random.get_rng_state(), before)
    assert columns.tolist() == [1, 2, 4]
    assert compact.in_features == 3 and not compact.training
    assert compact.weight.shape == (2, 3) and compact.weight.is_leaf
    if bias:
        assert not compact.bias.requires_grad
        assert compact.bias.data_ptr() != layer.bias.data_ptr()
    x = torch.arange(30, dtype=torch.double).reshape(2, 3, 5).requires_grad_()
    baseline = wrapper(x)
    actual = compact(x.index_select(-1, columns))
    torch.testing.assert_close(actual, baseline)
    grad_x, grad_w = torch.autograd.grad(baseline.sum(), (x, layer.weight))
    actual.sum().backward()
    torch.testing.assert_close(x.grad, grad_x)
    torch.testing.assert_close(compact.weight.grad, grad_w[:, columns])
    snapshot = layer.weight.detach().clone()
    torch.optim.SGD(compact.parameters(), lr=0.1).step()
    torch.testing.assert_close(layer.weight, snapshot)
    wrapper.mask.zero_()
    assert columns.tolist() == [1, 2, 4]


def test_export_rejects_incompatible_projections():
    with pytest.raises(TypeError):
        FeatureSelectionWrapper(nn.Sequential(nn.Linear(3, 2)), 3).export_linear()
    for width, axis in [(2, -1), (3, 0)]:
        with pytest.raises(ValueError, match="axis"):
            FeatureSelectionWrapper(nn.Linear(3, 2), width, input_feature_axis=axis).export_linear()
    wrapper = FeatureSelectionWrapper(nn.Linear(3, 2), 3)
    for invalid in (0, 0.5, float("nan")):
        wrapper.mask.fill_(invalid)
        with pytest.raises(ValueError):
            wrapper.export_linear()

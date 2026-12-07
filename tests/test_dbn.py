"""Tests for the DBN's layer stack and reconstruction."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import UnsupervisedDBN


def test_transform_and_reconstruction_match_the_rbm_equations():
    """Run two real RBM layers with fixed parameters and check the result."""
    model = UnsupervisedDBN([2, 1])
    model.device = torch.device("cpu")
    # 随机初始化仅用于建层，测试使用下面的固定权重，并恢复调用方的随机状态。
    with torch.random.fork_rng(devices=[]):
        assert model.create_rbm_layer(3) is model
    first, second = model.rbm_layers
    first_weights = torch.tensor([[1., -1.], [0., 2.], [-1., 0.]])
    second_weights = torch.tensor([[2.], [-1.]])
    first_bias = torch.tensor([.2, -.4, .1, -.3, .5])
    second_bias = torch.tensor([0., 0., .2])
    with torch.no_grad():
        first.quadratic_coef.copy_(first_weights)
        first.linear_bias.copy_(first_bias)
        second.quadratic_coef.copy_(second_weights)
        second.linear_bias.copy_(second_bias)
    assert model.num_layers == 2
    assert model.output_dim == 1
    assert model.get_rbm_layer(1) is second
    assert model.get_rbm_layer(2) is None
    assert model.mark_as_trained() is model

    inputs = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
    # 手算两层隐藏状态和第一层重建，避免用待测接口本身来生成期望值。
    hidden = torch.sigmoid(inputs @ first_weights + first_bias[3:])
    output = torch.sigmoid(hidden @ second_weights + second_bias[2:])
    np.testing.assert_allclose(model.transform(inputs.numpy().astype(np.float64)), output.numpy())
    expected = torch.sigmoid(hidden @ first_weights.T + first_bias[:3])
    for reconstructed, errors in (
        model.reconstruct(inputs.numpy()), model.reconstruct_with_rbm(first, inputs.numpy())
    ):
        np.testing.assert_allclose(reconstructed, expected.numpy())
        np.testing.assert_allclose(errors, ((inputs - expected) ** 2).mean(1).numpy())
    with pytest.raises(ValueError, match="out of range"):
        model.reconstruct(inputs.numpy(), layer_index=2)


def test_requires_layers_and_training_before_transform():
    """Check the lifecycle guards and a valid empty stack."""
    model = UnsupervisedDBN()
    inputs = np.array([[0., 1.]], dtype=np.float32)
    assert model.hidden_layers_structure == [100, 100]
    with pytest.raises(ValueError, match="not built"):
        model.transform(inputs)
    with pytest.raises(ValueError, match="No RBM layers"):
        model.reconstruct(inputs)
    model = UnsupervisedDBN([]).create_rbm_layer(2)
    assert model.num_layers == 0
    assert model.output_dim == 2
    with pytest.raises(ValueError, match="not trained"):
        model.transform(inputs)
    np.testing.assert_array_equal(model.mark_as_trained().transform(inputs), inputs)

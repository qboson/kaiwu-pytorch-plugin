# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Check DBN inference against the analytic Bernoulli conditionals."""

import math

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.bm.dbn import UnsupervisedDBN


def _network(width, layers):
    """Build real RBMs on CPU even on GPU workers."""
    model = UnsupervisedDBN(layers)
    model.device = torch.device("cpu")
    return model.create_rbm_layer(width).mark_as_trained()


def test_updated_weights_drive_features_and_reconstruction():
    """One autocast region may span multiple sets of trained parameters."""
    model = _network(2, [1])
    layer = model.get_rbm_layer(0)
    batch = np.eye(2, dtype=np.float32)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        layer.linear_bias.zero_()
        layer.quadratic_coef.copy_(torch.tensor([[8.0], [-8.0]]))
        before = model.transform(batch)
        np.testing.assert_allclose(before[0], [1 / (1 + math.exp(-8))], atol=1e-7)
        weight = -8.0
        layer.quadratic_coef.copy_(torch.tensor([[weight], [-weight]]))
        hidden = 1 / (1 + np.exp(np.array([[-weight], [weight]])))
        visible = 1 / (1 + np.exp(-hidden * np.array([weight, -weight])))
        features = model.transform(batch)
        reconstruction, errors = model.reconstruct(batch)
        np.testing.assert_allclose(features, hidden, atol=1e-7)
        np.testing.assert_allclose(reconstruction, visible, atol=1e-7)
        np.testing.assert_allclose(errors, ((visible - batch) ** 2).mean(1), atol=1e-7)


@pytest.mark.parametrize("cache_enabled", [False, True])
def test_visible_projection_preserves_cancellation(cache_enabled):
    """With zero input both hidden probabilities are exactly one half."""
    model = _network(1, [2])
    layer = model.get_rbm_layer(0)
    with torch.no_grad():
        layer.quadratic_coef.copy_(torch.tensor([[8192.0, -8184.0]]))
        layer.linear_bias.copy_(torch.tensor([-2.0, 0.0, 0.0]))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache_enabled):
        visible, errors = model.reconstruct(np.zeros((1, 1), dtype=np.float32))
        assert (torch.ones(1, 1) @ torch.ones(1, 1)).dtype == torch.bfloat16
    expected = 1 / (1 + math.exp(-2))
    np.testing.assert_allclose(visible, [[expected]], rtol=1e-6)
    np.testing.assert_allclose(errors, [expected**2], rtol=1e-6)


def test_second_layer_preserves_hidden_field():
    """The second layer receives two exact half probabilities."""
    model = _network(1, [2, 1])
    with torch.no_grad():
        model.get_rbm_layer(0).linear_bias.zero_()
        layer = model.get_rbm_layer(1)
        layer.quadratic_coef.copy_(torch.tensor([[8192.0], [-8184.0]]))
        layer.linear_bias.copy_(torch.tensor([0.0, 0.0, -2.0]))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        features = model(np.zeros((1, 1), dtype=np.float32))
    np.testing.assert_allclose(features, [[1 / (1 + math.exp(-2))]], rtol=1e-6)


def test_bfloat16_weights_retain_mixed_input_autocast():
    """FP32 input still needs autocast to multiply converted weights."""
    model = _network(1, [1]).bfloat16()
    layer = model.get_rbm_layer(0)
    with torch.no_grad():
        layer.quadratic_coef.fill_(2)
        layer.linear_bias.zero_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        features = model.transform(np.ones((1, 1), dtype=np.float32))
    np.testing.assert_allclose(features, [[1 / (1 + math.exp(-2))]], atol=0.002)

# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for established contracts in ``kaiwu.torch_plugin.bm.dbn``."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.bm.dbn import UnsupervisedDBN
from kaiwu.torch_plugin.bm.restricted_boltzmann_machine import RestrictedBoltzmannMachine


class TestUnsupervisedDBNBuildAndMetadata:
    """Initialization, layer dimension chaining, and valid metadata properties."""

    def test_default_initialization(self):
        dbn = UnsupervisedDBN()
        assert dbn.hidden_layers_structure == [100, 100]
        assert dbn.rbm_layers is None
        assert dbn.input_dim is None
        assert dbn._is_trained is False
        expected_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        assert dbn.device == expected_device

    def test_create_rbm_layer_chains_dimensions_and_returns_self(self):
        structure = [6, 4, 2]
        dbn = UnsupervisedDBN(hidden_layers_structure=structure)
        returned = dbn.create_rbm_layer(input_dim=8)

        assert returned is dbn
        assert dbn.input_dim == 8
        assert dbn.num_layers == 3
        assert dbn.output_dim == 2
        assert dbn._is_trained is False

        expected_dims = [(8, 6), (6, 4), (4, 2)]
        for idx, (n_vis, n_hid) in enumerate(expected_dims):
            layer = dbn.get_rbm_layer(idx)
            assert isinstance(layer, RestrictedBoltzmannMachine)
            assert layer.num_visible == n_vis
            assert layer.num_hidden == n_hid
            assert layer.device == dbn.device

    def test_empty_hidden_structure_properties_and_passthrough(self):
        dbn = UnsupervisedDBN(hidden_layers_structure=[]).create_rbm_layer(input_dim=5)
        assert dbn.num_layers == 0
        assert dbn.output_dim == 5

        dbn.mark_as_trained()
        data = np.linspace(0.0, 1.0, 15, dtype=np.float64).reshape(3, 5)
        out = dbn.forward(data)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, data.astype(np.float32), atol=1e-6)

    def test_get_rbm_layer_valid_and_out_of_range_returns_none(self):
        dbn = UnsupervisedDBN(hidden_layers_structure=[5, 3]).create_rbm_layer(input_dim=4)
        assert dbn.get_rbm_layer(0) is dbn.rbm_layers[0]
        assert dbn.get_rbm_layer(1) is dbn.rbm_layers[1]
        assert dbn.get_rbm_layer(2) is None
        assert dbn.get_rbm_layer(99) is None


class TestUnsupervisedDBNForwardAndState:
    """State gating, forward/transform parity, and layer propagation checks."""

    def test_forward_and_transform_raise_when_unbuilt_or_untrained(self):
        data = np.zeros((2, 4), dtype=np.float32)
        dbn = UnsupervisedDBN(hidden_layers_structure=[3, 2])

        with pytest.raises(ValueError, match="not built"):
            dbn.forward(data)
        with pytest.raises(ValueError, match="not built"):
            dbn.transform(data)

        dbn.create_rbm_layer(input_dim=4)
        with pytest.raises(ValueError, match="not trained"):
            dbn.forward(data)
        with pytest.raises(ValueError, match="not trained"):
            dbn.transform(data)

    def test_mark_as_trained_toggle_and_rebuild_resets_flag(self):
        data = np.ones((3, 4), dtype=np.float32)
        dbn = UnsupervisedDBN(hidden_layers_structure=[3, 2]).create_rbm_layer(input_dim=4)
        returned = dbn.mark_as_trained()

        assert returned is dbn
        assert dbn._is_trained is True
        out = dbn.forward(data)
        assert out.shape == (3, 2)

        # Rebuilding resets the trained flag.
        dbn.create_rbm_layer(input_dim=4)
        assert dbn._is_trained is False
        with pytest.raises(ValueError, match="not trained"):
            dbn.forward(data)

    def test_forward_transform_parity_and_manual_propagation(self):
        rng = np.random.default_rng(7)
        torch.manual_seed(7)
        data = rng.uniform(0.0, 1.0, size=(5, 6)).astype(np.float64)

        dbn = UnsupervisedDBN(hidden_layers_structure=[5, 4, 2]).create_rbm_layer(input_dim=6)
        dbn.mark_as_trained()

        out_forward = dbn.forward(data)
        out_transform = dbn.transform(data)

        assert isinstance(out_forward, np.ndarray)
        assert out_forward.dtype == np.float32
        assert out_forward.shape == (5, 2)
        assert np.all((out_forward >= 0.0) & (out_forward <= 1.0))
        np.testing.assert_array_equal(out_forward, out_transform)

        # Compare against manual step-by-step propagation through each RBM.
        expected = data.astype(np.float32)
        with torch.no_grad():
            for layer in dbn.rbm_layers:
                hidden_full = layer.get_hidden(torch.FloatTensor(expected).to(dbn.device))
                expected = hidden_full[:, layer.num_visible :].cpu().numpy()

        np.testing.assert_allclose(out_forward, expected, atol=1e-6, rtol=1e-6)


class TestUnsupervisedDBNReconstruct:
    """Validation and exact MSE checks for reconstruct and reconstruct_with_rbm."""

    def test_reconstruct_raises_when_unbuilt_empty_or_out_of_range(self):
        data = np.zeros((2, 4), dtype=np.float32)

        unbuilt = UnsupervisedDBN(hidden_layers_structure=[3])
        with pytest.raises(ValueError, match="No RBM layers"):
            unbuilt.reconstruct(data)

        empty = UnsupervisedDBN(hidden_layers_structure=[]).create_rbm_layer(input_dim=4)
        with pytest.raises(ValueError, match="No RBM layers"):
            empty.reconstruct(data)

        built = UnsupervisedDBN(hidden_layers_structure=[3, 2]).create_rbm_layer(input_dim=4)
        with pytest.raises(ValueError, match="out of range"):
            built.reconstruct(data, layer_index=2)
        with pytest.raises(ValueError, match="out of range"):
            built.reconstruct(data, layer_index=5)

    def test_reconstruct_matches_manual_sigmoid_and_mse(self):
        dbn = UnsupervisedDBN(hidden_layers_structure=[2, 3]).create_rbm_layer(input_dim=3)
        rbm = dbn.get_rbm_layer(0)
        with torch.no_grad():
            rbm.quadratic_coef.copy_(
                torch.tensor([[0.5, -0.3], [0.2, 0.8], [-0.4, 0.1]], device=dbn.device)
            )
            rbm.linear_bias.copy_(
                torch.tensor([0.1, -0.2, 0.3, -0.1, 0.4], device=dbn.device)
            )

        data = np.array(
            [[1.0, 0.0, 1.0], [0.2, 0.7, 0.4], [0.0, 1.0, 0.0]], dtype=np.float32
        )

        visible_recon, recon_errors = dbn.reconstruct(data, layer_index=0)
        assert isinstance(visible_recon, np.ndarray)
        assert isinstance(recon_errors, np.ndarray)
        assert visible_recon.shape == data.shape
        assert recon_errors.shape == (data.shape[0],)
        assert np.all((visible_recon >= 0.0) & (visible_recon <= 1.0))
        assert np.all(recon_errors >= 0.0)

        # Manual numpy computation matching RBM forward-backward pass.
        w = rbm.quadratic_coef.detach().cpu().numpy()
        b_v = rbm.linear_bias[: rbm.num_visible].detach().cpu().numpy()
        b_h = rbm.linear_bias[rbm.num_visible :].detach().cpu().numpy()
        sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))
        hidden = sigmoid(data @ w + b_h)
        expected_recon = sigmoid(hidden @ w.T + b_v)
        expected_errors = np.mean((data - expected_recon) ** 2, axis=1)

        np.testing.assert_allclose(visible_recon, expected_recon, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(recon_errors, expected_errors, atol=1e-6, rtol=1e-6)

    def test_reconstruct_second_layer_and_static_helper_default_device(self):
        rng = np.random.default_rng(19)
        torch.manual_seed(19)
        dbn = UnsupervisedDBN(hidden_layers_structure=[4, 2]).create_rbm_layer(input_dim=6)
        hidden_input = rng.uniform(0.0, 1.0, size=(3, 4)).astype(np.float32)

        recon_a, err_a = dbn.reconstruct(hidden_input, layer_index=1)
        recon_b, err_b = UnsupervisedDBN.reconstruct_with_rbm(
            dbn.get_rbm_layer(1), hidden_input, device=None
        )

        assert recon_a.shape == hidden_input.shape
        assert err_a.shape == (3,)
        np.testing.assert_allclose(recon_a, recon_b, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(err_a, err_b, atol=1e-6, rtol=1e-6)

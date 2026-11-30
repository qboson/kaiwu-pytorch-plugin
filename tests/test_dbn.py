# -*- coding: utf-8 -*-
"""Unit tests for UnsupervisedDBN in kaiwu.torch_plugin.dbn."""

import os
import sys
import unittest

import numpy as np
import torch

src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
sys.path.insert(0, src_root)

import kaiwu

# Extend namespace package __path__ so that local src is preferred
kaiwu.__path__ = list(kaiwu.__path__) + [os.path.join(src_root, "kaiwu")]

for module_name in list(sys.modules):
    if module_name == "kaiwu.torch_plugin" or module_name.startswith(
        "kaiwu.torch_plugin."
    ):
        del sys.modules[module_name]
if hasattr(kaiwu, "torch_plugin"):
    delattr(kaiwu, "torch_plugin")

from kaiwu.torch_plugin.dbn import UnsupervisedDBN
from kaiwu.torch_plugin.restricted_boltzmann_machine import (
    RestrictedBoltzmannMachine,
)


class TestUnsupervisedDBN(unittest.TestCase):
    """Unit tests covering UnsupervisedDBN lifecycle, inference, and errors."""

    def test_default_initialization(self):
        """Default constructor should set [100, 100] structure and unbuilt state."""
        dbn = UnsupervisedDBN()
        self.assertEqual(dbn.hidden_layers_structure, [100, 100])
        self.assertIsNone(dbn.rbm_layers)
        self.assertIsNone(dbn.input_dim)
        self.assertFalse(dbn._is_trained)

    def test_create_rbm_layer_dimensions_and_chaining(self):
        """create_rbm_layer should build stacked RBMs with chained dimensions."""
        dbn = UnsupervisedDBN(hidden_layers_structure=[8, 4])
        returned = dbn.create_rbm_layer(input_dim=12)

        self.assertIs(returned, dbn)
        self.assertEqual(dbn.input_dim, 12)
        self.assertEqual(dbn.num_layers, 2)
        self.assertEqual(dbn.output_dim, 4)

        layer0 = dbn.get_rbm_layer(0)
        layer1 = dbn.get_rbm_layer(1)
        self.assertIsInstance(layer0, RestrictedBoltzmannMachine)
        self.assertIsInstance(layer1, RestrictedBoltzmannMachine)
        self.assertEqual((layer0.num_visible, layer0.num_hidden), (12, 8))
        self.assertEqual((layer1.num_visible, layer1.num_hidden), (8, 4))
        self.assertIsNone(dbn.get_rbm_layer(2))

    def test_create_rbm_layer_resets_trained_flag(self):
        """Rebuilding RBM layers should mark the DBN as untrained again."""
        dbn = UnsupervisedDBN(hidden_layers_structure=[6]).create_rbm_layer(10)
        self.assertIs(dbn.mark_as_trained(), dbn)
        self.assertTrue(dbn._is_trained)

        dbn.create_rbm_layer(10)
        self.assertFalse(dbn._is_trained)

    def test_empty_hidden_structure_properties_and_reconstruct_error(self):
        """Empty hidden layer structure should fall back output_dim to input_dim."""
        dbn = UnsupervisedDBN(hidden_layers_structure=[]).create_rbm_layer(5)
        self.assertEqual(dbn.num_layers, 0)
        self.assertEqual(dbn.output_dim, 5)

        sample = np.zeros((2, 5), dtype=np.float32)
        with self.assertRaises(ValueError):
            dbn.reconstruct(sample)

    def test_forward_raises_when_unbuilt_or_untrained(self):
        """forward and transform must fail cleanly before build and training."""
        sample = np.ones((3, 6), dtype=np.float32)
        dbn = UnsupervisedDBN(hidden_layers_structure=[4])

        with self.assertRaisesRegex(ValueError, "Model not built yet"):
            dbn.forward(sample)

        dbn.create_rbm_layer(6)
        with self.assertRaisesRegex(ValueError, "Model not trained yet"):
            dbn.forward(sample)
        with self.assertRaisesRegex(ValueError, "Model not trained yet"):
            dbn.transform(sample)

    def test_forward_and_transform_output_shape_and_dtype(self):
        """forward and transform should map inputs through all RBM layers."""
        torch.manual_seed(0)
        dbn = (
            UnsupervisedDBN(hidden_layers_structure=[5, 3])
            .create_rbm_layer(6)
            .mark_as_trained()
        )
        sample = np.random.default_rng(0).random((4, 6)).astype(np.float64)

        out_forward = dbn.forward(sample)
        out_transform = dbn.transform(sample)

        self.assertEqual(out_forward.shape, (4, 3))
        self.assertEqual(out_transform.shape, (4, 3))
        self.assertTrue(np.all(np.isfinite(out_forward)))
        self.assertTrue(np.all(np.isfinite(out_transform)))

    def test_reconstruct_valid_layers_and_error_cases(self):
        """reconstruct should validate layer bounds and compute matching MSE."""
        sample_l0 = np.array(
            [[0.1, 0.9, 0.2, 0.8], [0.5, 0.5, 0.3, 0.7]],
            dtype=np.float32,
        )
        dbn = UnsupervisedDBN(hidden_layers_structure=[3, 2])

        with self.assertRaisesRegex(ValueError, "No RBM layers found"):
            dbn.reconstruct(sample_l0)

        dbn.create_rbm_layer(4)
        with self.assertRaisesRegex(ValueError, "out of range"):
            dbn.reconstruct(sample_l0, layer_index=2)

        recon_l0, errors_l0 = dbn.reconstruct(sample_l0, layer_index=0)
        self.assertEqual(recon_l0.shape, (2, 4))
        self.assertEqual(errors_l0.shape, (2,))
        self.assertTrue(np.all((recon_l0 > 0.0) & (recon_l0 < 1.0)))
        expected_mse_l0 = np.mean((sample_l0 - recon_l0) ** 2, axis=1)
        np.testing.assert_allclose(errors_l0, expected_mse_l0, atol=1e-5)

        sample_l1 = np.array([[0.2, 0.8, 0.4]], dtype=np.float32)
        recon_l1, errors_l1 = dbn.reconstruct(sample_l1, layer_index=1)
        self.assertEqual(recon_l1.shape, (1, 3))
        self.assertEqual(errors_l1.shape, (1,))
        expected_mse_l1 = np.mean((sample_l1 - recon_l1) ** 2, axis=1)
        np.testing.assert_allclose(errors_l1, expected_mse_l1, atol=1e-5)

    def test_reconstruct_with_rbm_default_and_explicit_device(self):
        """Static reconstruct_with_rbm should work with default and explicit CPU device."""
        rbm = RestrictedBoltzmannMachine(num_visible=4, num_hidden=2).to(
            torch.device("cpu")
        )
        sample = np.array([[0.0, 1.0, 0.5, 0.25]], dtype=np.float32)

        recon_default, err_default = UnsupervisedDBN.reconstruct_with_rbm(
            rbm, sample
        )
        recon_cpu, err_cpu = UnsupervisedDBN.reconstruct_with_rbm(
            rbm, sample, device=torch.device("cpu")
        )

        self.assertEqual(recon_default.shape, (1, 4))
        self.assertEqual(err_default.shape, (1,))
        self.assertEqual(recon_cpu.shape, (1, 4))
        self.assertEqual(err_cpu.shape, (1,))
        np.testing.assert_allclose(
            err_default,
            np.mean((sample - recon_default) ** 2, axis=1),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            err_cpu,
            np.mean((sample - recon_cpu) ** 2, axis=1),
            atol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()
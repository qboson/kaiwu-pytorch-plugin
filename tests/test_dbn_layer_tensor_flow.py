# -*- coding: utf-8 -*-
"""Regression tests for DBN layer-to-layer tensor flow (issue #468).

Multi-layer inference must keep hidden states as Tensors between RBM layers and
cross the CPU/NumPy boundary only once at the final output. Uses the new module
path src/kaiwu/torch_plugin/bm/dbn.py (after PR #1837 regrouping).
"""
import os
import sys
import unittest

import numpy as np
import torch

src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
sys.path.insert(0, src_root)
import kaiwu
kaiwu.__path__ = list(kaiwu.__path__) + [os.path.join(src_root, "kaiwu")]
for module_name in list(sys.modules):
    if module_name == "kaiwu.torch_plugin" or module_name.startswith("kaiwu.torch_plugin."):
        del sys.modules[module_name]
if hasattr(kaiwu, "torch_plugin"):
    delattr(kaiwu, "torch_plugin")

from kaiwu.torch_plugin.bm.dbn import UnsupervisedDBN


def _make_dbn(structure, seed=0):
    torch.manual_seed(seed)
    dbn = UnsupervisedDBN(hidden_layers_structure=structure)
    dbn.device = torch.device("cpu")
    dbn.create_rbm_layer(input_dim=5)
    dbn.mark_as_trained()
    return dbn


class TestDbnLayerTensorFlow(unittest.TestCase):
    def setUp(self):
        self.x = np.random.RandomState(0).rand(3, 5).astype(np.float32)

    def _count_cpu_calls(self, fn):
        original = torch.Tensor.cpu
        calls = []
        def counting(self):
            calls.append(self.shape)
            return original(self)
        torch.Tensor.cpu = counting
        try:
            return fn(), len(calls)
        finally:
            torch.Tensor.cpu = original

    def test_two_layers_export_numpy_once(self):
        dbn = _make_dbn([4, 3])
        _, count = self._count_cpu_calls(lambda: dbn.forward(self.x))
        self.assertEqual(count, 1, "two-layer forward must cross the NumPy boundary once")

    def test_three_layers_export_numpy_once(self):
        dbn = _make_dbn([6, 4, 3])
        _, count = self._count_cpu_calls(lambda: dbn.forward(self.x))
        self.assertEqual(count, 1, "three-layer forward must cross the NumPy boundary once")

    def test_numeric_result_matches_per_layer_reference(self):
        dbn = _make_dbn([4, 3])
        ref = self.x.copy()
        with torch.no_grad():
            for rbm in dbn.rbm_layers:
                hidden = rbm.get_hidden(torch.FloatTensor(ref).to(dbn.device))
                ref = hidden[:, rbm.num_visible :].cpu().numpy()
        out = dbn.forward(self.x)
        self.assertTrue(np.allclose(out, ref))
        self.assertEqual(out.dtype, np.float32)

    def test_zero_layer_passthrough(self):
        dbn = _make_dbn([])
        self.assertTrue(np.allclose(dbn.forward(self.x), self.x))

    def test_untrained_model_rejected(self):
        dbn = UnsupervisedDBN(hidden_layers_structure=[3])
        with self.assertRaises(ValueError):
            dbn.forward(self.x)

    def test_unbuilt_model_rejected(self):
        dbn = UnsupervisedDBN(hidden_layers_structure=[3])
        dbn.mark_as_trained()
        with self.assertRaises(ValueError):
            dbn.forward(self.x)

    def test_transform_matches_forward(self):
        dbn = _make_dbn([4, 3])
        self.assertTrue(np.allclose(dbn.transform(self.x), dbn.forward(self.x)))


if __name__ == "__main__":
    unittest.main()

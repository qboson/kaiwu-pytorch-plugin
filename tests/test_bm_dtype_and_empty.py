"""Regression tests for BoltzmannMachine dtype preservation and empty batches."""

import unittest

import numpy as np
import torch

from kaiwu.torch_plugin import BoltzmannMachine


class _OnesSampler:
    """Minimal deterministic sampler returning all +1 spin rows."""

    def solve(self, ising_mat):
        return np.ones((2, ising_mat.shape[0]), dtype=np.int8)


class TestBoltzmannMachineSamplingDtype(unittest.TestCase):
    """Ensure Gibbs and conditional sampling preserve model dtype and handle edge inputs."""

    def test_gibbs_sample_preserves_float64_and_bfloat16(self):
        """gibbs_sample works and keeps model dtype for float64 and bfloat16 models."""
        for dtype in (torch.float64, torch.bfloat16):
            with self.subTest(dtype=dtype):
                bm = BoltzmannMachine(num_nodes=6).to(dtype)
                samples = bm.gibbs_sample(num_steps=3, num_sample=4)
                self.assertEqual(samples.dtype, dtype)
                self.assertEqual(tuple(samples.shape), (4, 6))

                visible = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
                cond = bm.gibbs_sample(num_steps=3, s_visible=visible)
                self.assertEqual(cond.dtype, dtype)
                torch.testing.assert_close(cond[:, :2], visible.to(dtype))

    def test_gibbs_sample_rejects_invalid_visible_shape(self):
        """Visible states with wrong rank or too many columns raise ValueError."""
        bm = BoltzmannMachine(num_nodes=4)
        with self.assertRaises(ValueError):
            bm.gibbs_sample(num_steps=1, s_visible=torch.ones(2))
        with self.assertRaises(ValueError):
            bm.gibbs_sample(num_steps=1, s_visible=torch.ones(2, 5))

    def test_condition_sample_handles_empty_batch_and_mixed_dtype(self):
        """Empty visible batches return empty states and mixed dtypes convert cleanly."""
        bm = BoltzmannMachine(num_nodes=5).double()
        empty = bm.condition_sample(_OnesSampler(), torch.empty(0, 2), dtype=torch.float64)
        self.assertEqual(tuple(empty.shape), (0, 5))
        self.assertEqual(empty.dtype, torch.float64)

        visible = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
        sampled = bm.condition_sample(_OnesSampler(), visible, dtype=torch.float64)
        self.assertEqual(tuple(sampled.shape), (2, 5))
        self.assertEqual(sampled.dtype, torch.float64)
        torch.testing.assert_close(sampled[:, :2], visible.double().expand(2, -1))


if __name__ == "__main__":
    unittest.main()

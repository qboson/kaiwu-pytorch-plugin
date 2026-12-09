"""Regression tests for AbstractBoltzmannMachine.sample() dtype, device, and shape handling."""

import unittest

import numpy as np
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.bm.abstract_boltzmann_machine import (
    AbstractBoltzmannMachine,
)


class _BFloat16BM(AbstractBoltzmannMachine):
    """Minimal AbstractBoltzmannMachine subclass supporting bfloat16 parameters."""

    def __init__(self, num_nodes=4, device="cpu"):
        super().__init__(device=device)
        self.num_nodes = num_nodes
        self.weights = torch.nn.Parameter(
            torch.zeros(num_nodes, dtype=torch.bfloat16, device=self.device)
        )

    def _to_ising_matrix(self):
        return np.zeros((self.num_nodes + 1, self.num_nodes + 1), dtype=np.float32)

    def forward(self, s_all):
        return s_all @ self.weights


class _FixedSampler:
    """Deterministic sampler returning a preconfigured array."""

    def __init__(self, fn):
        self._fn = fn

    def solve(self, ising_mat):
        return self._fn(ising_mat)


class TestAbstractBoltzmannMachineSample(unittest.TestCase):
    """Verify sample() preserves model dtype/device and validates solver output."""

    def test_device_string_is_normalized_to_torch_device(self):
        """Passing a string device stores a torch.device instance."""
        bm = BoltzmannMachine(4, device="cpu")
        self.assertIsInstance(bm.device, torch.device)
        self.assertEqual(bm.device, torch.device("cpu"))

    def test_sample_matches_parameter_dtype_for_bm_and_rbm(self):
        """Samples match parameter dtype across float16, float32, float64, and bfloat16."""
        sampler = _FixedSampler(
            lambda mat: np.ones((3, mat.shape[0]), dtype=np.float32)
        )
        for dtype in (torch.float16, torch.float32, torch.float64):
            bm = BoltzmannMachine(4, device="cpu").to(dtype=dtype)
            s_neg = bm.sample(sampler)
            self.assertEqual(s_neg.dtype, dtype)
            self.assertEqual(s_neg.device, torch.device("cpu"))
            self.assertEqual(s_neg.shape, (3, 4))
            s_pos = torch.ones((2, 4), dtype=dtype)
            loss = bm.objective(s_pos, s_neg)
            self.assertEqual(loss.dtype, dtype)
            loss.backward()

            rbm = RestrictedBoltzmannMachine(2, 2, device="cpu").to(dtype=dtype)
            rbm_neg = rbm.sample(sampler)
            self.assertEqual(rbm_neg.dtype, dtype)
            self.assertEqual(rbm_neg.shape, (3, 4))
            rbm_loss = rbm.objective(s_pos, rbm_neg)
            self.assertEqual(rbm_loss.dtype, dtype)
            rbm_loss.backward()

        bf16_bm = _BFloat16BM(4, device="cpu")
        bf16_neg = bf16_bm.sample(sampler)
        self.assertEqual(bf16_neg.dtype, torch.bfloat16)
        bf16_bm(bf16_neg).sum().backward()

    def test_sample_accepts_single_1d_spin_vector(self):
        """A single 1D solution vector of length N + 1 produces shape (1, N)."""
        bm = BoltzmannMachine(4, device="cpu")
        sampler = _FixedSampler(
            lambda mat: np.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        )
        samples = bm.sample(sampler)
        self.assertEqual(samples.shape, (1, 4))
        torch.testing.assert_close(
            samples, torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
        )

    def test_sample_rejects_none_empty_and_malformed_shapes(self):
        """Invalid solver returns raise a clear RuntimeError."""
        bm = BoltzmannMachine(4, device="cpu")
        bad_outputs = [
            lambda _mat: None,
            lambda mat: np.empty((0, mat.shape[0]), dtype=np.float32),
            lambda mat: np.ones((2, mat.shape[0] - 1), dtype=np.float32),
            lambda mat: np.ones((1, 2, mat.shape[0]), dtype=np.float32),
        ]
        for fn in bad_outputs:
            with self.assertRaises(RuntimeError):
                bm.sample(_FixedSampler(fn))


if __name__ == "__main__":
    unittest.main()

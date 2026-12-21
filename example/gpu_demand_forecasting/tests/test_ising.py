"""Ising energy mapping and spin decoding tests."""
from __future__ import annotations

import unittest

import numpy as np

from gpu_forecasting.samplers.ising import (
    IsingError,
    N_SPINS,
    build_ising,
    crbm_energy_bits,
    decode_spins,
    ising_energy,
    spin_constant,
    verify_energy_mapping,
)


class IsingTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.a = rng.normal(0.0, 0.2, size=28)
        self.b = rng.normal(0.0, 0.2, size=8)
        self.W = rng.normal(0.0, 0.1, size=(28, 8))

    def test_matrix_shape_symmetry(self):
        J = build_ising(self.a, self.b, self.W)
        self.assertEqual(J.shape, (N_SPINS, N_SPINS))
        self.assertTrue(np.allclose(J, J.T))

    def test_energy_identity(self):
        result = verify_energy_mapping(self.a, self.b, self.W, n_states=2048, seed=7)
        self.assertTrue(result["passed"])
        self.assertLess(result["max_abs_H_minus_E_minus_C"], 1e-10)
        self.assertEqual(result["n_spins"], 37)

    def test_energy_identity_manual(self):
        rng = np.random.default_rng(9)
        x = rng.integers(0, 2, size=(100, 36)).astype(np.float64)
        s = np.column_stack([2.0 * x - 1.0, np.ones(100)])
        J = build_ising(self.a, self.b, self.W)
        err = np.max(np.abs(ising_energy(s, J) - crbm_energy_bits(x, self.a, self.b, self.W)
                            - spin_constant(self.a, self.b, self.W)))
        self.assertLess(err, 1e-10)

    def test_decode_spins_requires_aux_plus_one(self):
        rng = np.random.default_rng(5)
        spins = rng.choice([-1.0, 1.0], size=(40, 37))
        spins[:, -1] = 1.0
        visible, hidden, aux = decode_spins(spins)
        self.assertEqual(visible.shape, (40, 28))
        self.assertEqual(hidden.shape, (40, 8))
        self.assertTrue(np.all(aux == 1))
        self.assertTrue(np.all((visible == 0) | (visible == 1)))
        self.assertTrue(np.all((hidden == 0) | (hidden == 1)))
        decoded = ((spins[:, :36] + 1) // 2).astype(np.int8)
        self.assertTrue(np.array_equal(np.concatenate([visible, hidden], axis=1), decoded))

    def test_decode_spins_rejects_aux_minus_one(self):
        rng = np.random.default_rng(6)
        spins = rng.choice([-1.0, 1.0], size=(8, 37))
        spins[0, -1] = -1.0
        with self.assertRaises(IsingError):
            decode_spins(spins)


if __name__ == "__main__":
    unittest.main()

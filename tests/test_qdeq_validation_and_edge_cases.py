"""Regression tests for QDEQ config validation and numerical edge cases."""

import math
import unittest

import numpy as np
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig
from kaiwu.torch_plugin.quantum_ai.qdeq import (
    _anderson_solver,
    _ising_fixed_point_solver,
    _sample_coefficients,
)


class _DummyLayer(torch.nn.Module):
    """Minimal contractive layer for construction and solver tests."""

    def forward(self, z, x):
        """Returns ``0.5 * z + x``."""
        return 0.5 * z + x


class _FixedRowsSampler:
    """Test double that returns caller-specified spin rows."""

    def __init__(self, rows):
        self.rows = rows

    def solve(self, _ising_mat):
        """Returns preconfigured spin rows."""
        return self.rows


class TestQDEQConfigValidation(unittest.TestCase):
    """Parameter validation in QDEQConfig and QDEQ.__init__."""

    def test_defaults_remain_unchanged(self):
        """Default QDEQConfig values are preserved and accepted."""
        cfg = QDEQConfig()
        self.assertEqual(cfg.f_thres, 12)
        self.assertEqual(cfg.b_thres, 25)
        self.assertEqual(cfg.f_eps, 1e-3)
        self.assertEqual(cfg.b_eps, 1e-3)
        self.assertEqual(cfg.stop_mode, "rel")
        self.assertEqual(cfg.num_basis, 8)
        self.assertEqual(cfg.coeff_bits, 8)
        self.assertEqual(cfg.coeff_range, 2.0)
        self.assertEqual(cfg.fd_eps, 1e-3)
        self.assertEqual(cfg.history_size, 4)
        self.assertEqual(cfg.anderson_m, 6)
        self.assertEqual(cfg.anderson_lam, 1e-4)
        self.assertEqual(cfg.jac_loss_vecs, 0)

    def test_valid_boundary_and_numpy_values_accepted(self):
        """Zero tolerances/counts where allowed and numpy scalars are valid."""
        cfg = QDEQConfig(
            f_thres=0,
            b_thres=0,
            f_eps=0.0,
            b_eps=0.0,
            num_basis=np.int64(1),
            coeff_bits=np.int32(1),
            coeff_range=0.0,
            fd_eps=np.float32(1e-6),
            history_size=0,
            anderson_m=0,
            anderson_lam=0.0,
            jac_loss_vecs=0,
        )
        deq = QDEQ(_DummyLayer(), _FixedRowsSampler(np.ones((1, 2))), cfg)
        self.assertIs(deq.config, cfg)

    def test_rejects_non_positive_required_positive_params(self):
        """num_basis, coeff_bits, and fd_eps must be strictly positive."""
        cases = [
            ("num_basis", 0),
            ("num_basis", -1),
            ("num_basis", True),
            ("num_basis", 2.5),
            ("coeff_bits", 0),
            ("coeff_bits", -2),
            ("coeff_bits", False),
            ("coeff_bits", 1.5),
            ("fd_eps", 0.0),
            ("fd_eps", -1e-3),
            ("fd_eps", True),
            ("fd_eps", float("nan")),
            ("fd_eps", float("inf")),
            ("fd_eps", float("-inf")),
        ]
        for field, bad_value in cases:
            with self.subTest(field=field, value=bad_value):
                with self.assertRaises(ValueError):
                    QDEQConfig(**{field: bad_value})

    def test_rejects_negative_and_non_finite_params(self):
        """Count and non-negative float fields reject negative/non-finite inputs."""
        int_fields = ("f_thres", "b_thres", "history_size", "anderson_m", "jac_loss_vecs")
        for field in int_fields:
            for bad_value in (-1, -10, False, 1.5):
                with self.subTest(field=field, value=bad_value):
                    with self.assertRaises(ValueError):
                        QDEQConfig(**{field: bad_value})

        float_fields = ("f_eps", "b_eps", "coeff_range", "anderson_lam")
        for field in float_fields:
            for bad_value in (-1e-6, -1.0, True, float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, value=bad_value):
                    with self.assertRaises(ValueError):
                        QDEQConfig(**{field: bad_value})

    def test_qdeq_init_revalidates_mutated_config(self):
        """Mutating a QDEQConfig after creation is caught in QDEQ.__init__."""
        cfg = QDEQConfig()
        cfg.num_basis = 0
        with self.assertRaises(ValueError):
            QDEQ(_DummyLayer(), None, cfg)

        cfg_ok = QDEQConfig(stop_mode="invalid")
        with self.assertRaises(ValueError):
            QDEQ(_DummyLayer(), None, cfg_ok)


class TestJacobianLossEdgeCases(unittest.TestCase):
    """Edge-case behavior for QDEQ.jacobian_loss."""

    def test_non_positive_vecs_returns_scalar_zero_tensor(self):
        """vecs <= 0 returns a 0-D tensor matching z_star dtype and device."""
        for dtype in (torch.float32, torch.float64):
            for vecs in (0, -3):
                with self.subTest(dtype=dtype, vecs=vecs):
                    z_star = torch.randn(2, 4, dtype=dtype, requires_grad=True)
                    new_z = 0.5 * z_star
                    loss = QDEQ.jacobian_loss(new_z, z_star, vecs=vecs)
                    self.assertIsInstance(loss, torch.Tensor)
                    self.assertEqual(loss.shape, ())
                    self.assertEqual(loss.dtype, dtype)
                    self.assertEqual(loss.device, z_star.device)
                    self.assertEqual(loss.item(), 0.0)

    def test_empty_z_star_returns_zero_tensor_without_zero_division(self):
        """Empty z_star tensor returns scalar zero without ZeroDivisionError."""
        for vecs in (0, 2):
            with self.subTest(vecs=vecs):
                z_star = torch.empty(0, 4, dtype=torch.float64, requires_grad=True)
                new_z = 0.5 * z_star
                loss = QDEQ.jacobian_loss(new_z, z_star, vecs=vecs)
                self.assertIsInstance(loss, torch.Tensor)
                self.assertEqual(loss.shape, ())
                self.assertEqual(loss.dtype, torch.float64)
                self.assertEqual(loss.device, z_star.device)
                self.assertEqual(loss.item(), 0.0)

    def test_unused_z_star_returns_zero_tensor(self):
        """When new_z does not depend on z_star, allow_unused=True yields zero tensor."""
        torch.manual_seed(0)
        x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        z_star = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        new_z = 2.0 * x
        loss = QDEQ.jacobian_loss(new_z, z_star, vecs=3)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertEqual(loss.dtype, z_star.dtype)
        self.assertEqual(loss.device, z_star.device)
        self.assertEqual(loss.item(), 0.0)

    def test_differentiable_path_preserved(self):
        """Non-trivial dependency still estimates Jacobian norm and backpropagates."""
        torch.manual_seed(42)
        weight = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        z_star = torch.randn(3, 16, dtype=torch.float64, requires_grad=True)
        loss = QDEQ.jacobian_loss(weight * z_star, z_star, vecs=20)
        self.assertEqual(loss.shape, ())
        self.assertEqual(loss.dtype, torch.float64)
        self.assertAlmostEqual(loss.item(), 0.25, delta=0.05)
        loss.backward()
        self.assertIsNotNone(weight.grad)
        self.assertGreater(weight.grad.item(), 0.0)


class TestAndersonSolverNonFinite(unittest.TestCase):
    """Early stopping on NaN/Inf residuals in _anderson_solver."""

    def test_stops_early_on_nan_residual_and_keeps_best_finite_iterate(self):
        """A NaN appearing after a valid step stops immediately before threshold."""
        calls = {"count": 0}
        target = torch.tensor([[1.0, 2.0]], dtype=torch.float64)

        def flaky_map(z):
            calls["count"] += 1
            if calls["count"] >= 4:
                return torch.full_like(z, float("nan"))
            return 0.5 * z + 0.5 * target

        z0 = torch.zeros(1, 2, dtype=torch.float64)
        cfg = QDEQConfig(stop_mode="rel", anderson_m=4, anderson_lam=1e-4)
        best_z, stats = _anderson_solver(flaky_map, z0, cfg, threshold=20, eps=1e-12)

        self.assertEqual(calls["count"], 4)
        self.assertLess(stats["nstep"], 20)
        self.assertTrue(torch.isfinite(best_z).all())
        self.assertTrue(math.isfinite(stats["residual"]))

    def test_stops_early_on_inf_residual(self):
        """An Inf residual stops early without wasting remaining iterations."""
        calls = {"count": 0}

        def exploding_map(z):
            calls["count"] += 1
            if calls["count"] >= 4:
                return torch.full_like(z, float("inf"))
            return 0.5 * z + 1.0

        z0 = torch.zeros(1, 2, dtype=torch.float64)
        cfg = QDEQConfig(stop_mode="abs", anderson_m=4, anderson_lam=1e-4)
        best_z, stats = _anderson_solver(exploding_map, z0, cfg, threshold=20, eps=1e-12)

        self.assertEqual(calls["count"], 4)
        self.assertLess(stats["nstep"], 20)
        self.assertTrue(torch.isfinite(best_z).all())
        self.assertTrue(math.isfinite(stats["residual"]))

    def test_stops_immediately_when_seed_step_is_non_finite(self):
        """Non-finite values during initial seeding exit before linear solve."""
        for bad in (float("nan"), float("inf")):
            with self.subTest(bad=bad):
                calls = {"count": 0}

                def bad_seed_map(z, counter=calls, fill_value=bad):
                    counter["count"] += 1
                    return torch.full_like(z, fill_value)

                z0 = torch.zeros(1, 2, dtype=torch.float64)
                cfg = QDEQConfig(stop_mode="rel")
                best_z, stats = _anderson_solver(bad_seed_map, z0, cfg, threshold=15, eps=1e-6)

                self.assertEqual(calls["count"], 2)
                self.assertEqual(stats["nstep"], 0)
                self.assertEqual(stats["residual"], float("inf"))
                torch.testing.assert_close(best_z, z0)


class TestSampleCoefficientsNonFinite(unittest.TestCase):
    """Non-finite objective/candidate filtering in _sample_coefficients."""

    def setUp(self):
        self.cfg = QDEQConfig(num_basis=2, coeff_bits=2, coeff_range=1.0)
        self.g_mat = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float64)
        self.residual = torch.tensor([0.5, -0.5], dtype=torch.float64)
        self.res_norm = float(self.residual.norm().item())
        # num_basis * coeff_bits + 1 auxiliary spin = 5 spins per row.
        self.spin_len = self.cfg.num_basis * self.cfg.coeff_bits + 1

    def _decode_row(self, spin_row):
        """Reference decoding matching the binary encoding in _sample_coefficients."""
        scale = self.cfg.coeff_range * self.res_norm / math.sqrt(self.cfg.num_basis)
        offset = np.full(self.cfg.num_basis, -scale)
        weights = (
            2.0 * scale / (2**self.cfg.coeff_bits - 1) * 2.0 ** np.arange(self.cfg.coeff_bits)
        )
        enc = np.kron(np.eye(self.cfg.num_basis), weights)
        bits = (spin_row[:-1] * spin_row[-1] + 1) / 2
        return offset + bits @ enc.T

    def test_ignores_nan_and_inf_rows_and_selects_finite_candidate(self):
        """Non-finite rows are skipped rather than picked by np.argmin."""
        for bad in (float("nan"), float("inf")):
            with self.subTest(bad=bad):
                good_row = np.array([-1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float64)
                bad_row = np.array([bad, 1.0, -1.0, 1.0, 1.0], dtype=np.float64)
                rows = np.stack([bad_row, good_row])
                coeff = _sample_coefficients(
                    self.g_mat, self.residual, self.res_norm, _FixedRowsSampler(rows), self.cfg
                )
                self.assertIsNotNone(coeff)
                np.testing.assert_allclose(coeff, self._decode_row(good_row))

    def test_returns_none_when_all_rows_non_finite(self):
        """Returns None when every returned row yields non-finite objective/coeffs."""
        for bad_values in (
            [[float("nan")] * self.spin_len],
            [[float("inf")] * self.spin_len, [float("-inf")] * self.spin_len],
            [[1e308] * self.spin_len],
        ):
            with self.subTest(bad_values=bad_values[0][0]):
                rows = np.asarray(bad_values, dtype=np.float64)
                coeff = _sample_coefficients(
                    self.g_mat, self.residual, self.res_norm, _FixedRowsSampler(rows), self.cfg
                )
                self.assertIsNone(coeff)

    def test_ising_solver_exits_cleanly_on_all_non_finite_samples(self):
        """_ising_fixed_point_solver stops safely when _sample_coefficients returns None."""
        torch.manual_seed(0)
        z0 = torch.zeros(1, 2, dtype=torch.float64)
        rows = np.full((2, self.spin_len), float("nan"), dtype=np.float64)
        best_z, stats = _ising_fixed_point_solver(
            lambda z: 0.5 * z + 1.0,
            z0,
            _FixedRowsSampler(rows),
            self.cfg,
            threshold=10,
            eps=1e-6,
        )
        torch.testing.assert_close(best_z, z0)
        self.assertEqual(stats["nstep"], 0)
        self.assertTrue(torch.isfinite(best_z).all())

    def test_selects_best_among_all_finite_rows(self):
        """Normal finite candidates still pick the minimum linearized objective."""
        row_a = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        row_b = np.array([-1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)
        rows = np.stack([row_a, row_b])
        hess = (self.g_mat @ self.g_mat.T).numpy()
        grad = (self.g_mat @ self.residual).numpy()
        coeff_a = self._decode_row(row_a)
        coeff_b = self._decode_row(row_b)
        obj_a = 0.5 * coeff_a @ hess @ coeff_a + coeff_a @ grad
        obj_b = 0.5 * coeff_b @ hess @ coeff_b + coeff_b @ grad
        expected = coeff_a if obj_a <= obj_b else coeff_b

        got = _sample_coefficients(
            self.g_mat, self.residual, self.res_norm, _FixedRowsSampler(rows), self.cfg
        )
        np.testing.assert_allclose(got, expected)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for QDEQ low-precision backward, empty batches, and early stop."""

import unittest

import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig
from test_qdeq import LinearLayer, LocalSearchSampler


class TestQDEQAndersonRobustness(unittest.TestCase):
    """Low-precision, empty-batch, and early-convergence backward behavior."""

    def test_low_precision_backward_matches_implicit_gradient(self):
        """FP16 and BF16 inputs run implicit backward without linalg.solve errors."""
        base_layer = LinearLayer(dim=4, seed=7)
        x_ref = torch.randn(2, 4, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
        eye = torch.eye(4, dtype=torch.float64)
        expected = torch.linalg.solve(eye - base_layer.weight.detach().T, torch.ones(4, 2, dtype=torch.float64)).T

        for dtype, atol in ((torch.float16, 3e-2), (torch.bfloat16, 8e-2)):
            with self.subTest(dtype=dtype):
                layer = LinearLayer(dim=4, seed=7).to(dtype)
                x = x_ref.to(dtype).detach().requires_grad_()
                cfg = QDEQConfig(f_thres=15, f_eps=1e-3, b_thres=25, b_eps=1e-3)
                deq = QDEQ(layer, LocalSearchSampler(), cfg)
                out = deq(x)
                out.sum().backward()
                self.assertEqual(x.grad.dtype, dtype)
                self.assertTrue(torch.isfinite(x.grad).all())
                torch.testing.assert_close(x.grad.double(), expected, rtol=5e-2, atol=atol)

    def test_autocast_bfloat16_backward_succeeds(self):
        """Running QDEQ under CPU bfloat16 autocast produces finite gradients."""
        layer = LinearLayer(dim=4, seed=5).float()
        x = torch.randn(2, 4, requires_grad=True)
        deq = QDEQ(layer, LocalSearchSampler(), QDEQConfig(f_thres=10, b_thres=15))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = deq(x)
        out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_empty_batch_forward_and_backward(self):
        """Zero-sized batches return empty outputs and empty gradients without crashing."""
        layer = LinearLayer(dim=4, seed=1).float()
        x = torch.empty(0, 4, requires_grad=True)
        deq = QDEQ(layer, LocalSearchSampler(), QDEQConfig(f_thres=4, b_thres=6))
        out = deq(x)
        self.assertEqual(tuple(out.shape), (0, 4))
        out.sum().backward()
        self.assertEqual(tuple(x.grad.shape), (0, 4))
        self.assertEqual(deq.get_last_stats()["backward_nstep"], 0)

    def test_seed_step_convergence_stops_without_singular_solve(self):
        """Zero-Jacobian layers converge on seed step even with anderson_lam=0."""

        class ZeroJacobianLayer(torch.nn.Module):
            """Depends only on x, so d(layer)/dz = 0 and y = g in one step."""

            def forward(self, z, x):
                return 0.0 * z + 2.0 * x

        x = torch.randn(2, 4, requires_grad=True)
        cfg = QDEQConfig(f_thres=4, b_thres=6, anderson_lam=0.0)
        deq = QDEQ(ZeroJacobianLayer(), LocalSearchSampler(), cfg)
        deq(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))
        self.assertEqual(deq.get_last_stats()["backward_nstep"], 1)


if __name__ == "__main__":
    unittest.main()

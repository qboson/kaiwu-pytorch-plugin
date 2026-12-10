"""QDEQ public interface, solver and gradient tests."""

import gc
import unittest
import weakref

import numpy as np
import torch

import kaiwu.torch_plugin as plugin
from kaiwu.torch_plugin import QDEQ, QDEQConfig


class LocalSearchSampler:
    """Deterministic stand-in for a Kaiwu optimizer that needs no license.

    Like the Kaiwu optimizers it maximises ``s^T J s`` over spins ``s``, here
    by single-spin-flip descent from a few random starts. Each start is
    returned as one solution row.
    """

    def __init__(self, restarts=4, seed=0):
        self.restarts = restarts
        self.seed = seed

    def solve(self, ising_mat):
        """Returns one locally optimal spin row per restart."""
        rng = np.random.default_rng(self.seed)
        coupling = (ising_mat + ising_mat.T) / 2
        np.fill_diagonal(coupling, 0.0)
        rows = []
        for _ in range(self.restarts):
            spins = rng.choice([-1.0, 1.0], size=coupling.shape[0])
            field = coupling @ spins
            while True:
                # Flipping spin i changes s^T J s by -4 s_i (J s)_i.
                gain = -4.0 * spins * field
                i = int(np.argmax(gain))
                if gain[i] <= 1e-12:
                    break
                spins[i] = -spins[i]
                field += 2.0 * spins[i] * coupling[:, i]
            rows.append(spins.copy())
        return np.stack(rows)


class LinearLayer(torch.nn.Module):
    """layer(z, x) = W z + x with spectral norm 0.5, so z* = (I - W)^-1 x."""

    def __init__(self, dim=6, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        weight = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
        self.weight = torch.nn.Parameter(0.5 * weight / torch.linalg.matrix_norm(weight, 2))

    def forward(self, z, x):
        """Returns ``W z + x``."""
        return z @ self.weight.T + x


def solve_config(**kwargs):
    """Tight tolerances so results can be compared with the analytic solution."""
    defaults = {"f_thres": 40, "f_eps": 1e-6, "b_thres": 80, "b_eps": 1e-11}
    defaults.update(kwargs)
    return QDEQConfig(**defaults)


class TestQDEQConstruction(unittest.TestCase):
    """Exports and argument validation."""

    def test_exported_names(self):
        """QDEQ and QDEQConfig are exported by the package."""
        self.assertIn("QDEQ", plugin.__all__)
        self.assertIn("QDEQConfig", plugin.__all__)

    def test_forward_requires_sampler(self):
        """Solving the fixed point without a sampler raises."""
        with self.assertRaises(ValueError):
            QDEQ(LinearLayer(), None)(torch.zeros(1, 6, dtype=torch.float64))

    def test_rejects_unknown_stop_mode(self):
        """Unknown stop-mode names are rejected at construction."""
        with self.assertRaises(ValueError):
            QDEQ(LinearLayer(), LocalSearchSampler(), QDEQConfig(stop_mode="max"))


class TestIsingForward(unittest.TestCase):
    """The Ising forward solver reaches the analytic fixed point."""

    def setUp(self):
        self.layer = LinearLayer()
        self.x = torch.randn(3, 6, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        eye = torch.eye(6, dtype=torch.float64)
        self.exact = torch.linalg.solve(eye - self.layer.weight.detach(), self.x.T).T

    def test_converges_to_fixed_point(self):
        """Ising steps reach (I - W)^-1 x."""
        deq = QDEQ(self.layer, LocalSearchSampler(), solve_config()).eval()
        out = deq(self.x)
        stats = deq.get_last_stats()
        torch.testing.assert_close(out, self.exact, rtol=1e-5, atol=1e-5)
        self.assertLess(stats["forward_residual"], 1e-6)
        self.assertGreater(stats["forward_sampler_time"], 0.0)


class TestImplicitGradient(unittest.TestCase):
    """Gradients equal the implicit-function-theorem gradient (I - W^T)^-1 g."""

    def setUp(self):
        self.layer = LinearLayer()
        self.x = torch.randn(3, 6, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
        self.x.requires_grad_()
        self.weight = torch.linspace(-1, 1, 18, dtype=torch.float64).view(3, 6)
        eye = torch.eye(6, dtype=torch.float64)
        self.expected = torch.linalg.solve(eye - self.layer.weight.detach().T, self.weight.T).T

    def test_gradient_matches_implicit_function_theorem(self):
        """Input and parameter gradients come from the implicit backward pass."""
        deq = QDEQ(self.layer, LocalSearchSampler(), solve_config())
        (deq(self.x) * self.weight).sum().backward()
        torch.testing.assert_close(self.x.grad, self.expected, rtol=1e-5, atol=1e-5)
        self.assertIsNotNone(self.layer.weight.grad)
        self.assertGreater(deq.get_last_stats()["backward_nstep"], 0)

    def test_eval_mode_builds_no_implicit_graph(self):
        """Evaluation without gradients attaches no backward hook."""
        deq = QDEQ(self.layer, LocalSearchSampler(), solve_config()).eval()
        with torch.no_grad():
            out = deq(self.x)
        self.assertFalse(out.requires_grad)
        self.assertNotIn("backward_nstep", deq.get_last_stats())

    def test_jacobian_loss_keeps_implicit_gradient(self):
        """Adding the regulariser leaves the implicit gradient of the output unchanged."""
        deq = QDEQ(self.layer, LocalSearchSampler(), solve_config(jac_loss_vecs=2))
        out = deq(self.x)
        (out.sum() + deq.last_jac_loss).backward()
        eye = torch.eye(6, dtype=torch.float64)
        ones = torch.ones(6, 3, dtype=torch.float64)
        expected = torch.linalg.solve(eye - self.layer.weight.detach().T, ones).T
        torch.testing.assert_close(self.x.grad, expected, rtol=1e-5, atol=1e-5)


class TestHooksAndRegulariser(unittest.TestCase):
    """Subclass contexts and the Jacobian regulariser."""

    def test_contexts_wrap_solve_and_reattach(self):
        """solve_context wraps every no-grad call and reattach_context the final call."""
        events = []

        class Layer(torch.nn.Module):
            """Contraction that records whether each call tracks gradients."""

            def forward(self, z, x):
                """Returns ``z / 2 + x``."""
                events.append("grad" if torch.is_grad_enabled() else "nograd")
                return 0.5 * z + x

        class Recorder:
            """Context manager that records entry and exit."""

            def __init__(self, name):
                self.name = name

            def __enter__(self):
                events.append(self.name + ":enter")

            def __exit__(self, *exc):
                events.append(self.name + ":exit")

        class HookedQDEQ(QDEQ):
            """QDEQ with recording contexts."""

            def solve_context(self):
                """Records the solve phase."""
                return Recorder("solve")

            def reattach_context(self):
                """Records the final layer call."""
                return Recorder("reattach")

        HookedQDEQ(Layer(), LocalSearchSampler(), QDEQConfig(f_thres=4))(torch.randn(2, 4))
        self.assertEqual(events[0], "solve:enter")
        self.assertEqual(events[-3:], ["reattach:enter", "grad", "reattach:exit"])
        self.assertNotIn("grad", events[:-3])

    def test_jacobian_loss_estimate(self):
        """For J = I / 2 the estimate is close to 0.25."""
        z = torch.randn(4, 64, dtype=torch.float64, requires_grad=True)
        self.assertAlmostEqual(QDEQ.jacobian_loss(0.5 * z, z, vecs=50).item(), 0.25, delta=0.02)


class TestCustomForwardSolver(unittest.TestCase):
    """Subclasses can replace the forward solver and keep the implicit backward pass."""

    def test_override_solve_fixed_point(self):
        """A plain-iteration subclass needs no sampler and gets the implicit gradient."""

        class IteratedQDEQ(QDEQ):
            """QDEQ whose forward fixed point is found by plain iteration."""

            def solve_fixed_point(self, func, z0):
                """Iterates ``z <- func(z)`` a fixed number of times."""
                z = z0
                for _ in range(200):
                    z = func(z)
                return z, {"nstep": 200}

        layer = LinearLayer()
        x = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
        deq = IteratedQDEQ(layer, None, solve_config())
        out = deq(x)
        eye = torch.eye(6, dtype=torch.float64)
        exact = torch.linalg.solve(eye - layer.weight.detach(), x.detach().T).T
        torch.testing.assert_close(out, exact, rtol=1e-8, atol=1e-8)

        out.sum().backward()
        ones = torch.ones(6, 3, dtype=torch.float64)
        expected = torch.linalg.solve(eye - layer.weight.detach().T, ones).T
        torch.testing.assert_close(x.grad, expected, rtol=1e-5, atol=1e-5)
        self.assertEqual(deq.get_last_stats()["forward_nstep"], 200)


class _IteratedQDEQ(QDEQ):
    """QDEQ whose forward fixed point is found by plain iteration."""

    def solve_fixed_point(self, func, z0):
        """Iterates ``z <- func(z)`` a fixed number of times."""
        z = z0
        for _ in range(250):
            z = func(z)
        return z, {"nstep": 250}


class TestRetainedGraphImplicitGradient(unittest.TestCase):
    """Implicit backward hook stays active across repeated VJPs on one graph."""

    @staticmethod
    def _analytic_implicit(weight, upstream):
        eye = torch.eye(weight.shape[0], dtype=weight.dtype, device=weight.device)
        return torch.linalg.solve(eye - weight.T, upstream.T).T

    def test_retained_graph_second_backward_keeps_implicit_gradient(self):
        """Second backward on a retained graph keeps implicit x and weight gradients."""
        for batch_size in (1, 3):
            with self.subTest(batch_size=batch_size):
                layer = LinearLayer(dim=4, seed=3)
                gen = torch.Generator().manual_seed(7 + batch_size)
                x = torch.randn(batch_size, 4, generator=gen, dtype=torch.float64)
                x.requires_grad_()
                deq = _IteratedQDEQ(layer, None, solve_config(b_thres=100, b_eps=1e-12))

                out = deq(x)
                z_star = out.detach()
                g1 = torch.randn(batch_size, 4, generator=gen, dtype=torch.float64)
                g2 = torch.randn(batch_size, 4, generator=gen, dtype=torch.float64)
                weight = layer.weight.detach()
                expected_x1 = self._analytic_implicit(weight, g1)
                expected_x2 = self._analytic_implicit(weight, g2)
                expected_w1 = expected_x1.T @ z_star
                expected_w2 = expected_x2.T @ z_star

                (out * g1).sum().backward(retain_graph=True)
                torch.testing.assert_close(x.grad, expected_x1, rtol=1e-6, atol=1e-8)
                torch.testing.assert_close(layer.weight.grad, expected_w1, rtol=1e-6, atol=1e-8)
                first_steps = deq.get_last_stats()["backward_nstep"]
                self.assertGreater(first_steps, 1)

                x.grad = None
                layer.weight.grad = None
                (out * g2).sum().backward(retain_graph=True)
                torch.testing.assert_close(x.grad, expected_x2, rtol=1e-6, atol=1e-8)
                torch.testing.assert_close(layer.weight.grad, expected_w2, rtol=1e-6, atol=1e-8)
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(torch.isfinite(layer.weight.grad).all())

                # A zero upstream gradient converges in 1 step, proving stats refresh.
                x.grad = None
                layer.weight.grad = None
                (out * torch.zeros_like(out)).sum().backward()
                torch.testing.assert_close(x.grad, torch.zeros_like(x), rtol=0.0, atol=1e-12)
                self.assertEqual(deq.get_last_stats()["backward_nstep"], 1)

    def test_repeated_autograd_grad_keeps_implicit_gradient(self):
        """Multiple torch.autograd.grad calls on the same output all match (I - W^T)^-1 g."""
        layer = LinearLayer(dim=4, seed=5)
        gen = torch.Generator().manual_seed(17)
        x = torch.randn(2, 4, generator=gen, dtype=torch.float64, requires_grad=True)
        deq = _IteratedQDEQ(layer, None, solve_config(b_thres=100, b_eps=1e-12))
        out = deq(x)
        weight = layer.weight.detach()

        for idx in range(3):
            upstream = torch.randn(2, 4, generator=gen, dtype=torch.float64)
            expected = self._analytic_implicit(weight, upstream)
            gx = torch.autograd.grad((out * upstream).sum(), x, retain_graph=idx < 2)[0]
            torch.testing.assert_close(gx, expected, rtol=1e-6, atol=1e-8)

    def test_functional_jacobian_matches_analytic_inverse(self):
        """Default non-vectorized jacobian (repeated VJPs) matches (I - W)^-1."""
        layer = LinearLayer(dim=4, seed=9)
        x = torch.randn(1, 4, generator=torch.Generator().manual_seed(19), dtype=torch.float64)
        deq = _IteratedQDEQ(layer, None, solve_config(b_thres=100, b_eps=1e-12))

        jac = torch.autograd.functional.jacobian(deq, x).squeeze(0).squeeze(1)
        eye = torch.eye(4, dtype=torch.float64)
        expected = torch.linalg.solve(eye - layer.weight.detach(), eye)
        torch.testing.assert_close(jac, expected, rtol=1e-6, atol=1e-8)

    def test_nested_qdeq_preserves_inner_implicit_gradient(self):
        """Outer QDEQ backward VJPs keep the inner QDEQ implicit gradient active."""
        inner_layer = LinearLayer(dim=4, seed=11)
        outer_layer = LinearLayer(dim=4, seed=13)
        inner_deq = _IteratedQDEQ(inner_layer, None, solve_config(b_thres=100, b_eps=1e-12))

        class NestedLayer(torch.nn.Module):
            """Applies outer linear contraction driven by an inner QDEQ output."""

            def forward(self, z, x):
                """Returns ``W_out z + inner_deq(x)``."""
                return outer_layer(z, inner_deq(x))

        outer_deq = _IteratedQDEQ(NestedLayer(), None, solve_config(b_thres=100, b_eps=1e-12))
        x = torch.randn(2, 4, generator=torch.Generator().manual_seed(23), dtype=torch.float64)
        x.requires_grad_()
        upstream = torch.randn(
            2, 4, generator=torch.Generator().manual_seed(29), dtype=torch.float64
        )

        out = outer_deq(x)
        (out * upstream).sum().backward(retain_graph=True)

        # out = (I - W_out)^-1 (I - W_in)^-1 x => dL/dx = (I - W_in^T)^-1 (I - W_out^T)^-1 g.
        mid = self._analytic_implicit(outer_layer.weight.detach(), upstream)
        expected = self._analytic_implicit(inner_layer.weight.detach(), mid)
        torch.testing.assert_close(x.grad, expected, rtol=1e-5, atol=1e-7)

        x.grad = None
        upstream2 = torch.randn(
            2, 4, generator=torch.Generator().manual_seed(31), dtype=torch.float64
        )
        (out * upstream2).sum().backward()
        mid2 = self._analytic_implicit(outer_layer.weight.detach(), upstream2)
        expected2 = self._analytic_implicit(inner_layer.weight.detach(), mid2)
        torch.testing.assert_close(x.grad, expected2, rtol=1e-5, atol=1e-7)

    def test_hook_does_not_leak_output_tensors(self):
        """Output tensors are reclaimed after backward and when discarded without backward."""
        layer = LinearLayer(dim=4, seed=17)
        deq = _IteratedQDEQ(layer, None, solve_config(b_thres=100, b_eps=1e-12))

        def run_once(run_backward: bool):
            x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
            out = deq(x)
            ref = weakref.ref(out)
            if run_backward:
                out.sum().backward()
            return ref

        for run_backward in (True, False):
            with self.subTest(run_backward=run_backward):
                ref = run_once(run_backward)
                gc.collect()
                self.assertIsNone(ref())


if __name__ == "__main__":
    unittest.main()

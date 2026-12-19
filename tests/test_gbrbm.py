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

from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


class DummySampler:
    """Return fixed Ising spin solutions for GBRBM sampler tests."""

    def solve(self, ising_mat):
        """Return spin states with the last column as the gauge spin."""
        self.ising_shape = ising_mat.shape
        return np.array([[1, -1, 1], [-1, -1, -1]], dtype=np.float32)


class TestGaussianBernoulliRestrictedBoltzmannMachine(unittest.TestCase):
    """Unit tests for Gaussian-Bernoulli RBM."""

    def setUp(self) -> None:
        """Build a deterministic GBRBM for formula-based tests."""
        self.bm = GaussianBernoulliRestrictedBoltzmannMachine(
            num_visible=2,
            num_hidden=2,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        self.bm.mu.data = torch.tensor([1.0, -1.0], dtype=torch.float64)
        self.bm.log_var.data = torch.log(
            torch.tensor([4.0, 1.0], dtype=torch.float64)
        )
        self.bm.quadratic_coef.data = torch.tensor(
            [[2.0, -1.0], [0.5, 1.0]], dtype=torch.float64
        )
        self.bm.linear_bias.data = torch.tensor([0.25, -0.5], dtype=torch.float64)

    def test_constructor_matches_abstract_base(self):
        """GBRBM should initialize through the abstract base without dtype conflict."""
        self.assertEqual(self.bm.device, torch.device("cpu"))
        self.assertEqual(self.bm.dtype, torch.float64)
        self.assertEqual(self.bm.num_nodes, 4)
        self.assertEqual(self.bm.mu.dtype, torch.float64)

    def test_forward_energy_matches_manual_formula(self):
        """Forward should compute the Gaussian-Bernoulli energy."""
        s_all = torch.tensor(
            [[3.0, 0.0, 1.0, 0.0], [1.0, -2.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        s_gaussian = s_all[:, :2]
        s_bernoulli = s_all[:, 2:]
        expected = (
            0.5 * torch.sum((s_gaussian - self.bm.mu).square() / self.bm.var, dim=-1)
            - torch.sum(
                (s_gaussian / self.bm.var) @ self.bm.quadratic_coef * s_bernoulli,
                dim=-1,
            )
            - s_bernoulli @ self.bm.linear_bias
        )

        torch.testing.assert_close(self.bm(s_all), expected)

    def test_marginal_energy_matches_manual_formula(self):
        """Marginal energy should sum out the Bernoulli side analytically."""
        s_gaussian = torch.tensor([[3.0, 0.0], [1.0, -2.0]], dtype=torch.float64)
        logits = (
            (s_gaussian / self.bm.var) @ self.bm.quadratic_coef + self.bm.linear_bias
        )
        expected = (
            0.5 * torch.sum((s_gaussian - self.bm.mu).square() / self.bm.var, dim=-1)
            - torch.sum(torch.nn.functional.softplus(logits), dim=-1)
        )

        actual = self.bm.marginal_energy(s_gaussian)

        self.assertFalse(actual.requires_grad)
        torch.testing.assert_close(actual, expected)

    def test_positive_phase_energy_expectation_matches_manual_formula(self):
        """Positive phase should use Bernoulli probabilities from Gaussian data."""
        s_gaussian = torch.tensor([[3.0, 0.0], [1.0, -2.0]], dtype=torch.float64)
        prob_bernoulli = torch.sigmoid(
            (s_gaussian / self.bm.var) @ self.bm.quadratic_coef + self.bm.linear_bias
        )
        expected = (
            0.5 * torch.sum((s_gaussian - self.bm.mu).square() / self.bm.var, dim=-1)
            - torch.sum(
                (s_gaussian / self.bm.var) @ self.bm.quadratic_coef * prob_bernoulli,
                dim=-1,
            )
            - prob_bernoulli @ self.bm.linear_bias
        )

        torch.testing.assert_close(
            self.bm.positive_phase_energy_expectation(s_gaussian), expected
        )

    def test_positive_phase_can_disable_grad(self):
        """Positive phase should honor the enable_grad option."""
        s_gaussian = torch.tensor([[3.0, 0.0]], dtype=torch.float64)

        actual = self.bm.positive_phase_energy_expectation(
            s_gaussian,
            enable_grad=False,
        )

        self.assertFalse(actual.requires_grad)

    def test_get_ising_matrix_returns_bernoulli_side_matrix(self):
        """Ising matrix should cover only Bernoulli nodes plus gauge spin."""
        ising_mat = self.bm.get_ising_matrix()

        self.assertEqual(ising_mat.shape, (3, 3))
        np.testing.assert_allclose(ising_mat, ising_mat.T)

    def test_infer_from_gaussian_returns_probabilities(self):
        """Gaussian-side inference should expose Bernoulli probabilities."""
        s_gaussian = torch.tensor([[3.0, 0.0]], dtype=torch.float64)
        s_all = self.bm.infer_from_gaussian(s_gaussian, binarize=False)
        expected_prob = torch.sigmoid(
            (s_gaussian / self.bm.var) @ self.bm.quadratic_coef
            + self.bm.linear_bias
        )

        torch.testing.assert_close(s_all[:, :2], s_gaussian)
        torch.testing.assert_close(s_all[:, 2:], expected_prob)

    def test_infer_from_bernoulli_deterministic_mean(self):
        """Bernoulli-side deterministic inference should return Gaussian means."""
        s_bernoulli = torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
        s_all = self.bm.infer_from_bernoulli(s_bernoulli, no_random=True)
        expected_gaussian = s_bernoulli @ self.bm.quadratic_coef.t() + self.bm.mu

        torch.testing.assert_close(s_all[:, :2], expected_gaussian)
        torch.testing.assert_close(s_all[:, 2:], s_bernoulli)

    def test_autocast_preserves_reverse_threshold_and_training_gradient(self):
        """The reverse conditional must not round a negative logit to zero."""
        model = GaussianBernoulliRestrictedBoltzmannMachine(
            1, 1, quadratic_coef=torch.ones(1, 1), linear_bias=-torch.ones(1),
            dtype=torch.float32, device=torch.device("cpu"),
        )
        inputs = torch.tensor([[0.999]])
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
            state = model.infer_from_gaussian(inputs, no_random=True)
            loss = model.positive_phase_energy_expectation(inputs)
        loss.backward()
        torch.testing.assert_close(state[:, 1:], torch.zeros_like(inputs))
        expected = -inputs * torch.sigmoid(inputs - 1)
        torch.testing.assert_close(model.quadratic_coef.grad, expected, atol=0.002, rtol=0)

    def test_autocast_preserves_gaussian_mean_after_solver_decoding(self):
        """Fixed spins isolate reconstruction from the Ising matrix calculation."""
        model = GaussianBernoulliRestrictedBoltzmannMachine(
            1, 2, device="cpu",
            quadratic_coef=torch.tensor([[1 + 2**-11, -1.0]])
        )
        with torch.no_grad():
            model.mu.fill_(0.25)
        states = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
        expected = torch.tensor([[1.25 + 2**-11, 1.0, 0.0], [0.25 + 2**-11, 1.0, 1.0]])
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype), torch.autocast("cpu", dtype=dtype):
                decoded = model.sample(DummySampler())
                direct = model.infer_from_bernoulli(states, no_random=True)
                self.assertTrue(torch.is_autocast_enabled("cpu"))
                torch.testing.assert_close(decoded, expected)
                torch.testing.assert_close(direct, expected)

    def test_autocast_preserves_gaussian_noise_and_first_gibbs_update(self):
        """The same noise must be added to the FP32 mean in both sampling paths."""
        model = GaussianBernoulliRestrictedBoltzmannMachine(
            2, 1, is_visible_gaussian=False, device="cpu",
            quadratic_coef=torch.tensor([[1 + 2**-8, -1.0]])
        )
        with torch.no_grad():
            model.mu.zero_()
            model.log_var.fill_(np.log(1e-8))
        states = torch.ones(8, 2)
        with torch.random.fork_rng(devices=[]):
            rng = torch.get_rng_state()
            expected = 2**-8 + torch.randn(8, 1) * model.std.detach()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                torch.set_rng_state(rng)
                samples = model.infer_from_bernoulli(states)
                torch.set_rng_state(rng)
                chain = model.gibbs_sample(1, s_bernoulli=states)
        torch.testing.assert_close(samples[:, :1], expected)
        torch.testing.assert_close(chain[:, :1], expected)

    def test_autocast_still_accepts_mixed_bernoulli_inputs(self):
        """BF16 states and FP32 weights need the caller's autocast policy."""
        model = GaussianBernoulliRestrictedBoltzmannMachine(
            1, 1, device="cpu",
            quadratic_coef=torch.ones(1, 1)
        )
        with torch.no_grad():
            model.mu.zero_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = model.infer_from_bernoulli(torch.ones(1, 1, dtype=torch.bfloat16), True)
        torch.testing.assert_close(result, torch.ones(1, 2))

    def test_sample_uses_abstract_sampler_contract(self):
        """sample(sampler) should rebuild full states from Bernoulli samples."""
        sampler = DummySampler()
        s_all = self.bm.sample(sampler)
        expected = torch.tensor(
            [[3.0, -0.5, 1.0, 0.0], [2.0, 0.5, 1.0, 1.0]],
            dtype=torch.float64,
        )

        self.assertEqual(sampler.ising_shape, (3, 3))
        torch.testing.assert_close(s_all, expected)

    def test_gibbs_sampling_supports_random_and_data_initialization(self):
        """The single Gibbs method should support generation and CD initialization."""
        torch.manual_seed(0)
        random_sample = self.bm.gibbs_sample(
            n_step=3,
            n_burnin=2,
            n_sample=2,
        )
        data_sample = self.bm.gibbs_sample(
            n_step=3,
            n_burnin=2,
            s_gaussian=torch.zeros(2, 2, dtype=torch.float64),
        )

        self.assertEqual(random_sample.shape, (4, 4))
        self.assertEqual(data_sample.shape, (4, 4))
        self.assertFalse(hasattr(self.bm, "conditional_gibbs_sample"))
        self.assertFalse(hasattr(self.bm, "cd_gibbs_sample"))

    def test_constructor_supports_bernoulli_visible_layout(self):
        """Non-Gaussian visible mode should still build Gaussian-first internals."""
        bm = GaussianBernoulliRestrictedBoltzmannMachine(
            num_visible=3,
            num_hidden=2,
            is_visible_gaussian=False,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )

        self.assertEqual(bm.num_gaussian, 2)
        self.assertEqual(bm.num_bernoulli, 3)
        self.assertEqual(bm.num_nodes, 5)
        self.assertEqual(bm.mu.shape, (2,))
        self.assertEqual(bm.quadratic_coef.shape, (2, 3))
        self.assertEqual(bm.linear_bias.shape, (3,))


    def test_constructor_honors_dtype_for_every_parameter(self):
        """A float64 GBRBM must be usable without post-hoc .data surgery."""
        bm = GaussianBernoulliRestrictedBoltzmannMachine(
            num_visible=2,
            num_hidden=3,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        self.assertEqual(bm.quadratic_coef.dtype, torch.float64)
        self.assertEqual(bm.linear_bias.dtype, torch.float64)
        energy = bm.energy(torch.rand(5, bm.num_nodes, dtype=torch.float64))
        self.assertEqual(energy.dtype, torch.float64)

    def test_constructor_keeps_user_supplied_weights(self):
        """Explicit weights must survive initialization (RBM already behaves this way)."""
        quadratic = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        linear = torch.tensor([0.25, -0.5, 0.75])
        bm = GaussianBernoulliRestrictedBoltzmannMachine(
            num_visible=2,
            num_hidden=3,
            quadratic_coef=quadratic,
            linear_bias=linear,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(
            bm.quadratic_coef.detach(), quadratic.to(torch.float64)
        )
        torch.testing.assert_close(bm.linear_bias.detach(), linear.to(torch.float64))


if __name__ == "__main__":
    unittest.main()

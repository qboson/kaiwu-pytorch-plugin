"""Empty-batch equilibrium propagation must stay finite and skip the sampler."""

import unittest

import torch

from kaiwu.torch_plugin import EquilibriumPropagation


class _CalledSampler:  # pylint: disable=too-few-public-methods
    """Records whether the solver was asked to run."""

    def __init__(self):
        self.calls = 0

    def solve(self, ising_mat):
        """Fail the test if an empty batch reaches the sampler."""
        del ising_mat
        self.calls += 1
        raise AssertionError("an empty batch must not call the sampler")


class TestEmptyBatch(unittest.TestCase):
    """A zero-row batch is a valid no-op for both phases."""

    def setUp(self):
        self.model = EquilibriumPropagation(layer_sizes=(3, 2), dtype=torch.float64)
        self.inputs = torch.zeros((0, 3), dtype=torch.float64)
        self.free = [torch.zeros((0, 2), dtype=torch.float64)]
        self.nudged = [torch.zeros((0, 2), dtype=torch.float64)]

    def test_objective_of_an_empty_batch_is_a_finite_zero(self):
        """``mean`` of no rows is NaN; the loss must stay a differentiable zero."""
        loss = self.model.objective(self.inputs, self.free, self.nudged, beta=0.5)
        self.assertEqual(tuple(loss.shape), ())
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(
            self.model.layers[0].weight.grad,
            torch.zeros_like(self.model.layers[0].weight),
        ))

    def test_equilibrate_returns_empty_states_without_sampling(self):
        """Both phases return one empty state per layer and do not solve Ising models."""
        sampler = _CalledSampler()
        free = self.model.equilibrate(self.inputs, sampler)
        target = torch.zeros((0, 2), dtype=torch.float64)
        nudged = self.model.equilibrate(self.inputs, sampler, target, beta=0.4)
        self.assertEqual(sampler.calls, 0)
        for states in (free, nudged):
            self.assertEqual([tuple(state.shape) for state in states], [(0, 2)])
            self.assertEqual(states[0].dtype, torch.float64)

    def test_empty_nudged_phase_still_requires_a_target(self):
        """A positive beta with no target is rejected before any sampling."""
        with self.assertRaisesRegex(ValueError, "requires a target"):
            self.model.equilibrate(self.inputs, _CalledSampler(), beta=0.4)

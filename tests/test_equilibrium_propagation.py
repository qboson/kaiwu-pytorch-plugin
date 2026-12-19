"""Equilibrium propagation energy, Ising matrix, relaxation and gradient tests."""

import importlib
import itertools
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))
from kaiwu.torch_plugin import (  # pylint: disable=wrong-import-position
    EPConv2d,
    EPLinear,
    EquilibriumPropagation,
)


class EnumerateSampler:  # pylint: disable=too-few-public-methods
    """Returns every spin row so the minimum is exact.

    With ``flip_gauge`` each row is negated, so the auxiliary spin is ``-1``
    and the caller must undo the gauge before reading the spins.
    """

    def __init__(self, flip_gauge=False):
        self.flip_gauge = flip_gauge

    def solve(self, ising_mat):
        """Returns all ``2^n`` assignments with the auxiliary spin last."""
        n_spins = ising_mat.shape[0] - 1
        rows = np.array(
            [list(row) + [1.0] for row in itertools.product([-1.0, 1.0], repeat=n_spins)]
        )
        return -rows if self.flip_gauge else rows


def randomize(model, seed=0):
    """Give every parameter a non-zero float64 value."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=torch.float64))
    return model


def linear_model():
    """A 3-3-2 float64 network of linear layers."""
    return randomize(EquilibriumPropagation(layer_sizes=(3, 3, 2), dtype=torch.float64))


def conv_model():
    """Input to two linear spins, a conv over them, then a linear output."""
    layers = [
        EPLinear(2, 4, dtype=torch.float64),
        EPConv2d((1, 2, 2), out_channels=2, kernel_size=2, dtype=torch.float64),
        EPLinear(2, 2, dtype=torch.float64),
    ]
    return randomize(EquilibriumPropagation(layers), seed=3)


def nudged_energy(model, inputs, states, target, beta):
    """Returns ``E + beta * 1/2 ||s^L - y||^2`` per row."""
    cost = 0.5 * ((states[-1] - target) ** 2).sum(-1)
    return model.energy(inputs, states) + beta * cost


def all_states(model):
    """Yields every ``+-1`` assignment of the non-input layers, batch size 1."""
    widths = list(model.layer_sizes[1:])
    for spins in itertools.product([-1.0, 1.0], repeat=sum(widths)):
        flat = torch.tensor([spins], dtype=torch.float64)
        yield list(torch.split(flat, widths, dim=1))


def brute_force_minimum(model, inputs, target, beta):
    """Returns the exact minimiser of the nudged energy for one row."""
    return min(
        all_states(model),
        key=lambda states: float(nudged_energy(model, inputs, states, target, beta)),
    )


def predictions(model, sampler, inputs):
    """Read classes from free-phase output fields, as in the MNIST example."""
    with torch.no_grad():
        states = model.equilibrate(inputs, sampler)
        output = model.layers[-1]
        return (output.drive(states[-2]) + output.bias_vector()).argmax(dim=1), states


@pytest.mark.parametrize(
    "dtype,weight,bias,beta,output_dtype",
    [
        (torch.float16, 20000.0, 20000.0, 60000.0, torch.float32),
        (torch.bfloat16, 20000.0, 20000.0, 60000.0, torch.float32),
        (torch.float16, 2.0, 0.5, 4.0, torch.float32),
        (torch.float32, 2.0, 0.5, 4.0, torch.float32),
        (torch.float64, 1.0 + 2.0 ** -30, 0.5, 4.0, torch.float64),
    ],
)
def test_objective_promotes_low_precision_energy_difference(
    dtype, weight, bias, beta, output_dtype
):
    """Finite phase energies should yield a finite, differentiable objective."""
    model = EquilibriumPropagation(layer_sizes=(1, 1), dtype=dtype)
    with torch.no_grad():
        model.layers[0].weight.fill_(weight)
        model.layers[0].bias.fill_(bias)
    inputs = torch.ones((1, 1), dtype=dtype, requires_grad=True)
    target = -torch.ones_like(inputs)
    sampler = EnumerateSampler()
    free = model.equilibrate(inputs, sampler)
    nudged = model.equilibrate(inputs, sampler, target, beta)
    torch.testing.assert_close(free[0], torch.ones_like(free[0]))
    torch.testing.assert_close(nudged[0], -torch.ones_like(nudged[0]))
    assert torch.isfinite(model.energy(inputs, free)).all()
    assert torch.isfinite(model.energy(inputs, nudged)).all()

    loss = model.objective(inputs, free, nudged, beta)
    represented_weight = model.layers[0].weight.item()
    represented_bias = model.layers[0].bias.item()
    expected = torch.tensor(2 * (represented_weight + represented_bias) / beta,
                            dtype=output_dtype)
    assert loss.dtype == output_dtype
    torch.testing.assert_close(loss, expected)
    loss.backward()
    expected_parameter_grad = torch.tensor([[2 / beta]], dtype=dtype)
    torch.testing.assert_close(model.layers[0].weight.grad, expected_parameter_grad)
    torch.testing.assert_close(model.layers[0].bias.grad, expected_parameter_grad[0])
    gradient_tolerance = {torch.float16: 0.003, torch.bfloat16: 0.02,
                          torch.float32: 1e-6, torch.float64: 1e-12}[dtype]
    torch.testing.assert_close(
        inputs.grad, torch.tensor([[2 * represented_weight / beta]], dtype=dtype),
        rtol=gradient_tolerance, atol=0,
    )


@pytest.mark.parametrize("free_dtype,nudged_dtype,third_weight", [
    (torch.float16, torch.float64, 15 / 16384),
    (torch.float64, torch.float16, 17 / 16384),
])
def test_objective_retains_double_precision_in_either_phase(free_dtype, nudged_dtype, third_weight):
    """Only the FP64 phase carries the small difference from -4096."""
    model = EquilibriumPropagation(layer_sizes=(1, 4), dtype=torch.float16)
    weights = [4094.0, 2 - 1 / 1024, third_weight, 1 / 16384]
    with torch.no_grad():
        model.layers[0].weight.copy_(torch.tensor([weights], dtype=torch.float16))
    inputs = torch.ones((1, 1), dtype=torch.float16)
    free = [torch.ones((1, 4), dtype=free_dtype)]
    nudged = [torch.tensor([[1.0, 1.0, 1.0, -1.0]], dtype=nudged_dtype)]

    # Flipping just the last spin changes energy by twice its weight.
    loss = model.objective(inputs, free, nudged, beta=2.0)
    assert loss.dtype == torch.float64
    assert loss.item() == 1 / 16384


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_objective_preserves_small_spin_contribution_between_exact_phases(dtype):
    """Both phase energies are exact, but their difference needs one more bit."""
    step = torch.finfo(dtype).eps
    model = EquilibriumPropagation(layer_sizes=(1, 3), dtype=dtype)
    layer = model.layers[0]
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, step / 2, step / 2]], dtype=dtype))
    inputs = torch.ones((1, 1), dtype=dtype)
    target = torch.tensor([[-1.0, -1.0, 1.0]], dtype=dtype)
    sampler = EnumerateSampler()
    free = model.equilibrate(inputs, sampler)
    nudged = model.equilibrate(inputs, sampler, target, beta=2.0)

    assert model.energy(inputs, free).item() == -(1 + step)
    assert model.energy(inputs, nudged).item() == 1.0
    loss = model.objective(inputs, free, nudged, beta=2.0)
    assert loss.item() == 1 + step / 2
    loss.backward()
    # Only the first two spins flip, so only their weights receive a gradient.
    torch.testing.assert_close(layer.weight.grad, torch.tensor([[1.0, 1.0, 0.0]], dtype=dtype))


def test_objective_keeps_batch_mean_finite_when_one_phase_difference_overflows_fp16():
    """A single overflowing difference must not prevent a whole batch update."""
    model = EquilibriumPropagation(layer_sizes=(784, 10), dtype=torch.float16)
    layer = model.layers[0]
    with torch.no_grad():
        layer.weight.fill_(8.0)
    inputs = torch.zeros((2, 784), dtype=torch.float16)
    inputs[0, :512] = 1
    inputs[1, :256] = 1
    target = -torch.ones((2, 10), dtype=torch.float16)
    target[:, 0] = 1
    beta = 8192.0
    sampler = EnumerateSampler()
    free = model.equilibrate(inputs, sampler)
    nudged = model.equilibrate(inputs, sampler, target, beta)

    # All ten spins start positive. Nine flip in the nudged phase.
    assert model.energy(inputs, free).tolist() == [-40960.0, -20480.0]
    assert model.energy(inputs, nudged).tolist() == [32768.0, 16384.0]
    loss = model.objective(inputs, free, nudged, beta)
    assert loss.item() == (9.0 + 4.5) / 2
    loss.backward()
    expected_bias_grad = torch.full_like(layer.bias, 2 / beta)
    expected_bias_grad[0] = 0
    torch.testing.assert_close(layer.bias.grad, expected_bias_grad, rtol=0, atol=0)
    expected_weight_grad = inputs.mean(dim=0)[:, None] * expected_bias_grad
    torch.testing.assert_close(layer.weight.grad, expected_weight_grad, rtol=0, atol=0)


class TestEquilibriumPropagation(unittest.TestCase):
    """Energy, Ising mapping and the EP objective."""

    def test_sdk_hamiltonian_matches_energy_for_both_gauges(self):
        """The actual SDK ranks all states like EP, in either reference gauge."""
        try:
            from kaiwu.common import hamiltonian
        except ImportError as error:
            self.skipTest(f"SDK Hamiltonian unavailable: {error}")
        for factory, width in ((linear_model, 3), (conv_model, 2)):
            model = factory()
            inputs = torch.linspace(-0.7, 0.9, width, dtype=torch.float64)[None]
            target = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
            for beta in (0.0, 1.7):
                with self.subTest(model=factory.__name__, beta=beta):
                    matrix = model.ising_matrix(inputs[0], target[0], beta)
                    np.testing.assert_array_equal(matrix, matrix.T)
                    states = list(all_states(model))
                    spins = np.array([
                        torch.cat(state, dim=1)[0].tolist() + [1.0] for state in states
                    ])
                    expected = np.array([
                        float(nudged_energy(model, inputs, state, target, beta).detach())
                        for state in states
                    ])
                    actual = hamiltonian(matrix, np.concatenate((spins, -spins)))
                    np.testing.assert_allclose(
                        actual - actual[0], np.tile(expected - expected[0], 2),
                        rtol=0, atol=1e-10,
                    )

    def test_zero_beta_ignores_labels(self):
        """A target at beta zero changes neither the Ising matrix nor its solution."""
        model = linear_model()
        inputs = torch.tensor([[0.3, -0.7, 0.5]], dtype=torch.float64)
        target = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
        np.testing.assert_array_equal(
            model.ising_matrix(inputs[0]), model.ising_matrix(inputs[0], target[0], beta=0.0)
        )
        left = model.equilibrate(inputs, EnumerateSampler())
        right = model.equilibrate(inputs, EnumerateSampler(), target, beta=0.0)
        for free, zero_beta in zip(left, right):
            torch.testing.assert_close(free, zero_beta, rtol=0, atol=0)

    def test_state_dict_round_trip(self):
        """Restore linear and convolutional predictions from a disk checkpoint."""
        for factory, width in ((linear_model, 3), (conv_model, 2)):
            with self.subTest(model=factory.__name__), tempfile.TemporaryDirectory() as folder:
                model = factory()
                path = Path(folder) / "checkpoint.pt"
                torch.save(model.state_dict(), path)
                restored = factory()
                randomize(restored, seed=17)
                restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
                inputs = torch.linspace(-0.7, 0.9, 2 * width, dtype=torch.float64).reshape(2, width)
                labels, states = predictions(model, EnumerateSampler(), inputs)
                loaded_labels, loaded_states = predictions(restored, EnumerateSampler(), inputs)
                torch.testing.assert_close(labels, loaded_labels, rtol=0, atol=0)
                torch.testing.assert_close(
                    model.energy(inputs, states), restored.energy(inputs, loaded_states),
                    rtol=0, atol=0,
                )

    def assert_ising_matches_energy(self, model, inputs, target, beta):
        """``-z^T J z`` equals the nudged energy up to one constant."""
        ising = model.ising_matrix(inputs[0], target[0], beta)
        np.testing.assert_allclose(ising, ising.T)
        gaps = []
        for states in all_states(model):
            spins = torch.cat(states, dim=1).reshape(-1).numpy()
            full = np.append(spins, 1.0)
            hamiltonian = -full @ ising @ full
            energy = float(nudged_energy(model, inputs, states, target, beta))
            gaps.append(energy - hamiltonian)
        np.testing.assert_allclose(gaps, gaps[0], atol=1e-9)

    def test_ising_matrix_matches_energy(self):
        """The free and nudged Ising objectives match ``E + beta * C``."""
        model = linear_model()
        inputs = torch.tensor([[0.3, -0.7, 0.5]], dtype=torch.float64)
        target = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
        for beta in (0.0, 0.7):
            self.assert_ising_matches_energy(model, inputs, target, beta)

    def test_output_penalty_ising_matrix_matches_energy(self):
        """The one-hot output penalty matches ``E + beta * C`` across all spin states."""
        model = randomize(
            EquilibriumPropagation(layer_sizes=(3, 3, 2), output_penalty=1.5, dtype=torch.float64)
        )
        inputs = torch.tensor([[0.3, -0.7, 0.5]], dtype=torch.float64)
        target = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
        for beta in (0.0, 1.2):
            self.assert_ising_matches_energy(model, inputs, target, beta)

    def test_conv_ising_matrix_matches_energy(self):
        """A convolution between two spin layers maps to the same identity."""
        model = conv_model()
        inputs = torch.tensor([[0.4, -0.2]], dtype=torch.float64)
        target = torch.tensor([[-1.0, 1.0]], dtype=torch.float64)
        self.assert_ising_matches_energy(model, inputs, target, 1.3)

    def test_conv_coupling_matches_drive(self):
        """The dense coupling reproduces ``F.conv2d`` with stride and padding."""
        layer = randomize(
            EPConv2d((2, 4, 4), out_channels=3, kernel_size=3, stride=2, padding=1,
                     dtype=torch.float64)
        )
        spins = torch.sign(torch.randn(5, layer.in_features, dtype=torch.float64))
        torch.testing.assert_close(spins @ layer.coupling(), layer.drive(spins))
        self.assertEqual(layer.out_shape, (3, 2, 2))
        self.assertEqual(tuple(layer.bias_vector().shape), (layer.out_features,))

    def test_equilibrate_returns_exact_minimiser(self):
        """With every row available the chosen spins minimise each phase."""
        model = conv_model()
        inputs = torch.tensor([[0.4, -0.2], [-0.9, 0.6]], dtype=torch.float64)
        target = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64)
        for beta in (0.0, 1.5):
            states = model.equilibrate(inputs, EnumerateSampler(), target, beta)
            self.assertEqual([state.shape[1] for state in states], [4, 2, 2])
            for row in range(inputs.shape[0]):
                best = brute_force_minimum(model, inputs[row : row + 1], target[row], beta)
                for state, expected in zip(states, best):
                    torch.testing.assert_close(state[row : row + 1], expected)

    def test_equilibrate_undoes_the_auxiliary_gauge(self):
        """Rows whose auxiliary spin is ``-1`` decode to the same spins."""
        model = linear_model()
        inputs = torch.tensor([[0.3, -0.7, 0.5]], dtype=torch.float64)
        plain = model.equilibrate(inputs, EnumerateSampler())
        flipped = model.equilibrate(inputs, EnumerateSampler(flip_gauge=True))
        for left, right in zip(plain, flipped):
            torch.testing.assert_close(left, right)

    def test_objective_gradient_is_correlation_difference(self):
        """``dL/dW^l = -(s_n^{l-1} s_n^l - s_f^{l-1} s_f^l) / beta``."""
        model = linear_model()
        beta = 0.5
        inputs = torch.tensor([[0.3, -0.7, 0.5]], dtype=torch.float64)
        free = [torch.tensor([[1.0, -1.0, 1.0]]), torch.tensor([[-1.0, 1.0]])]
        nudged = [torch.tensor([[1.0, 1.0, -1.0]]), torch.tensor([[1.0, -1.0]])]
        free = [state.double() for state in free]
        nudged = [state.double() for state in nudged]
        model.objective(inputs, free, nudged, beta).backward()
        previous_free, previous_nudged = inputs[0], inputs[0]
        for layer, free_state, nudged_state in zip(model.layers, free, nudged):
            expected = -(
                torch.outer(previous_nudged, nudged_state[0])
                - torch.outer(previous_free, free_state[0])
            ) / beta
            torch.testing.assert_close(layer.weight.grad, expected)
            torch.testing.assert_close(
                layer.bias.grad, -(nudged_state[0] - free_state[0]) / beta
            )
            previous_free, previous_nudged = free_state[0], nudged_state[0]

    def test_training_step_updates_parameters(self):
        """One SGD step on the EP objective changes the parameters."""
        model = linear_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        inputs = torch.tensor([[0.3, -0.7, 0.5], [0.9, 0.1, -0.4]], dtype=torch.float64)
        target = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64)
        loader = DataLoader(TensorDataset(inputs, target), batch_size=2)
        inputs, target = next(iter(loader))
        before = [parameter.detach().clone() for parameter in model.parameters()]
        free = model.equilibrate(inputs, EnumerateSampler())
        nudged = model.equilibrate(inputs, EnumerateSampler(), target, beta=4.0)
        optimizer.zero_grad()
        loss = model.objective(inputs, free, nudged, beta=4.0)
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(
            any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))
        )

    def test_invalid_arguments_raise(self):
        """Bad configurations, missing targets and bad sampler output fail early."""
        with self.assertRaises(ValueError):
            EquilibriumPropagation(layer_sizes=(3,))
        with self.assertRaises(ValueError):
            EquilibriumPropagation()
        with self.assertRaises(ValueError):
            EquilibriumPropagation([EPLinear(3, 4), EPLinear(5, 2)])
        with self.assertRaises(ValueError):
            EPConv2d((1, 2, 2), out_channels=1, kernel_size=3)
        model = linear_model()
        inputs = torch.zeros((1, 3), dtype=torch.float64)
        with self.assertRaises(ValueError):
            model.ising_matrix(inputs[0], beta=1.0)
        with self.assertRaises(ValueError):
            model.objective(inputs, [], [], beta=0.0)

        class ShortSampler:  # pylint: disable=too-few-public-methods
            """Returns rows one spin too short."""

            def solve(self, ising_mat):
                """Drops the auxiliary spin."""
                return np.ones((1, ising_mat.shape[0] - 1))

        with self.assertRaises(RuntimeError):
            model.equilibrate(inputs, ShortSampler())

    def test_equilibrate_rejects_a_three_dimensional_candidate_pool(self):
        """A sampler must return rows, not an extra batch dimension."""
        class BatchedSampler:  # pylint: disable=too-few-public-methods
            """Returns a spin pool with an extra leading axis."""

            def solve(self, ising_mat):
                """Return a (1, n, n) array whose second axis looks like the row width."""
                width = ising_mat.shape[0]
                return np.ones((1, width, width))

        model = linear_model()
        inputs = torch.zeros((1, 3), dtype=torch.float64)
        with self.assertRaisesRegex(RuntimeError, "sampler must return spin rows"):
            model.equilibrate(inputs, BatchedSampler())

    def test_public_exports(self):
        """The top level and the module aliases expose the same classes."""
        plugin = importlib.import_module("kaiwu.torch_plugin")
        legacy_name = "kaiwu.torch_plugin.equilibrium_propagation"
        legacy = importlib.import_module(legacy_name)
        grouped = importlib.import_module("kaiwu.torch_plugin.bm.equilibrium_propagation")
        intermediate = importlib.import_module(
            "kaiwu.torch_plugin.quantum_ai.equilibrium_propagation"
        )
        self.assertIs(legacy, grouped)
        self.assertIs(intermediate, grouped)
        for name in ("EquilibriumPropagation", "EPLinear", "EPConv2d"):
            self.assertIn(name, plugin.__all__)
            exported = getattr(grouped, name)
            self.assertIs(getattr(plugin, name), exported)
            self.assertEqual(exported.__module__, legacy_name)


def annealing_traces():
    """Record seeded SDK trajectories, with explicit starts where supported."""
    import inspect  # pylint: disable=import-outside-toplevel
    from kaiwu.classical import SimulatedAnnealingOptimizer  # pylint: disable=import-outside-toplevel

    model = linear_model()
    inputs = torch.tensor([[0.3, -0.7, 0.5]], dtype=torch.float64)
    target = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    records = []
    for beta, label in ((0.0, None), (0.0, target[0]), (1.0, target[0])):
        matrix = model.ising_matrix(inputs[0], label, beta)
        grid = EnumerateSampler().solve(matrix)
        energies = -np.einsum("bi,ij,bj->b", grid, matrix, grid)
        start = grid[int(np.argmax(energies))]
        sampler = SimulatedAnnealingOptimizer(
            initial_temperature=5.0, alpha=0.9, cutoff_temperature=0.01,
            iterations_per_t=20, size_limit=8, flag_evolution_history=True,
            rand_seed=7, process_num=1,
        )
        # SDK 1.4 uses IsingSolver.solve(), which no longer accepts init_solution.
        explicit_start = "init_solution" in inspect.signature(sampler.solve).parameters
        options = {"init_solution": start.copy()} if explicit_start else {}
        candidates = np.atleast_2d(sampler.solve(matrix, **options))
        candidates = candidates * candidates[:, -1:]
        candidate_energy = -np.einsum("bi,ij,bj->b", candidates, matrix, candidates)
        sample = int(np.argmin(candidate_energy))
        times, raw = zip(*sorted(sampler.get_ha_history().items()))
        best = np.minimum.accumulate(raw)
        records.append({
            "beta": beta, "has_target": label is not None,
            "initial_spins": start.tolist() if explicit_start else None,
            "solution": candidates[sample].tolist(),
            "time_seconds": list(times), "energy": list(raw), "best_energy": best.tolist(),
            "exact_energy": float(energies.min()),
            "solution_energy": float(candidate_energy[sample]),
        })
    return records


@pytest.mark.kaiwu_license
class TestKaiwuAnnealer(unittest.TestCase):
    """The real SDK annealer on a problem small enough to check exactly."""

    def test_two_phase_energy_history(self):
        """Both phases reach the exact energy and maintain a stable best value."""
        records = annealing_traces()
        free, zero_beta, nudged = records[0], records[1], records[2]
        self.assertEqual(free["initial_spins"], zero_beta["initial_spins"])
        self.assertEqual(free["solution"], zero_beta["solution"])
        for record in (free, nudged):
            with self.subTest(beta=record["beta"]):
                best = record["best_energy"]
                self.assertGreaterEqual(len(best), 10)
                if record["initial_spins"] is not None:
                    self.assertGreater(best[0], best[-1])
                else:
                    self.assertGreaterEqual(best[0], best[-1])
                self.assertAlmostEqual(record["solution_energy"], record["exact_energy"], places=8)
                np.testing.assert_allclose(best[-10:], record["exact_energy"], rtol=0, atol=1e-8)

    def test_annealer_finds_the_minimum(self):
        """Kaiwu SA reaches the brute-force minimiser of both phases."""
        from kaiwu.classical import (  # pylint: disable=import-outside-toplevel
            SimulatedAnnealingOptimizer,
        )

        model = linear_model()
        sampler = SimulatedAnnealingOptimizer(
            initial_temperature=5.0,
            alpha=0.95,
            cutoff_temperature=0.001,
            iterations_per_t=20,
            size_limit=8,
            rand_seed=7,
            process_num=1,
        )
        inputs = torch.tensor([[0.3, -0.7, 0.5]], dtype=torch.float64)
        target = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
        for beta in (0.0, 1.0):
            states = model.equilibrate(inputs, sampler, target, beta)
            best = brute_force_minimum(model, inputs, target[0], beta)
            energy = float(nudged_energy(model, inputs, states, target, beta))
            expected = float(nudged_energy(model, inputs, best, target, beta))
            self.assertAlmostEqual(energy, expected, places=9)


if __name__ == "__main__":
    unittest.main()

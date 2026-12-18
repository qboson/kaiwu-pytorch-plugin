"""Regression tests for batched EP Ising matrix isolation, hooks, and penalty validation."""

import itertools
import math
import unittest

import numpy as np
import torch

from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation


def _randomize(model, seed=0):
    """Populate all parameters with deterministic float64 values."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=torch.float64)
            )
    return model


def _linear_model(output_penalty=0.0):
    """Create a small float64 fully connected EP network."""
    return _randomize(
        EquilibriumPropagation(
            layer_sizes=(3, 3, 2),
            output_penalty=output_penalty,
            dtype=torch.float64,
        ),
        seed=5,
    )


def _conv_model(output_penalty=0.0):
    """Create a small float64 convolutional EP network."""
    layers = [
        EPLinear(2, 4, dtype=torch.float64),
        EPConv2d((1, 2, 2), out_channels=2, kernel_size=2, dtype=torch.float64),
        EPLinear(2, 2, dtype=torch.float64),
    ]
    return _randomize(
        EquilibriumPropagation(layers, output_penalty=output_penalty),
        seed=11,
    )


def _all_spin_assignments(num_spins):
    """Return all 2^n spin rows with auxiliary spin +1 appended."""
    return np.array(
        [list(row) + [1.0] for row in itertools.product([-1.0, 1.0], repeat=num_spins)],
        dtype=np.float64,
    )


class MutatingExactSampler:
    """Solves each submitted Ising matrix exactly, then mutates it in place.

    Mimics optimizers or preprocessors that normalize, quantize, zero, or
    rescale their input matrix buffer in place during ``solve``.
    """

    def __init__(self, mode="zero", ragged=False, flip_gauge=False):
        self.mode = mode
        self.ragged = ragged
        self.flip_gauge = flip_gauge
        self.received_matrices = []

    def solve(self, ising_mat):
        """Record the received matrix, solve it exactly, and mutate it in place."""
        snapshot = np.array(ising_mat, copy=True)
        self.received_matrices.append(snapshot)

        n_spins = snapshot.shape[0] - 1
        candidates = _all_spin_assignments(n_spins)
        energies = -np.einsum("bi,ij,bj->b", candidates, snapshot, candidates)
        best = candidates[int(np.argmin(energies))]

        # Mutate the caller's matrix in place after solving.
        if self.mode == "zero":
            ising_mat[:] = 0.0
        elif self.mode == "negate_couplings":
            ising_mat[:-1, :-1] *= -3.0
        elif self.mode == "scale_in_place":
            ising_mat *= 0.125

        # Return either a single-row exact optimum or a ragged pool containing it.
        if self.ragged and len(self.received_matrices) % 2 == 0:
            rows = np.vstack([best, -best, candidates[0]])
        else:
            rows = best[None, :]
        return -rows if self.flip_gauge else rows


class TestEPBatchedIsolation(unittest.TestCase):
    """Batched equilibration must isolate row matrices and respect custom hooks."""

    def test_in_place_mutating_sampler_cannot_corrupt_subsequent_batch_rows(self):
        """Mutating the passed matrix on row 0 must not alter couplings for later rows."""
        configs = [
            (_linear_model(output_penalty=0.0), 3, 0.0, "zero", False),
            (_linear_model(output_penalty=1.25), 3, 1.4, "negate_couplings", True),
            (_conv_model(output_penalty=0.0), 2, 0.0, "scale_in_place", False),
            (_conv_model(output_penalty=0.75), 2, 0.9, "zero", True),
        ]
        for model, width, beta, mode, ragged in configs:
            with self.subTest(
                layers=len(model.layers),
                output_penalty=model.output_penalty,
                beta=beta,
                mode=mode,
                ragged=ragged,
            ):
                inputs = torch.linspace(
                    -0.8, 0.9, 3 * width, dtype=torch.float64
                ).reshape(3, width)
                targets = torch.tensor(
                    [[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0]], dtype=torch.float64
                )
                expected_matrices = [
                    model.ising_matrix(inputs[i], targets[i], beta)
                    for i in range(inputs.shape[0])
                ]

                mutating = MutatingExactSampler(
                    mode=mode, ragged=ragged, flip_gauge=(beta > 0.0)
                )
                clean = MutatingExactSampler(
                    mode="none", ragged=ragged, flip_gauge=(beta > 0.0)
                )

                got_states = model.equilibrate(inputs, mutating, targets, beta)
                ref_states = model.equilibrate(inputs, clean, targets, beta)

                self.assertEqual(len(mutating.received_matrices), inputs.shape[0])
                for row_idx, (seen, expected) in enumerate(
                    zip(mutating.received_matrices, expected_matrices)
                ):
                    np.testing.assert_allclose(
                        seen,
                        expected,
                        rtol=0.0,
                        atol=1e-12,
                        err_msg=f"row {row_idx} received corrupted Ising matrix",
                    )

                for got, ref in zip(got_states, ref_states):
                    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)

    def test_instance_ising_matrix_override_is_honored_by_equilibrate(self):
        """An instance-level ising_matrix override must not be bypassed."""
        model = _linear_model()
        inputs = torch.tensor(
            [[0.3, -0.5, 0.2], [-0.4, 0.7, -0.1]], dtype=torch.float64
        )
        calls = []
        original_ising = model.ising_matrix

        def custom_ising(row_input, target=None, beta=0.0):
            calls.append((row_input.detach().clone(), beta))
            mat = original_ising(row_input, target, beta)
            # Flip the field sign to prove equilibrate uses this custom matrix.
            mat[:-1, -1] *= -1.0
            mat[-1, :-1] *= -1.0
            return mat

        model.ising_matrix = custom_ising

        sampler = MutatingExactSampler(mode="none")
        states = model.equilibrate(inputs, sampler)
        self.assertEqual(len(calls), inputs.shape[0])
        for row_idx in range(inputs.shape[0]):
            expected_mat = custom_ising(inputs[row_idx])
            np.testing.assert_allclose(
                sampler.received_matrices[row_idx],
                expected_mat,
                rtol=0.0,
                atol=1e-12,
            )
            full_state = torch.cat([s[row_idx] for s in states]).numpy()
            candidates = _all_spin_assignments(expected_mat.shape[0] - 1)
            energies = -np.einsum("bi,ij,bj->b", candidates, expected_mat, candidates)
            expected_spins = candidates[int(np.argmin(energies)), :-1]
            np.testing.assert_allclose(full_state, expected_spins, rtol=0.0, atol=0.0)

    def test_subclass_output_penalty_override_is_honored_by_equilibrate(self):
        """A subclass customizing _apply_output_penalty must not be bypassed."""
        applied_calls = []

        class CustomPenaltyEP(EquilibriumPropagation):
            """Adds an extra diagonal-free shift to output fields."""

            def _apply_output_penalty(self, matrix: torch.Tensor) -> None:
                applied_calls.append(matrix.shape)
                super()._apply_output_penalty(matrix)
                size = matrix.shape[0] - 1
                classes = self.layer_sizes[-1]
                out = slice(size - classes, size)
                matrix[out, size] += 0.5
                matrix[size, out] += 0.5

        model = _randomize(
            CustomPenaltyEP(
                layer_sizes=(3, 3, 2), output_penalty=1.0, dtype=torch.float64
            ),
            seed=7,
        )
        inputs = torch.tensor(
            [[0.2, 0.4, -0.6], [-0.3, 0.1, 0.8]], dtype=torch.float64
        )
        sampler = MutatingExactSampler(mode="none")
        model.equilibrate(inputs, sampler)

        self.assertEqual(len(applied_calls), inputs.shape[0])
        for row_idx in range(inputs.shape[0]):
            expected_mat = model.ising_matrix(inputs[row_idx])
            np.testing.assert_allclose(
                sampler.received_matrices[row_idx],
                expected_mat,
                rtol=0.0,
                atol=1e-12,
            )

    def test_negative_or_nonfinite_output_penalty_raises_value_error(self):
        """output_penalty must reject negative, NaN, and infinite values."""
        for bad_penalty in (-0.1, -1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(output_penalty=bad_penalty):
                with self.assertRaises(ValueError):
                    EquilibriumPropagation(
                        layer_sizes=(3, 2), output_penalty=bad_penalty
                    )

        # Boundary value 0.0 remains valid and disables the penalty.
        zero_model = EquilibriumPropagation(layer_sizes=(3, 2), output_penalty=0.0)
        self.assertTrue(math.isclose(zero_model.output_penalty, 0.0))


if __name__ == "__main__":
    unittest.main()

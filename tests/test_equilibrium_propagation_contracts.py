"""Mathematical and boundary contract tests for ``EquilibriumPropagation``.

Every test runs purely on CPU with explicit ``torch.device("cpu")`` tensors,
deterministic parameter initialization, and isolated RNG via
``torch.random.fork_rng``. The suite verifies ``EPLinear`` and ``EPConv2d``
initialization bounds, linearity, dense coupling equivalence, and bias tiling,
as well as ``EquilibriumPropagation`` construction validation, batch-invariant
energy algebra, block-tridiagonal Ising matrix structure, sampler gauge
normalization, and detached correlation-difference objective gradients.
"""

from typing import List, Sequence, Tuple

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.bm.equilibrium_propagation import (
    EPConv2d,
    EPLinear,
    EquilibriumPropagation,
)

CPU_DEVICE = torch.device("cpu")


class _FixedPoolSampler:
    """Deterministic mock sampler returning preconfigured candidate spin pools."""

    def __init__(self, pools: Sequence[np.ndarray]) -> None:
        self._pools = [np.array(pool, copy=True) for pool in pools]
        self.received_matrices: List[np.ndarray] = []

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Record the Ising matrix and return the next configured candidate pool."""
        call_index = len(self.received_matrices)
        self.received_matrices.append(np.array(ising_mat, copy=True))
        return np.array(self._pools[call_index], copy=True)

    def call_count(self) -> int:
        """Return the number of solver invocations recorded so far."""
        return len(self.received_matrices)


def _set_deterministic_params(model: torch.nn.Module, seed: int) -> None:
    """Populate all parameters of ``model`` with deterministic float64 values."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        with torch.no_grad():
            for param in model.parameters():
                values = torch.randn(
                    param.shape,
                    dtype=param.dtype,
                    device=CPU_DEVICE,
                )
                param.copy_(values)


def _make_mixed_model(seed: int = 11) -> EquilibriumPropagation:
    """Build a deterministic 3-layer mixed conv/linear float64 EP network."""
    layers = [
        EPConv2d(
            in_shape=(2, 3, 3),
            out_channels=2,
            kernel_size=2,
            stride=1,
            padding=0,
            device=CPU_DEVICE,
            dtype=torch.float64,
        ),
        EPLinear(8, 3, device=CPU_DEVICE, dtype=torch.float64),
        EPLinear(3, 2, device=CPU_DEVICE, dtype=torch.float64),
    ]
    model = EquilibriumPropagation(layers=layers)
    _set_deterministic_params(model, seed=seed)
    return model


def _make_linear_model(
    sizes: Tuple[int, ...] = (4, 3, 2),
    seed: int = 7,
    dtype: torch.dtype = torch.float64,
) -> EquilibriumPropagation:
    """Build a deterministic linear EP network with given layer widths."""
    model = EquilibriumPropagation(
        layer_sizes=sizes,
        device=CPU_DEVICE,
        dtype=dtype,
    )
    _set_deterministic_params(model, seed=seed)
    return model


def _manual_energy(
    model: EquilibriumPropagation,
    inputs: torch.Tensor,
    states: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Compute ``-sum_l (s^l)^T (D_l(s^{l-1}) + b^l)`` directly from layer APIs."""
    total = torch.zeros(inputs.shape[0], dtype=inputs.dtype, device=CPU_DEVICE)
    previous = inputs
    for layer, state in zip(model.layers, states):
        drive = layer.drive(previous)
        bias = layer.bias_vector()
        total = total - (state * (drive + bias)).sum(dim=-1)
        previous = state
    return total


def test_ep_linear_init_bounds_and_linearity() -> None:
    """EPLinear respects uniform init bounds, zero bias, and exact linearity."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        layer = EPLinear(9, 5, device=CPU_DEVICE, dtype=torch.float64)

    expected_limit = 1.0 / 3.0
    assert layer.in_features == 9
    assert layer.out_features == 5
    assert layer.weight.shape == (9, 5)
    assert layer.weight.dtype == torch.float64
    assert float(layer.weight.detach().abs().max().item()) <= expected_limit + 1e-12
    assert torch.equal(
        layer.bias_vector(),
        torch.zeros(5, dtype=torch.float64, device=CPU_DEVICE),
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(102)
        vec_a = torch.randn(4, 9, dtype=torch.float64, device=CPU_DEVICE)
        vec_b = torch.randn(4, 9, dtype=torch.float64, device=CPU_DEVICE)

    assert torch.equal(layer.forward(vec_a), layer.drive(vec_a))
    combined = layer.drive(2.5 * vec_a - 1.25 * vec_b)
    expected = 2.5 * layer.drive(vec_a) - 1.25 * layer.drive(vec_b)
    assert torch.allclose(combined, expected, atol=1e-12, rtol=1e-12)

    basis = torch.eye(9, dtype=torch.float64, device=CPU_DEVICE)
    assert torch.allclose(layer.coupling(), layer.drive(basis), atol=1e-12, rtol=1e-12)


def test_ep_conv2d_strided_padded_coupling_and_bias_tiling() -> None:
    """EPConv2d coupling matrix and bias_vector match strided padded conv2d."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(201)
        layer = EPConv2d(
            in_shape=(2, 4, 5),
            out_channels=3,
            kernel_size=3,
            stride=2,
            padding=1,
            device=CPU_DEVICE,
            dtype=torch.float64,
        )

    assert layer.out_shape == (3, 2, 3)
    assert layer.in_features == 40
    assert layer.out_features == 18
    expected_limit = 1.0 / (2 * 9) ** 0.5
    assert float(layer.weight.detach().abs().max().item()) <= expected_limit + 1e-12

    with torch.no_grad():
        layer.bias.copy_(torch.tensor([0.25, -0.5, 1.75], dtype=torch.float64, device=CPU_DEVICE))

    expected_bias = torch.tensor(
        [0.25] * 6 + [-0.5] * 6 + [1.75] * 6,
        dtype=torch.float64,
        device=CPU_DEVICE,
    )
    assert torch.equal(layer.bias_vector(), expected_bias)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202)
        batch_inputs = torch.randn(3, 40, dtype=torch.float64, device=CPU_DEVICE)

    direct_drive = layer.drive(batch_inputs)
    assert torch.equal(layer.forward(batch_inputs), direct_drive)
    dense_drive = batch_inputs @ layer.coupling()
    assert torch.allclose(direct_drive, dense_drive, atol=1e-12, rtol=1e-12)


def test_ep_conv2d_rejects_oversized_kernel() -> None:
    """EPConv2d raises ValueError when kernel exceeds padded spatial size."""
    with pytest.raises(ValueError, match="does not fit"):
        EPConv2d(
            in_shape=(1, 2, 3),
            out_channels=2,
            kernel_size=3,
            stride=1,
            padding=0,
            device=CPU_DEVICE,
        )
    with pytest.raises(ValueError, match="does not fit"):
        EPConv2d(
            in_shape=(1, 3, 2),
            out_channels=2,
            kernel_size=5,
            stride=1,
            padding=1,
            device=CPU_DEVICE,
        )


def test_equilibrium_propagation_constructor_validation() -> None:
    """Constructor validates exclusive args, non-empty layers, and widths."""
    with pytest.raises(ValueError, match="exactly one"):
        EquilibriumPropagation()

    with pytest.raises(ValueError, match="exactly one"):
        EquilibriumPropagation(
            layers=[EPLinear(2, 2, device=CPU_DEVICE)],
            layer_sizes=(2, 2),
        )

    with pytest.raises(ValueError, match="at least one layer"):
        EquilibriumPropagation(layers=[])

    with pytest.raises(ValueError, match="at least two positive widths"):
        EquilibriumPropagation(layer_sizes=(4,))

    with pytest.raises(ValueError, match="at least two positive widths"):
        EquilibriumPropagation(layer_sizes=(4, 0, 2))

    with pytest.raises(ValueError, match="expects"):
        EquilibriumPropagation(
            layers=[
                EPConv2d((1, 3, 3), out_channels=2, kernel_size=2, device=CPU_DEVICE),
                EPLinear(5, 2, device=CPU_DEVICE),
            ]
        )


def test_energy_matches_manual_formula_and_batch_permutation() -> None:
    """Free energy equals manual sum, matches forward, and is row-independent."""
    model = _make_mixed_model(seed=17)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        inputs = torch.randn(4, 18, dtype=torch.float64, device=CPU_DEVICE)
        states = [
            torch.randint(0, 2, (4, 8), device=CPU_DEVICE).double() * 2.0 - 1.0,
            torch.randint(0, 2, (4, 3), device=CPU_DEVICE).double() * 2.0 - 1.0,
            torch.randint(0, 2, (4, 2), device=CPU_DEVICE).double() * 2.0 - 1.0,
        ]

    energies = model.energy(inputs, states)
    assert energies.shape == (4,)
    assert torch.equal(model.forward(inputs, states), energies)
    assert torch.allclose(energies, _manual_energy(model, inputs, states), atol=1e-12, rtol=1e-12)

    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long, device=CPU_DEVICE)
    perm_energies = model.energy(inputs[perm], [state[perm] for state in states])
    assert torch.allclose(perm_energies, energies[perm], atol=1e-12, rtol=1e-12)


def test_energy_homogeneity_and_zero_parameter_identity() -> None:
    """Scaling all parameters by alpha scales energy by alpha; zero params give zero."""
    model = _make_linear_model(sizes=(3, 4, 2), seed=23)
    inputs = torch.tensor([[0.5, -1.2, 0.8], [-0.3, 0.7, 1.1]], dtype=torch.float64)
    states = [
        torch.tensor([[1.0, -1.0, 1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64),
    ]
    base_energy = model.energy(inputs, states).detach().clone()

    with torch.no_grad():
        for param in model.parameters():
            param.mul_(3.5)
    scaled_energy = model.energy(inputs, states)
    assert torch.allclose(scaled_energy, 3.5 * base_energy, atol=1e-12, rtol=1e-12)

    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    zero_energy = model.energy(inputs, states)
    assert torch.equal(zero_energy, torch.zeros(2, dtype=torch.float64, device=CPU_DEVICE))


def test_ising_matrix_structure_sparsity_and_beta_perturbation() -> None:
    """Ising matrix is symmetric, zero-diagonal, block-tridiagonal, and shifts linearly in beta."""
    model = _make_mixed_model(seed=31)
    sample_input = torch.linspace(-0.8, 0.9, 18, dtype=torch.float64, device=CPU_DEVICE)
    target = torch.tensor([1.0, -1.0], dtype=torch.float64, device=CPU_DEVICE)

    free_mat = model.ising_matrix(sample_input, target=None, beta=0.0)
    nudged_mat = model.ising_matrix(sample_input, target=target, beta=1.4)

    # Layer widths are (8, 3, 2) -> total spins = 13, matrix size = 14.
    assert free_mat.shape == (14, 14)
    assert free_mat.dtype == np.float64
    np.testing.assert_array_equal(free_mat, free_mat.T)
    np.testing.assert_array_equal(nudged_mat, nudged_mat.T)
    np.testing.assert_array_equal(np.diag(free_mat), np.zeros(14, dtype=np.float64))
    np.testing.assert_array_equal(np.diag(nudged_mat), np.zeros(14, dtype=np.float64))

    # Non-adjacent layers (layer 0: 0..8, layer 2: 11..13) have zero coupling.
    np.testing.assert_array_equal(free_mat[0:8, 11:13], np.zeros((8, 2), dtype=np.float64))
    np.testing.assert_array_equal(free_mat[11:13, 0:8], np.zeros((2, 8), dtype=np.float64))

    # Diagonal intra-layer blocks have zero coupling.
    np.testing.assert_array_equal(free_mat[0:8, 0:8], np.zeros((8, 8), dtype=np.float64))
    np.testing.assert_array_equal(free_mat[8:11, 8:11], np.zeros((3, 3), dtype=np.float64))
    np.testing.assert_array_equal(free_mat[11:13, 11:13], np.zeros((2, 2), dtype=np.float64))

    # Nudging perturbs only the output-layer field entries by 0.5 * beta * target.
    diff = nudged_mat - free_mat
    expected_diff = np.zeros((14, 14), dtype=np.float64)
    shift = 0.5 * 1.4 * np.array([1.0, -1.0], dtype=np.float64)
    expected_diff[11:13, 13] = shift
    expected_diff[13, 11:13] = shift
    np.testing.assert_allclose(diff, expected_diff, atol=1e-12, rtol=1e-12)


def test_ising_quadratic_form_exact_nudged_energy_identity() -> None:
    """Quadratic form -z^T J z matches E + beta * 0.5 * ||s^L - y||^2 - beta * n_out."""
    model = _make_linear_model(sizes=(3, 2, 2), seed=41)
    sample_input = torch.tensor([0.4, -0.9, 1.2], dtype=torch.float64, device=CPU_DEVICE)
    target = torch.tensor([-1.0, 1.0], dtype=torch.float64, device=CPU_DEVICE)
    beta = 0.85

    ising_mat = model.ising_matrix(sample_input, target=target, beta=beta)
    state_h = torch.tensor([[1.0, -1.0]], dtype=torch.float64, device=CPU_DEVICE)
    state_o = torch.tensor([[-1.0, -1.0]], dtype=torch.float64, device=CPU_DEVICE)

    free_energy = float(model.energy(sample_input.unsqueeze(0), [state_h, state_o]).item())
    mse_cost = 0.5 * float(((state_o - target.unsqueeze(0)) ** 2).sum().item())
    expected_hamiltonian = free_energy + beta * mse_cost - beta * 2.0

    for gauge in (1.0, -1.0):
        vec = gauge * np.array([1.0, -1.0, -1.0, -1.0, 1.0], dtype=np.float64)
        hamiltonian = float(-vec @ ising_mat @ vec)
        assert np.isclose(hamiltonian, expected_hamiltonian, atol=1e-12, rtol=1e-12)


def test_ising_matrix_requires_target_when_beta_positive() -> None:
    """ising_matrix raises ValueError if beta > 0 and target is omitted."""
    model = _make_linear_model(sizes=(2, 2), seed=43)
    sample_input = torch.tensor([0.5, -0.5], dtype=torch.float64, device=CPU_DEVICE)

    with pytest.raises(ValueError, match="requires a target"):
        model.ising_matrix(sample_input, target=None, beta=0.25)

    # Non-positive beta does not require a target.
    mat = model.ising_matrix(sample_input, target=None, beta=0.0)
    assert mat.shape == (3, 3)


def test_equilibrate_mixed_gauge_pool_selection_and_dtype() -> None:
    """equilibrate normalizes mixed +/-1 auxiliary gauges and picks lowest energy."""
    model = _make_linear_model(sizes=(2, 2, 1), seed=51, dtype=torch.float32)
    batch_inputs = torch.tensor(
        [[0.6, -0.4], [-0.8, 0.3]],
        dtype=torch.float32,
        device=CPU_DEVICE,
    )

    candidate_spins = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [-1.0, -1.0, -1.0, -1.0],
        ],
        dtype=np.float64,
    )
    sampler = _FixedPoolSampler(pools=[candidate_spins, candidate_spins])
    states = model.equilibrate(batch_inputs, sampler=sampler)

    assert sampler.call_count() == 2
    assert len(states) == 2
    assert states[0].shape == (2, 2)
    assert states[1].shape == (2, 1)
    assert states[0].dtype == torch.float32
    assert states[1].dtype == torch.float32

    for row_idx in range(2):
        ising_mat = sampler.received_matrices[row_idx]
        normalized = candidate_spins * candidate_spins[:, -1:]
        energies = -np.einsum("bi,ij,bj->b", normalized, ising_mat, normalized)
        best_row = normalized[int(np.argmin(energies)), :-1]
        got_row = torch.cat([states[0][row_idx], states[1][row_idx]]).numpy()
        np.testing.assert_allclose(got_row, best_row, atol=1e-6)


def test_equilibrate_accepts_1d_single_solution_and_rejects_bad_shapes() -> None:
    """equilibrate handles 1D single-row output and rejects malformed shapes."""
    model = _make_linear_model(sizes=(2, 2), seed=61)
    sample_input = torch.tensor([[0.2, -0.7]], dtype=torch.float64, device=CPU_DEVICE)

    # 1D vector with flipped auxiliary spin (-1) should decode cleanly.
    valid_sampler = _FixedPoolSampler(pools=[np.array([-1.0, 1.0, -1.0], dtype=np.float64)])
    states = model.equilibrate(sample_input, sampler=valid_sampler)
    assert len(states) == 1
    assert torch.equal(
        states[0],
        torch.tensor([[1.0, -1.0]], dtype=torch.float64, device=CPU_DEVICE),
    )

    bad_pools: List[np.ndarray] = [
        np.zeros((0, 3), dtype=np.float64),
        np.ones((2, 4), dtype=np.float64),
        np.ones((1, 2, 3), dtype=np.float64),
    ]
    for bad_pool in bad_pools:
        bad_sampler = _FixedPoolSampler(pools=[bad_pool])
        with pytest.raises(RuntimeError, match="spin rows of length"):
            model.equilibrate(sample_input, sampler=bad_sampler)


def test_objective_contracts_beta_scaling_detachment_and_conv_gradients() -> None:
    """objective validates beta, scales as 1/beta, detaches states, and matches gradients."""
    model = _make_mixed_model(seed=71)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(72)
        inputs = torch.randn(3, 18, dtype=torch.float64, device=CPU_DEVICE)
        free_states = [
            (torch.randint(0, 2, (3, 8), device=CPU_DEVICE).double() * 2.0 - 1.0)
            .requires_grad_(True),
            (torch.randint(0, 2, (3, 3), device=CPU_DEVICE).double() * 2.0 - 1.0)
            .requires_grad_(True),
            (torch.randint(0, 2, (3, 2), device=CPU_DEVICE).double() * 2.0 - 1.0)
            .requires_grad_(True),
        ]
        nudged_states = [
            (torch.randint(0, 2, (3, 8), device=CPU_DEVICE).double() * 2.0 - 1.0)
            .requires_grad_(True),
            (torch.randint(0, 2, (3, 3), device=CPU_DEVICE).double() * 2.0 - 1.0)
            .requires_grad_(True),
            (torch.randint(0, 2, (3, 2), device=CPU_DEVICE).double() * 2.0 - 1.0)
            .requires_grad_(True),
        ]

    for invalid_beta in (0.0, -0.5):
        with pytest.raises(ValueError, match="strictly positive beta"):
            model.objective(inputs, free_states, nudged_states, beta=invalid_beta)

    zero_loss = model.objective(inputs, free_states, free_states, beta=0.5)
    assert float(zero_loss.item()) == 0.0

    loss_beta_1 = model.objective(inputs, free_states, nudged_states, beta=0.5)
    loss_beta_2 = model.objective(inputs, free_states, nudged_states, beta=1.0)
    assert torch.allclose(loss_beta_1, 2.0 * loss_beta_2, atol=1e-12, rtol=1e-12)

    model.zero_grad()
    loss_beta_1.backward()

    # States must be detached internally, so they receive no gradient.
    for state in free_states + nudged_states:
        assert state.grad is None

    # Verify analytical gradient on the final EPLinear layer.
    last_layer = model.layers[-1]
    assert isinstance(last_layer, EPLinear)
    batch_size = float(inputs.shape[0])
    free_prev = free_states[-2].detach()
    free_out = free_states[-1].detach()
    nudged_prev = nudged_states[-2].detach()
    nudged_out = nudged_states[-1].detach()
    expected_weight_grad = (
        free_prev.T @ free_out - nudged_prev.T @ nudged_out
    ) / (batch_size * 0.5)
    expected_bias_grad = (free_out - nudged_out).mean(dim=0) / 0.5
    assert last_layer.weight.grad is not None
    assert last_layer.bias.grad is not None
    assert torch.allclose(last_layer.weight.grad, expected_weight_grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(last_layer.bias.grad, expected_bias_grad, atol=1e-12, rtol=1e-12)

    # Verify EPConv2d bias gradient equals channel-summed mean spin difference / beta.
    conv_layer = model.layers[0]
    assert isinstance(conv_layer, EPConv2d)
    assert conv_layer.bias.grad is not None
    free_conv = free_states[0].detach().reshape(3, *conv_layer.out_shape)
    nudged_conv = nudged_states[0].detach().reshape(3, *conv_layer.out_shape)
    expected_conv_bias_grad = (free_conv - nudged_conv).sum(dim=(2, 3)).mean(dim=0) / 0.5
    assert torch.allclose(
        conv_layer.bias.grad,
        expected_conv_bias_grad,
        atol=1e-12,
        rtol=1e-12,
  )

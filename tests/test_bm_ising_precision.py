"""Check that Ising conversion preserves BM energy differences and minima."""

import itertools
from copy import deepcopy

import numpy as np
import pytest
import torch

from kaiwu.classical import BruteForceOptimizer
from kaiwu.torch_plugin import BoltzmannMachine, EnergyModel


class RecordingBruteForce:
    """Keep the actual solver input while using the SDK's exact optimizer."""

    def __init__(self):
        self.matrices = []

    def solve(self, matrix):
        self.matrices.append(matrix.copy())
        return BruteForceOptimizer().solve(matrix)


def binary_energy(model, states):
    """Independent float64 sums over binary biases and upper-triangle pairs."""
    bias = model.linear_bias.detach().double().cpu().numpy()
    weights = model.quadratic_coef.detach().double().cpu().numpy()
    energy = -(states * bias).sum(axis=1)
    for first, second in itertools.combinations(range(model.num_nodes), 2):
        energy -= weights[first, second] * states[:, first] * states[:, second]
    return energy


def assert_equivalent_energies(model, matrix, visible=()):
    """All state-energy differences must agree with the converted Hamiltonian."""
    hidden = np.array(list(itertools.product((0.0, 1.0),
                                            repeat=model.num_nodes - len(visible))))
    states = np.column_stack([np.tile(visible, (len(hidden), 1)), hidden])
    expected = binary_energy(model, states)
    spins = np.column_stack([2 * hidden - 1, np.ones(len(hidden))])
    actual = -np.einsum("bi,ij,bj->b", spins, matrix, spins)
    np.testing.assert_allclose(actual - actual[0], expected - expected[0],
                               rtol=1e-6, atol=1e-8)
    return expected.min()


@pytest.mark.parametrize("conditioned", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_conversion_preserves_exact_minimum(dtype, conditioned):
    offset = int(conditioned)
    weights = torch.zeros(3 + offset, 3 + offset, dtype=dtype)
    weights[offset, offset + 1:] = 40000.0
    bias = torch.tensor([0.0] * offset + [-60000.0, -30000.0, -30000.0], dtype=dtype)
    model = BoltzmannMachine(3 + offset, quadratic_coef=weights,
                             linear_bias=bias, device=torch.device("cpu"))
    previous = {key: value.clone() for key, value in model.state_dict().items()}
    sampler = RecordingBruteForce()
    visible = (1.0,) if conditioned else ()

    if conditioned:
        samples = model.condition_sample(sampler, torch.ones(1, 1, dtype=dtype), dtype=dtype)
        torch.testing.assert_close(samples[:, :1], torch.ones_like(samples[:, :1]))
    else:
        samples = model.sample(sampler)

    matrix = sampler.matrices[0]
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    minimum = assert_equivalent_energies(model, matrix, visible)
    energies = binary_energy(model, samples.double().numpy())
    np.testing.assert_array_equal(energies, np.full(len(samples), minimum))
    assert minimum == 0.0
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, previous[key], rtol=0, atol=0)


def test_finite_fp16_column_sum_preserves_the_unique_minimum():
    # Rounding 1 + 3/8192 to 1 in FP16 reverses the order of 100 and 000.
    weights = torch.zeros(3, 3, dtype=torch.float16)
    weights[0, 1:] = torch.tensor([1.0, 3 / 8192], dtype=torch.float16)
    bias = torch.tensor([1 / 8192, -2.0, -2.0], dtype=torch.float16)
    model = BoltzmannMachine(3, quadratic_coef=weights, linear_bias=bias,
                             device=torch.device("cpu"))
    sampler = RecordingBruteForce()

    samples = model.sample(sampler)

    (matrix,) = sampler.matrices
    assert np.isfinite(matrix).all()
    np.testing.assert_array_equal(np.unique(samples.numpy(), axis=0), [[1, 0, 0]])
    minimum = assert_equivalent_energies(model, matrix)
    assert minimum == -1 / 8192


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("conditioned", [False, True])
def test_double_precision_copy_preserves_bias_below_fp32_field_resolution(dtype, conditioned):
    # A 1/16384 bias breaks the tie between 100 and 000. Even a field
    # accumulated in FP64 loses that distinction if exported as FP32.
    offset = int(conditioned)
    weights = torch.zeros(3 + offset, 3 + offset, dtype=dtype)
    weights[offset, offset + 1:] = torch.tensor([4096, 1 / 16384], dtype=dtype)
    bias = torch.tensor([0.0] * offset + [1 / 16384, -8192, -8192], dtype=dtype)
    if conditioned:
        weights[0, 1] = bias[1]
        bias[1] = 0
    model = BoltzmannMachine(3 + offset, weights, bias, device=torch.device("cpu"))
    precise = deepcopy(model).double()
    sampler = RecordingBruteForce()
    visible = (1.0,) if conditioned else ()

    if conditioned:
        samples = precise.condition_sample(sampler, torch.tensor([visible]).double())
    else:
        samples = precise.sample(sampler)

    (matrix,) = sampler.matrices
    assert matrix.dtype == np.float64
    minimum = assert_equivalent_energies(model, matrix, visible)
    assert minimum == -1 / 16384
    np.testing.assert_array_equal(np.unique(samples.numpy(), axis=0), [[*visible, 1, 0, 0]])
    assert model.linear_bias.dtype == model.quadratic_coef.dtype == dtype


def test_sampled_negative_phase_preserves_sgd_direction():
    """A rounded field can reverse both a bias update and a pair update."""
    weights = torch.zeros(4, 4, dtype=torch.float16)
    weights[0, 1] = 1
    weights[0, 2] = 3 / 8192
    bias = torch.tensor([1 / 8192, -2, -2, 1], dtype=torch.float16)
    model = BoltzmannMachine(4, quadratic_coef=weights.clone(), linear_bias=bias.clone(),
                             device=torch.device("cpu"))
    optimizer = torch.optim.SGD(model.parameters(), lr=1 / 64)
    positive = torch.tensor([[1, 1, 0, 1], [0, 0, 0, 1]], dtype=bias.dtype)
    negative = model.sample(BruteForceOptimizer()).to(bias.dtype)

    model.objective(positive, negative).backward()
    optimizer.step()

    # The unique minimum is 1001. Gradients are negative-phase moments
    # minus data moments. Sampling 0001 instead flips both g[0] and g[0,3].
    bias_grad = torch.tensor([0.5, -0.5, 0, 0], dtype=bias.dtype)
    pair_grad = torch.zeros_like(weights)
    pair_grad[0, 1] = pair_grad[1, 3] = -0.5
    pair_grad[0, 3] = 0.5
    torch.testing.assert_close(model.linear_bias.grad, bias_grad, rtol=0, atol=0)
    torch.testing.assert_close(model.quadratic_coef.grad, pair_grad, rtol=0, atol=0)
    torch.testing.assert_close(model.linear_bias, bias - bias_grad / 64, rtol=0, atol=0)
    torch.testing.assert_close(model.quadratic_coef, weights - pair_grad / 64, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64],
                         ids=["fp16", "bf16", "fp32", "fp64"])
def test_conditional_sampling_preserves_small_energy_gaps(dtype):
    # For visible 11 the stored FP16 coefficients favor hidden 11 over 01
    # by 1/4096. Rounding the visible contribution before adding bias flips it.
    weights = torch.zeros(4, 4, dtype=dtype)
    weights[:2, 2] = torch.tensor([0.59, 0.53], dtype=dtype)
    weights[2, 3] = 0.49
    bias = torch.tensor([0.0, 0.0, -1.609, 0.25], dtype=dtype)
    model = BoltzmannMachine(4, quadratic_coef=weights, linear_bias=bias,
                             device=torch.device("cpu"))
    visible = torch.tensor(list(itertools.product((0, 1), repeat=2)), dtype=dtype)
    sampler = RecordingBruteForce()

    samples = model.condition_sample(sampler, visible, dtype=dtype)

    # A solver can return both gauges for the same binary assignment.
    expected = [[0, 0, 0, 1], [0, 1, 0, 1], [1, 0, 0, 1], [1, 1, 1, 1]]
    np.testing.assert_array_equal(np.unique(samples.double().numpy(), axis=0), expected)
    for matrix, fixed in zip(sampler.matrices, visible.tolist(), strict=True):
        assert np.isfinite(matrix).all()
        assert_equivalent_energies(model, matrix, fixed)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("autocast_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("output_dtype", [None, torch.float16, torch.bfloat16])
def test_conditional_batch_preserves_visible_bits_under_autocast(dtype, autocast_dtype, output_dtype):
    # The hidden bit has bias -0.5 and coupling 1, so it must match the visible bit.
    weights = torch.tensor([[0, 1], [0, 0]], dtype=dtype)
    model = BoltzmannMachine(2, weights, torch.tensor([0, -0.5], dtype=dtype),
                             device=torch.device("cpu"))
    visible = torch.tensor([[0], [1]], dtype=dtype)

    class Sampler(RecordingBruteForce):
        def solve(self, matrix):
            assert torch.is_autocast_enabled("cpu")
            assert torch.get_autocast_dtype("cpu") == autocast_dtype
            return super().solve(matrix)

    sampler = Sampler()
    kwargs = {} if output_dtype is None else {"dtype": output_dtype}
    with torch.autocast("cpu", dtype=autocast_dtype):
        samples = model.condition_sample(sampler, visible, **kwargs)
        assert torch.is_autocast_enabled("cpu")

    assert len(sampler.matrices) == 2
    assert all(matrix.dtype == np.float32 for matrix in sampler.matrices)
    assert samples.dtype == torch.promote_types(dtype, output_dtype or torch.float32)
    np.testing.assert_array_equal(np.unique(samples.double().numpy(), axis=0), [[0, 0], [1, 1]])


@pytest.mark.parametrize("dtype,autocast_dtype", [(torch.float16, torch.bfloat16),
                                                (torch.bfloat16, torch.float16)])
def test_energy_model_batches_conditional_states_under_autocast(dtype, autocast_dtype):
    with torch.random.fork_rng(devices=[]):
        model = EnergyModel(1, 1, RecordingBruteForce()).to(device="cpu", dtype=dtype)
    with torch.no_grad():
        model.energy_bm.quadratic_coef[0, 1] = 1
        model.energy_bm.linear_bias[1] = -0.5
    visible = torch.tensor([[0.25], [0.75]], dtype=dtype, requires_grad=True)

    with torch.autocast("cpu", dtype=autocast_dtype):
        states, sizes = model.sample_hidden_state(visible)

    assert states.dtype == dtype
    assert sizes.shape == (2,) and sizes.gt(0).all()
    expected = torch.tensor([[0.25, 0], [0.75, 1]], dtype=dtype)
    torch.testing.assert_close(states, expected.repeat_interleave(sizes, dim=0))
    states[:, 0].sum().backward()
    torch.testing.assert_close(visible.grad[:, 0], sizes.to(dtype))


@pytest.mark.parametrize("dtype,autocast", [(torch.float16, False), (torch.float32, True)])
def test_conditional_drive_is_computed_before_low_precision_overflow(dtype, autocast):
    weights = torch.zeros(4, 4, dtype=dtype)
    weights[:2, 2] = 40000.0
    hidden_bias = -60000.0 if dtype == torch.float16 else -90000.0
    model = BoltzmannMachine(4, quadratic_coef=weights,
                             linear_bias=torch.tensor([0.0, 0.0, hidden_bias, -1.0],
                                                      dtype=dtype),
                             device=torch.device("cpu"))
    visible = torch.ones(1, 2, dtype=dtype)
    sampler = RecordingBruteForce()

    with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
        samples = model.condition_sample(sampler, visible, dtype=dtype)
        assert torch.is_autocast_enabled("cpu") == autocast

    matrix = sampler.matrices[0]
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    minimum = assert_equivalent_energies(model, matrix, (1.0, 1.0))
    np.testing.assert_array_equal(binary_energy(model, samples.double().numpy()),
                                  np.full(len(samples), minimum))
    torch.testing.assert_close(samples[:, :2], visible.expand(len(samples), -1))


@pytest.mark.parametrize("dtype,numpy_dtype", [(torch.float32, np.float32),
                                              (torch.float64, np.float64)])
def test_normal_precision_conversion_retains_dtype_and_values(dtype, numpy_dtype):
    weights = torch.tensor([[0.0, 0.5 + 2.0 ** -30, -0.25],
                            [0.0, 0.0, 0.75], [0.0, 0.0, 0.0]], dtype=dtype)
    model = BoltzmannMachine(3, quadratic_coef=weights,
                             linear_bias=torch.tensor([0.25, -0.5, 0.125], dtype=dtype),
                             device=torch.device("cpu"))

    matrix = model.get_ising_matrix()
    sampler = RecordingBruteForce()
    model.condition_sample(sampler, torch.tensor([[0.0]], dtype=dtype), dtype=dtype)

    assert matrix.dtype == sampler.matrices[0].dtype == numpy_dtype
    assert_equivalent_energies(model, matrix)
    assert_equivalent_energies(model, sampler.matrices[0], (0.0,))
    assert matrix[0, 1] == weights[0, 1].item() / 8


def test_conversion_preserves_symmetric_coefficient_override():
    class ScaledModel(BoltzmannMachine):
        def symmetrized_quadratic_coef(self):
            return 2 * super().symmetrized_quadratic_coef()

    model = ScaledModel(2, quadratic_coef=torch.tensor([[0.0, 0.25], [0.0, 0.0]],
                                                      dtype=torch.float16),
                        linear_bias=torch.zeros(2, dtype=torch.float16),
                        device=torch.device("cpu"))

    matrix = model.get_ising_matrix()

    np.testing.assert_array_equal(matrix, [[0.0, 0.0625, 0.0625],
                                          [0.0625, 0.0, 0.0625],
                                          [0.0625, 0.0625, 0.0]])

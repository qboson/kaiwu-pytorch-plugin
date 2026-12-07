"""Mathematical and boundary contract tests for ``GaussianBernoulliRestrictedBoltzmannMachine``.

Every case runs purely on CPU with explicit ``torch.device("cpu")`` tensors,
explicit parameter assignments, and RNG isolation via ``torch.random.fork_rng``.
The suite pins variance clipping, initialization bounds, exact thermodynamic
marginalization and conditional expectations, analytical parameter/input
gradients, Gaussian-marginalized Ising equivalence across all binary states,
conditional inference thresholds/noise scaling, sampler gauge invariance, and
multi-mode Gibbs sampling contracts.
"""

from contextlib import AbstractContextManager, contextmanager
import itertools
import math
from typing import Callable, List, Optional, Sequence

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import abstract_boltzmann_machine as abm_module
from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine

CPU_DEVICE = torch.device("cpu")


class _RecordingSampler:
    """Deterministic mock sampler recording every received Ising matrix."""

    def __init__(
        self,
        solutions: Optional[Sequence[np.ndarray]] = None,
        error: Optional[Exception] = None,
        on_solve: Optional[Callable[[], None]] = None,
    ) -> None:
        self._solutions = list(solutions) if solutions is not None else []
        self._error = error
        self._on_solve = on_solve
        self.received_matrices: List[np.ndarray] = []

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Record ``ising_mat`` and return configured spins or raise."""
        call_index = len(self.received_matrices)
        self.received_matrices.append(np.array(ising_mat, copy=True))
        if self._on_solve is not None:
            self._on_solve()
        if self._error is not None:
            raise self._error
        if self._solutions:
            return self._solutions[min(call_index, len(self._solutions) - 1)]
        return np.ones((2, ising_mat.shape[0]), dtype=np.float32)

    def call_count(self) -> int:
        """Return the number of ``solve`` invocations."""
        return len(self.received_matrices)


def _make_context_spy(events: List[str]) -> Callable[[], AbstractContextManager]:
    """Create a context-manager factory recording enter and exit lifecycle events."""

    @contextmanager
    def _spy():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    return _spy


def _make_gbrbm(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    quadratic: torch.Tensor,
    linear_bias: torch.Tensor,
    is_visible_gaussian: bool = True,
    eps: float = 1e-8,
) -> GaussianBernoulliRestrictedBoltzmannMachine:
    """Construct a deterministic float64 CPU GBRBM with explicit parameters."""
    num_gaussian, num_bernoulli = quadratic.shape
    num_visible = num_gaussian if is_visible_gaussian else num_bernoulli
    num_hidden = num_bernoulli if is_visible_gaussian else num_gaussian
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=num_visible,
        num_hidden=num_hidden,
        is_visible_gaussian=is_visible_gaussian,
        eps=eps,
        dtype=torch.float64,
        linear_bias=linear_bias.clone(),
        quadratic_coef=quadratic.clone(),
        device=CPU_DEVICE,
    )
    with torch.no_grad():
        model.mu.copy_(mu)
        model.log_var.copy_(log_var)
    return model


def _all_binary_states(num_bits: int) -> torch.Tensor:
    """Return all ``2^num_bits`` binary {0, 1} rows in lexicographical order."""
    rows = list(itertools.product((0.0, 1.0), repeat=num_bits))
    return torch.tensor(rows, dtype=torch.float64, device=CPU_DEVICE)


def test_variance_std_and_precision_properties_with_eps_clamping() -> None:
    """var, std, and diag_precision enforce exp(log_var).clip(min=eps) consistently."""
    eps = 1e-4
    model = _make_gbrbm(
        mu=torch.tensor([0.5, -0.5, 1.0], dtype=torch.float64),
        log_var=torch.tensor([-30.0, math.log(0.25), math.log(4.0)], dtype=torch.float64),
        quadratic=torch.zeros(3, 2, dtype=torch.float64),
        linear_bias=torch.zeros(2, dtype=torch.float64),
        eps=eps,
    )

    expected_var = torch.tensor([1e-4, 0.25, 4.0], dtype=torch.float64, device=CPU_DEVICE)
    expected_std = torch.tensor([1e-2, 0.5, 2.0], dtype=torch.float64, device=CPU_DEVICE)
    expected_prec = torch.diag(torch.tensor([1e4, 4.0, 0.25], dtype=torch.float64))

    torch.testing.assert_close(model.var, expected_var, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(model.std, expected_std, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(model.diag_precision, expected_prec, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        model.diag_precision @ torch.diag(model.var),
        torch.eye(3, dtype=torch.float64, device=CPU_DEVICE),
        rtol=1e-12,
        atol=1e-12,
    )


def test_init_parameter_clipping_bounds_and_selective_preservation() -> None:
    """init_parameter clips newly initialized tensors and preserves locked tensors."""
    quad_fixed = torch.full((4, 3), 2.5, dtype=torch.float64, device=CPU_DEVICE)
    bias_fixed = torch.full((3,), -3.0, dtype=torch.float64, device=CPU_DEVICE)
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=4,
        num_hidden=3,
        dtype=torch.float64,
        quadratic_coef=quad_fixed,
        linear_bias=bias_fixed,
        device=CPU_DEVICE,
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model.init_parameter(
            init_var=2.5,
            std=0.05,
            max_fold=4.0,
            init_quadratic=False,
            init_linear=False,
        )

    bound = 0.05 * 4.0
    assert torch.all(model.mu.detach().abs() <= bound + 1e-12)
    torch.testing.assert_close(
        model.log_var.detach(),
        torch.full((4,), math.log(2.5), dtype=torch.float64, device=CPU_DEVICE),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(model.quadratic_coef.detach(), quad_fixed, rtol=0.0, atol=0.0)
    torch.testing.assert_close(model.linear_bias.detach(), bias_fixed, rtol=0.0, atol=0.0)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        model.init_parameter(
            init_var=1.0,
            std=0.2,
            max_fold=1.5,
            init_quadratic=True,
            init_linear=True,
        )
    assert torch.all(model.quadratic_coef.detach().abs() <= 0.3 + 1e-12)
    assert torch.all(model.linear_bias.detach().abs() <= 0.3 + 1e-12)


@pytest.mark.parametrize("is_visible_gaussian", [True, False])
def test_minimal_1x1_model_supports_all_public_methods_in_both_orientations(
    is_visible_gaussian: bool,
) -> None:
    """1x1 GBRBM works end-to-end across all public methods in both layouts."""
    model = _make_gbrbm(
        mu=torch.tensor([0.7], dtype=torch.float64),
        log_var=torch.tensor([math.log(2.0)], dtype=torch.float64),
        quadratic=torch.tensor([[1.2]], dtype=torch.float64),
        linear_bias=torch.tensor([-0.4], dtype=torch.float64),
        is_visible_gaussian=is_visible_gaussian,
    )
    assert model.num_gaussian == 1
    assert model.num_bernoulli == 1
    assert model.num_nodes == 2

    s_all = torch.tensor([[0.5, 1.0], [-1.0, 0.0]], dtype=torch.float64, device=CPU_DEVICE)
    s_g = s_all[:, :1]
    s_b = s_all[:, 1:]

    energies = model(s_all)
    marginal = model.marginal_energy(s_g)
    pos_phase = model.positive_phase_energy_expectation(s_g)
    ising = model.get_ising_matrix()
    inf_g = model.infer_from_gaussian(s_g, binarize=True, no_random=True)
    inf_b = model.infer_from_bernoulli(s_b, no_random=True)
    sampled = model.sample(_RecordingSampler(solutions=[np.array([[1.0, 1.0], [-1.0, 1.0]])]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        gibbs = model.gibbs_sample(n_step=2, n_burnin=1, s_gaussian=s_g)

    assert energies.shape == (2,)
    assert marginal.shape == (2,)
    assert pos_phase.shape == (2,)
    assert ising.shape == (2, 2)
    assert inf_g.shape == (2, 2)
    assert inf_b.shape == (2, 2)
    assert sampled.shape == (2, 2)
    assert gibbs.shape == (4, 2)


def test_marginal_energy_matches_exact_log_partition_over_all_bernoulli_states() -> None:
    """marginal_energy equals -log sum_h exp(-E(s_g, h)) across all 2^B states."""
    model = _make_gbrbm(
        mu=torch.tensor([0.4, -0.8, 1.1], dtype=torch.float64),
        log_var=torch.tensor([math.log(0.5), math.log(2.0), math.log(1.5)], dtype=torch.float64),
        quadratic=torch.tensor(
            [
                [0.6, -0.4, 0.9, -0.2],
                [-0.5, 0.7, -0.1, 0.8],
                [0.3, 0.2, -0.6, 0.4],
            ],
            dtype=torch.float64,
        ),
        linear_bias=torch.tensor([0.25, -0.5, 0.1, 0.75], dtype=torch.float64),
    )
    s_gaussian = torch.tensor(
        [[1.2, -0.4, 0.6], [-0.9, 1.5, -0.3]],
        dtype=torch.float64,
        device=CPU_DEVICE,
    )
    all_h = _all_binary_states(4)

    expected_free = []
    for row in s_gaussian:
        batch_g = row.unsqueeze(0).expand(all_h.shape[0], -1)
        joint_energies = model.energy(torch.cat([batch_g, all_h], dim=1))
        expected_free.append(-torch.logsumexp(-joint_energies, dim=0))
    expected = torch.stack(expected_free)

    actual = model.marginal_energy(s_gaussian)
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_positive_phase_energy_expectation_matches_exact_conditional_expectation() -> None:
    """positive_phase_energy_expectation equals sum_h P(h | s_g) E(s_g, h)."""
    model = _make_gbrbm(
        mu=torch.tensor([-0.3, 0.9, 0.2], dtype=torch.float64),
        log_var=torch.tensor([math.log(1.2), math.log(0.8), math.log(2.5)], dtype=torch.float64),
        quadratic=torch.tensor(
            [
                [0.5, -0.3, 0.7, 0.1],
                [-0.2, 0.6, -0.4, 0.9],
                [0.8, -0.1, 0.2, -0.5],
            ],
            dtype=torch.float64,
        ),
        linear_bias=torch.tensor([-0.4, 0.3, 0.6, -0.2], dtype=torch.float64),
    )
    s_gaussian = torch.tensor(
        [[0.7, -1.1, 0.4], [-0.5, 0.8, 1.3]],
        dtype=torch.float64,
        device=CPU_DEVICE,
    )
    all_h = _all_binary_states(4)

    expected_list = []
    for row in s_gaussian:
        batch_g = row.unsqueeze(0).expand(all_h.shape[0], -1)
        joint_energies = model.energy(torch.cat([batch_g, all_h], dim=1))
        cond_probs = torch.softmax(-joint_energies, dim=0)
        expected_list.append(torch.sum(cond_probs * joint_energies))
    expected = torch.stack(expected_list)

    actual = model.positive_phase_energy_expectation(s_gaussian, enable_grad=False)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_forward_backpropagates_exact_closed_form_gradients_for_all_tensors() -> None:
    """forward() yields exact analytical gradients for mu, log_var, W, b, and input."""
    model = _make_gbrbm(
        mu=torch.tensor([0.5, -1.2], dtype=torch.float64),
        log_var=torch.tensor([math.log(2.0), math.log(0.5)], dtype=torch.float64),
        quadratic=torch.tensor([[1.1, -0.7, 0.4], [-0.3, 0.9, -0.6]], dtype=torch.float64),
        linear_bias=torch.tensor([0.2, -0.4, 0.8], dtype=torch.float64),
    )
    s_all = torch.tensor(
        [
            [1.4, -0.3, 1.0, 0.0, 1.0],
            [-0.8, 0.9, 0.0, 1.0, 1.0],
            [0.2, 0.4, 1.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
        device=CPU_DEVICE,
        requires_grad=True,
    )

    total = model(s_all).sum()
    total.backward()

    v_part = s_all.detach()[:, :2]
    h_part = s_all.detach()[:, 2:]
    var = model.var.detach()
    mu = model.mu.detach()
    weight = model.quadratic_coef.detach()
    bias = model.linear_bias.detach()

    expected_mu_grad = -torch.sum((v_part - mu) / var, dim=0)
    expected_log_var_grad = (
        -0.5 * torch.sum((v_part - mu).square() / var, dim=0)
        + torch.sum((v_part / var) * (h_part @ weight.T), dim=0)
    )
    expected_w_grad = -(v_part / var).T @ h_part
    expected_b_grad = -torch.sum(h_part, dim=0)
    expected_v_grad = (v_part - mu) / var - (h_part @ weight.T) / var
    expected_h_grad = -(v_part / var) @ weight - bias
    expected_s_grad = torch.cat([expected_v_grad, expected_h_grad], dim=1)

    assert model.mu.grad is not None
    assert model.log_var.grad is not None
    assert model.quadratic_coef.grad is not None
    assert model.linear_bias.grad is not None
    assert s_all.grad is not None

    torch.testing.assert_close(model.mu.grad, expected_mu_grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(model.log_var.grad, expected_log_var_grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        model.quadratic_coef.grad, expected_w_grad, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(model.linear_bias.grad, expected_b_grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(s_all.grad, expected_s_grad, rtol=1e-12, atol=1e-12)


def test_positive_phase_gradients_treat_probs_as_detached_and_respect_enable_grad() -> None:
    """Positive phase treats Bernoulli probs as detached constants and honors enable_grad."""
    mu = torch.tensor([0.3, -0.6], dtype=torch.float64)
    log_var = torch.tensor([math.log(1.5), math.log(0.75)], dtype=torch.float64)
    weight = torch.tensor([[0.8, -0.4], [0.2, 0.9]], dtype=torch.float64)
    bias = torch.tensor([0.1, -0.3], dtype=torch.float64)

    model_pos = _make_gbrbm(mu, log_var, weight, bias)
    model_ref = _make_gbrbm(mu, log_var, weight, bias)

    s_g_pos = torch.tensor(
        [[1.1, -0.5], [-0.4, 0.8]], dtype=torch.float64, device=CPU_DEVICE, requires_grad=True
    )
    s_g_ref = s_g_pos.detach().clone().requires_grad_(True)

    with torch.no_grad():
        energy_nograd = model_pos.energy(
            torch.cat([s_g_pos, torch.ones_like(s_g_pos)], dim=1),
            enable_grad=False,
        )
        assert not energy_nograd.requires_grad
        # Explicit enable_grad=True overrides outer no_grad just like torch.set_grad_enabled.
        pos_val = model_pos.positive_phase_energy_expectation(s_g_pos, enable_grad=True)
    assert pos_val.requires_grad
    pos_val.sum().backward()

    detached_probs = model_ref.infer_from_gaussian(s_g_ref.detach(), binarize=False)[:, 2:].detach()
    ref_val = model_ref(torch.cat([s_g_ref, detached_probs], dim=1))
    ref_val.sum().backward()

    assert s_g_pos.grad is not None and s_g_ref.grad is not None
    torch.testing.assert_close(s_g_pos.grad, s_g_ref.grad, rtol=1e-12, atol=1e-12)
    for param_pos, param_ref in zip(model_pos.parameters(), model_ref.parameters()):
        assert param_pos.grad is not None and param_ref.grad is not None
        torch.testing.assert_close(param_pos.grad, param_ref.grad, rtol=1e-12, atol=1e-12)


def test_get_ising_matrix_structure_symmetry_and_zero_parameter_identity() -> None:
    """get_ising_matrix builds exact symmetric (B+1)x(B+1) blocks and zeros out when W,b=0."""
    mu = torch.tensor([0.6, -0.4], dtype=torch.float64)
    log_var = torch.tensor([math.log(2.0), math.log(0.5)], dtype=torch.float64)
    weight = torch.tensor([[0.8, -0.3, 0.5], [-0.2, 0.7, 0.4]], dtype=torch.float64)
    bias = torch.tensor([0.3, -0.5, 0.2], dtype=torch.float64)
    model = _make_gbrbm(mu, log_var, weight, bias)

    ising = model.get_ising_matrix()
    assert ising.shape == (4, 4)
    np.testing.assert_allclose(ising, ising.T, rtol=1e-12, atol=1e-12)
    assert ising[-1, -1] == pytest.approx(0.0, abs=1e-15)

    inv_var = torch.diag(1.0 / model.var.detach())
    q_mat = (weight.T @ inv_var @ weight).numpy()
    l_vec = (weight.T @ (mu / model.var.detach()) + bias).numpy()

    np.testing.assert_allclose(ising[:-1, :-1], 0.125 * q_mat, rtol=1e-12, atol=1e-12)
    expected_linear = 0.25 * l_vec + 0.125 * q_mat.sum(axis=0)
    np.testing.assert_allclose(ising[:-1, -1], expected_linear, rtol=1e-12, atol=1e-12)

    zero_model = _make_gbrbm(
        mu=mu,
        log_var=log_var,
        quadratic=torch.zeros(2, 3, dtype=torch.float64),
        linear_bias=torch.zeros(3, dtype=torch.float64),
    )
    np.testing.assert_array_equal(zero_model.get_ising_matrix(), np.zeros((4, 4), dtype=np.float64))


def test_get_ising_matrix_exact_constant_offset_equivalence_over_all_states() -> None:
    """-x_tilde^T M x_tilde matches marginalized Bernoulli energy up to an exact constant."""
    mu = torch.tensor([0.5, -0.7, 0.9], dtype=torch.float64)
    log_var = torch.tensor([math.log(1.2), math.log(0.8), math.log(2.5)], dtype=torch.float64)
    weight = torch.tensor(
        [
            [0.7, -0.5, 0.3, 0.2],
            [-0.4, 0.8, -0.6, 0.1],
            [0.2, 0.3, 0.9, -0.7],
        ],
        dtype=torch.float64,
    )
    bias = torch.tensor([0.15, -0.35, 0.5, -0.25], dtype=torch.float64)
    model = _make_gbrbm(mu, log_var, weight, bias)

    ising = model.get_ising_matrix()
    inv_var = torch.diag(1.0 / model.var.detach())
    q_mat = (weight.T @ inv_var @ weight).numpy()
    l_vec = (weight.T @ (mu / model.var.detach()) + bias).numpy()
    expected_offset = 0.125 * float(q_mat.sum()) + 0.5 * float(l_vec.sum())

    all_h = _all_binary_states(4).numpy()
    offsets = []
    for h_vec in all_h:
        f_eff = -0.5 * float(h_vec @ q_mat @ h_vec) - float(l_vec @ h_vec)
        x_tilde = np.concatenate([2.0 * h_vec - 1.0, [1.0]])
        ising_energy = -float(x_tilde @ ising @ x_tilde)
        offsets.append(ising_energy - f_eff)

    np.testing.assert_allclose(offsets, expected_offset, rtol=1e-12, atol=1e-12)


def test_infer_from_gaussian_thermodynamic_consistency_thresholds_and_sampling() -> None:
    """Conditional probs equal sigmoid(E(v,h_j=0)-E(v,h_j=1)) and honor boundary rules."""
    model = _make_gbrbm(
        mu=torch.tensor([0.4, -0.5], dtype=torch.float64),
        log_var=torch.tensor([math.log(2.0), math.log(0.5)], dtype=torch.float64),
        quadratic=torch.tensor([[1.0, 0.0, 0.5], [-0.5, 0.0, 0.8]], dtype=torch.float64),
        linear_bias=torch.tensor([0.2, 0.0, -0.3], dtype=torch.float64),
    )
    # Unit 1 has zero weight & zero bias => exact logit = 0.0 (prob = 0.5).
    s_g = torch.tensor([[1.0, -0.5], [0.0, 0.0]], dtype=torch.float64, device=CPU_DEVICE)
    prob_state = model.infer_from_gaussian(s_g, binarize=False)
    probs = prob_state[:, 2:]
    assert not prob_state.requires_grad

    base_h = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]], dtype=torch.float64)
    for unit_idx in range(3):
        h_zero = base_h.clone()
        h_one = base_h.clone()
        h_zero[:, unit_idx] = 0.0
        h_one[:, unit_idx] = 1.0
        delta_e = model.energy(torch.cat([s_g, h_zero], dim=1)) - model.energy(
            torch.cat([s_g, h_one], dim=1)
        )
        torch.testing.assert_close(
            probs[:, unit_idx], torch.sigmoid(delta_e), rtol=1e-12, atol=1e-12
        )

    det_state = model.infer_from_gaussian(s_g, binarize=True, no_random=True)
    # Exact prob == 0.5 maps to 1.0 via prob >= 0.5.
    assert det_state[0, 3].item() == 1.0
    assert det_state[1, 3].item() == 1.0
    torch.testing.assert_close(det_state[:, 2:], (probs >= 0.5).to(torch.float64))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        rand_a = model.infer_from_gaussian(s_g, binarize=True, no_random=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        rand_b = model.infer_from_gaussian(s_g, binarize=True, no_random=False)
    assert torch.equal(rand_a, rand_b)
    assert torch.all((rand_a[:, 2:] == 0.0) | (rand_a[:, 2:] == 1.0))

    extreme_model = _make_gbrbm(
        mu=torch.zeros(1, dtype=torch.float64),
        log_var=torch.zeros(1, dtype=torch.float64),
        quadratic=torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        linear_bias=torch.tensor([40.0, -40.0], dtype=torch.float64),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        extreme_out = extreme_model.infer_from_gaussian(
            torch.zeros(4, 1, dtype=torch.float64), binarize=True, no_random=False
        )
    torch.testing.assert_close(
        extreme_out[:, 1:],
        torch.tensor([[1.0, 0.0]] * 4, dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )


def test_infer_from_bernoulli_deterministic_mean_and_linear_std_noise_scaling() -> None:
    """Conditional Gaussian sampling scales noise linearly with std under fixed RNG seed."""
    mu = torch.tensor([0.5, -1.0, 0.25], dtype=torch.float64)
    weight = torch.tensor([[0.6, -0.3], [0.2, 0.9], [-0.4, 0.5]], dtype=torch.float64)
    bias = torch.zeros(2, dtype=torch.float64)

    model_unit = _make_gbrbm(mu, torch.zeros(3, dtype=torch.float64), weight, bias)
    model_scaled = _make_gbrbm(
        mu, torch.full((3,), 2.0 * math.log(3.0), dtype=torch.float64), weight, bias
    )

    s_b = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64, device=CPU_DEVICE)
    det = model_unit.infer_from_bernoulli(s_b, no_random=True)
    expected_mean = s_b @ weight.T + mu
    assert not det.requires_grad
    torch.testing.assert_close(det[:, :3], expected_mean, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(det[:, 3:], s_b, rtol=0.0, atol=0.0)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202)
        sample_unit = model_unit.infer_from_bernoulli(s_b, no_random=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202)
        sample_scaled = model_scaled.infer_from_bernoulli(s_b, no_random=False)

    noise_unit = sample_unit[:, :3] - expected_mean
    noise_scaled = sample_scaled[:, :3] - expected_mean
    torch.testing.assert_close(noise_scaled, 3.0 * noise_unit, rtol=1e-12, atol=1e-12)


def test_sample_gauge_spin_flip_invariance_and_kpp_caller_context_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """sample() is invariant to gauge spin sign flips and cleans up kpp_caller_context."""
    model = _make_gbrbm(
        mu=torch.tensor([0.5, -0.5], dtype=torch.float64),
        log_var=torch.zeros(2, dtype=torch.float64),
        quadratic=torch.tensor([[1.0, -0.5], [0.25, 0.75]], dtype=torch.float64),
        linear_bias=torch.tensor([0.1, -0.2], dtype=torch.float64),
    )

    spins = np.array([[1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]], dtype=np.float64)
    out_pos = model.sample(_RecordingSampler(solutions=[spins]))
    out_neg = model.sample(_RecordingSampler(solutions=[-spins]))
    torch.testing.assert_close(out_pos, out_neg, rtol=0.0, atol=0.0)

    events: List[str] = []
    monkeypatch.setattr(abm_module, "kpp_caller_context", _make_context_spy(events))

    ok_sampler = _RecordingSampler(
        solutions=[spins],
        on_solve=lambda: events.append("solve"),
    )
    model.sample(ok_sampler)
    assert events == ["enter", "solve", "exit"]

    events.clear()
    err_sampler = _RecordingSampler(
        error=RuntimeError("solver crash"),
        on_solve=lambda: events.append("solve"),
    )
    with pytest.raises(RuntimeError, match="solver crash"):
        model.sample(err_sampler)
    assert events == ["enter", "solve", "exit"]


@pytest.mark.parametrize("n_burnin,expected_steps", [(0, 4), (1, 4), (2, 3), (4, 1)])
def test_gibbs_sample_all_init_modes_burnin_counts_and_determinism(
    n_burnin: int,
    expected_steps: int,
) -> None:
    """gibbs_sample supports all 4 init paths, exact burn-in row counts, and seeded runs."""
    model = _make_gbrbm(
        mu=torch.tensor([0.2, -0.3], dtype=torch.float64),
        log_var=torch.zeros(2, dtype=torch.float64),
        quadratic=torch.tensor([[0.4, -0.2, 0.3], [-0.1, 0.5, -0.4]], dtype=torch.float64),
        linear_bias=torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64),
    )
    s_g = torch.tensor([[0.5, -0.5], [1.0, 0.0]], dtype=torch.float64, device=CPU_DEVICE)
    s_b = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64, device=CPU_DEVICE)
    sampler = _RecordingSampler(
        solutions=[np.array([[1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, -1.0, 1.0]])]
    )

    configs = [
        {"s_gaussian": s_g},
        {"s_bernoulli": s_b},
        {"sampler": sampler},
        {"n_sample": 2},
    ]
    for kwargs in configs:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(303)
            chain_a = model.gibbs_sample(n_step=4, n_burnin=n_burnin, **kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(303)
            chain_b = model.gibbs_sample(n_step=4, n_burnin=n_burnin, **kwargs)

        assert chain_a.shape == (expected_steps * 2, 5)
        assert chain_a.dtype == torch.float64
        assert chain_a.device == CPU_DEVICE
        assert not chain_a.requires_grad
        assert torch.all(torch.isfinite(chain_a))
        assert torch.all((chain_a[:, 2:] == 0.0) | (chain_a[:, 2:] == 1.0))
        assert torch.equal(chain_a, chain_b)

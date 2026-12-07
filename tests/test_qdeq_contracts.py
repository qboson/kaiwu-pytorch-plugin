"""Mathematical and boundary contract tests for ``QDEQ`` and ``QDEQConfig``.

Every case runs purely on CPU with explicit ``torch.device("cpu")`` tensors,
deterministic local samplers or exact-fixed-point overrides, and RNG state
isolated through ``torch.random.fork_rng``. The suite verifies configuration
defaults and validation, Ising coefficient encoding and gauge invariance,
forward stopping and best-iterate tracking, backward Anderson convergence and
batch independence, exact implicit-function-theorem gradients, Hutchinson
Jacobian regularization, and solver context lifecycle guarantees.
"""

from contextlib import AbstractContextManager, contextmanager
import itertools
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import QDEQ, QDEQConfig
from kaiwu.torch_plugin import qdeq as qdeq_module

CPU_DEVICE = torch.device("cpu")


class _LocalSearchSampler:
    """Deterministic Ising optimizer maximizing ``s^T J s`` via spin flips."""

    def __init__(self, restarts: int = 4, seed: int = 0) -> None:
        self._restarts = restarts
        self._seed = seed
        self.received_matrices: List[np.ndarray] = []

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Record ``ising_mat`` and return locally optimal spin rows."""
        self.received_matrices.append(np.array(ising_mat, copy=True))
        rng = np.random.default_rng(self._seed)
        coupling = (ising_mat + ising_mat.T) / 2.0
        np.fill_diagonal(coupling, 0.0)
        rows = []
        for _ in range(self._restarts):
            spins = rng.choice([-1.0, 1.0], size=coupling.shape[0])
            field = coupling @ spins
            while True:
                gain = -4.0 * spins * field
                idx = int(np.argmax(gain))
                if gain[idx] <= 1e-12:
                    break
                spins[idx] = -spins[idx]
                field += 2.0 * spins[idx] * coupling[:, idx]
            rows.append(spins.copy())
        return np.stack(rows)

    def call_count(self) -> int:
        """Return how many times ``solve`` was invoked."""
        return len(self.received_matrices)


class _ScriptedSampler:
    """Deterministic sampler returning preconfigured spin arrays per call."""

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
        """Record the Ising matrix and return the scripted spin array."""
        call_index = len(self.received_matrices)
        self.received_matrices.append(np.array(ising_mat, copy=True))
        if self._on_solve is not None:
            self._on_solve()
        if self._error is not None:
            raise self._error
        if self._solutions:
            return self._solutions[min(call_index, len(self._solutions) - 1)]
        return np.ones((1, ising_mat.shape[0]), dtype=np.float64)

    def call_count(self) -> int:
        """Return how many times ``solve`` was invoked."""
        return len(self.received_matrices)


class _AffineLayer(nn.Module):
    """Contractive affine equilibrium layer ``z W^T + x U^T + b``."""

    def __init__(
        self,
        weight_z: torch.Tensor,
        weight_x: torch.Tensor,
        bias: torch.Tensor,
    ) -> None:
        super().__init__()
        self.weight_z = nn.Parameter(weight_z.to(device=CPU_DEVICE).clone())
        self.weight_x = nn.Parameter(weight_x.to(device=CPU_DEVICE).clone())
        self.bias = nn.Parameter(bias.to(device=CPU_DEVICE).clone())

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Compute one fixed-point update ``z @ W_z^T + x @ W_x^T + b``."""
        return z @ self.weight_z.T + x @ self.weight_x.T + self.bias

    def exact_fixed_point(self, x: torch.Tensor) -> torch.Tensor:
        """Return the analytical fixed point ``z*`` satisfying ``z* = f(z*, x)``."""
        dim = self.weight_z.shape[0]
        eye = torch.eye(dim, dtype=self.weight_z.dtype, device=CPU_DEVICE)
        rhs = (x @ self.weight_x.T + self.bias).detach()
        return torch.linalg.solve(eye - self.weight_z.detach(), rhs.T).T


class _TanhContractionLayer(nn.Module):
    """Smooth nonlinear contraction ``scale * tanh(z W_z^T + x W_x^T + b) + 0.1 x``."""

    def __init__(
        self,
        weight_z: torch.Tensor,
        weight_x: torch.Tensor,
        bias: torch.Tensor,
        scale: float = 0.4,
    ) -> None:
        super().__init__()
        self.weight_z = nn.Parameter(weight_z.to(device=CPU_DEVICE).clone())
        self.weight_x = nn.Parameter(weight_x.to(device=CPU_DEVICE).clone())
        self.bias = nn.Parameter(bias.to(device=CPU_DEVICE).clone())
        self.scale = scale

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the nonlinear equilibrium map."""
        preact = z @ self.weight_z.T + x @ self.weight_x.T + self.bias
        return self.scale * torch.tanh(preact) + 0.1 * x


class _RecordingContext:
    """Context manager recording enter and exit lifecycle events."""

    def __init__(self, events: List[str], label: str) -> None:
        self._events = events
        self._label = label

    def __enter__(self) -> None:
        self._events.append(f"{self._label}:enter")

    def __exit__(self, *_exc: object) -> None:
        self._events.append(f"{self._label}:exit")


class _ExactLinearQDEQ(QDEQ):
    """QDEQ subclass solving contractive linear maps analytically in forward."""

    def __init__(
        self,
        weight: torch.Tensor,
        config: Optional[QDEQConfig] = None,
    ) -> None:
        self.weight = weight.to(device=CPU_DEVICE)

        class _LinearInject(nn.Module):
            """Linear map ``z @ W^T + x`` for arbitrary leading batch dims."""

            def __init__(self, w_mat: torch.Tensor) -> None:
                super().__init__()
                self.w_mat = nn.Parameter(w_mat.clone())

            def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
                """Apply linear map on the last dimension."""
                return z @ self.w_mat.T + x

        super().__init__(_LinearInject(self.weight), sampler=None, config=config)

    def solve_fixed_point(
        self,
        func: Callable[[torch.Tensor], torch.Tensor],
        z0: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Solve ``z = z @ W^T + x`` directly by linear inversion."""
        x_term = func(torch.zeros_like(z0))
        dim = self.weight.shape[0]
        eye = torch.eye(dim, dtype=self.weight.dtype, device=CPU_DEVICE)
        inv_t = torch.linalg.inv(eye - self.weight.detach()).T
        z_star = x_term @ inv_t
        return z_star, {"nstep": 1.0, "residual": 0.0}


def _make_context_spy(events: List[str]) -> Callable[[], AbstractContextManager]:
    """Build a context-manager factory recording enter and exit events."""

    @contextmanager
    def _spy():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    return _spy


def _exhaustive_spin_rows(num_vars: int, flip_gauge: bool = False) -> np.ndarray:
    """Generate all ``2^num_vars`` spin rows with an auxiliary gauge spin."""
    rows = np.array(
        [list(bits) + [1.0] for bits in itertools.product((-1.0, 1.0), repeat=num_vars)],
        dtype=np.float64,
    )
    return -rows if flip_gauge else rows


def _contractive_matrix(dim: int, spectral_norm: float, seed: int) -> torch.Tensor:
    """Create a deterministic float64 matrix with exact 2-norm ``spectral_norm``."""
    generator = torch.Generator(device=CPU_DEVICE).manual_seed(seed)
    raw = torch.randn(dim, dim, generator=generator, dtype=torch.float64)
    return spectral_norm * raw / torch.linalg.matrix_norm(raw, 2)


def test_qdeq_config_default_values_and_default_construction() -> None:
    """Default config fields, initial QDEQ attributes, and stats copies match contract."""
    cfg = QDEQConfig()
    assert cfg.f_thres == 12
    assert cfg.b_thres == 25
    assert cfg.f_eps == 1e-3
    assert cfg.b_eps == 1e-3
    assert cfg.stop_mode == "rel"
    assert cfg.num_basis == 8
    assert cfg.coeff_bits == 8
    assert cfg.coeff_range == 2.0
    assert cfg.fd_eps == 1e-3
    assert cfg.history_size == 4
    assert cfg.anderson_m == 6
    assert cfg.anderson_lam == 1e-4
    assert cfg.jac_loss_vecs == 0

    layer = _AffineLayer(
        _contractive_matrix(3, 0.4, seed=1),
        torch.eye(3, dtype=torch.float64),
        torch.zeros(3, dtype=torch.float64),
    )
    sampler = _ScriptedSampler()
    deq = QDEQ(layer, sampler)
    assert deq.layer is layer
    assert deq.sampler is sampler
    assert deq.config == QDEQConfig()
    assert deq.last_jac_loss is None

    stats = deq.get_last_stats()
    assert not stats
    stats["mutated"] = 123.0
    assert not deq.get_last_stats()


@pytest.mark.parametrize("bad_mode", ["", "l2", "REL", "max"])
def test_qdeq_stop_mode_and_missing_sampler_validation(bad_mode: str) -> None:
    """Only 'rel' and 'abs' are valid stop modes, and default solve needs a sampler."""
    layer = _AffineLayer(
        torch.zeros(2, 2, dtype=torch.float64),
        torch.eye(2, dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="stop_mode"):
        QDEQ(layer, _ScriptedSampler(), QDEQConfig(stop_mode=bad_mode))

    for valid_mode in ("rel", "abs"):
        deq_ok = QDEQ(layer, None, QDEQConfig(stop_mode=valid_mode))
        assert deq_ok.config.stop_mode == valid_mode
        with pytest.raises(ValueError, match="requires a sampler"):
            deq_ok.solve_fixed_point(
                lambda z: z,
                torch.zeros(1, 2, dtype=torch.float64, device=CPU_DEVICE),
            )


def test_default_solve_and_reattach_contexts_are_noop_managers() -> None:
    """Default solve_context and reattach_context behave as no-op context managers."""
    layer = _AffineLayer(
        torch.zeros(2, 2, dtype=torch.float64),
        torch.eye(2, dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64),
    )
    deq = QDEQ(layer, _ScriptedSampler())
    executed: List[str] = []
    with deq.solve_context() as enter_solve:
        assert enter_solve is None
        executed.append("solve")
    with deq.reattach_context() as enter_reattach:
        assert enter_reattach is None
        executed.append("reattach")
    assert executed == ["solve", "reattach"]


def test_solve_fixed_point_ising_shape_normalization_and_exact_minimizer() -> None:
    """One Ising step normalizes the Ising matrix and picks the discrete QUBO optimum."""
    weight = torch.tensor([[0.3, -0.2], [0.1, 0.25]], dtype=torch.float64, device=CPU_DEVICE)
    bias = torch.tensor([0.7, -0.4], dtype=torch.float64, device=CPU_DEVICE)

    def fixed_map(z: torch.Tensor) -> torch.Tensor:
        return z @ weight.T + bias

    z0 = torch.tensor([[0.2, -0.5]], dtype=torch.float64, device=CPU_DEVICE)
    cfg = QDEQConfig(
        f_thres=1,
        f_eps=1e-12,
        stop_mode="abs",
        num_basis=2,
        coeff_bits=2,
        coeff_range=1.5,
        fd_eps=1e-3,
    )
    sampler = _ScriptedSampler(solutions=[_exhaustive_spin_rows(num_vars=4)])
    deq = QDEQ(nn.Identity(), sampler, cfg)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        z_next, stats = deq.solve_fixed_point(fixed_map, z0)

    assert sampler.call_count() == 1
    ising_mat = sampler.received_matrices[0]
    assert ising_mat.shape == (5, 5)
    assert np.all(np.isfinite(ising_mat))
    np.testing.assert_allclose(np.max(np.abs(ising_mat)), 1.0, rtol=0.0, atol=1e-12)

    # Independently reconstruct the exact same basis and discrete coefficient grid.
    residual = fixed_map(z0) - z0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        fallback_dir = torch.randint_like(residual, 0, 2) * 2 - 1
    dirs = torch.stack(
        [
            -residual / (residual.norm() + 1e-9),
            fallback_dir / (fallback_dir.norm() + 1e-9),
        ]
    )
    g_mat = torch.stack(
        [
            ((fixed_map(z0 + cfg.fd_eps * d) - (z0 + cfg.fd_eps * d) - residual) / cfg.fd_eps)
            .reshape(-1)
            .double()
            for d in dirs
        ]
    )
    hess = (g_mat @ g_mat.T).numpy()
    grad = (g_mat @ residual.reshape(-1).double()).numpy()

    scale = cfg.coeff_range * residual.norm().item() / math.sqrt(cfg.num_basis)
    levels = np.linspace(-scale, scale, 2**cfg.coeff_bits)
    best_obj = float("inf")
    best_coeff = None
    for a0, a1 in itertools.product(levels, repeat=2):
        cand = np.array([a0, a1], dtype=np.float64)
        obj = 0.5 * float(cand @ hess @ cand) + float(cand @ grad)
        if obj < best_obj:
            best_obj = obj
            best_coeff = cand
    assert best_coeff is not None
    expected_z1 = z0 + best_coeff[0] * dirs[0] + best_coeff[1] * dirs[1]
    expected_res = min(residual.norm().item(), (fixed_map(expected_z1) - expected_z1).norm().item())

    torch.testing.assert_close(z_next, expected_z1, rtol=1e-12, atol=1e-12)
    assert stats["nstep"] == 1
    assert stats["residual"] == pytest.approx(expected_res, rel=1e-12, abs=1e-12)


def test_solve_fixed_point_gauge_spin_flip_invariance_and_1d_spin_row() -> None:
    """Negating every spin row or returning a 1D spin vector yields identical updates."""
    weight = torch.tensor([[0.2, 0.1], [-0.15, 0.3]], dtype=torch.float64, device=CPU_DEVICE)
    bias = torch.tensor([0.5, -0.3], dtype=torch.float64, device=CPU_DEVICE)

    def fixed_map(z: torch.Tensor) -> torch.Tensor:
        return z @ weight.T + bias

    z0 = torch.zeros(1, 2, dtype=torch.float64, device=CPU_DEVICE)
    cfg = QDEQConfig(f_thres=1, f_eps=1e-12, num_basis=2, coeff_bits=2)

    all_rows = _exhaustive_spin_rows(num_vars=4, flip_gauge=False)
    flipped_rows = _exhaustive_spin_rows(num_vars=4, flip_gauge=True)
    row_1d = np.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)

    def _run_with(solution: np.ndarray) -> torch.Tensor:
        sampler = _ScriptedSampler(solutions=[solution])
        deq = QDEQ(nn.Identity(), sampler, cfg)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            z_out, _ = deq.solve_fixed_point(fixed_map, z0)
        return z_out

    z_normal = _run_with(all_rows)
    z_flipped = _run_with(flipped_rows)
    torch.testing.assert_close(z_flipped, z_normal, rtol=0.0, atol=0.0)

    z_1d = _run_with(row_1d)
    z_1d_flipped = _run_with(-row_1d)
    torch.testing.assert_close(z_1d_flipped, z_1d, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "bad_shape",
    [(0, 5), (2, 4), (2, 6)],
)
def test_solve_fixed_point_rejects_malformed_sampler_output_shapes(
    bad_shape: Tuple[int, int],
) -> None:
    """Empty or wrong-width spin arrays raise RuntimeError during coefficient decode."""
    cfg = QDEQConfig(f_thres=1, f_eps=1e-12, num_basis=2, coeff_bits=2)
    sampler = _ScriptedSampler(solutions=[np.ones(bad_shape, dtype=np.float64)])
    deq = QDEQ(nn.Identity(), sampler, cfg)
    z0 = torch.ones(1, 3, dtype=torch.float64, device=CPU_DEVICE)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        with pytest.raises(RuntimeError, match="spin rows of length 5"):
            deq.solve_fixed_point(lambda z: 0.5 * z + 1.0, z0)


def test_solve_fixed_point_wraps_sampler_in_kpp_caller_context_and_cleans_up_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sampler calls execute inside kpp_caller_context and exit cleanly on exceptions."""
    events: List[str] = []
    monkeypatch.setattr(qdeq_module, "kpp_caller_context", _make_context_spy(events))

    cfg = QDEQConfig(f_thres=1, f_eps=1e-12, num_basis=2, coeff_bits=2)
    z0 = torch.zeros(1, 2, dtype=torch.float64, device=CPU_DEVICE)

    ok_sampler = _ScriptedSampler(
        solutions=[np.ones((1, 5), dtype=np.float64)],
        on_solve=lambda: events.append("solve"),
    )
    deq_ok = QDEQ(nn.Identity(), ok_sampler, cfg)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        deq_ok.solve_fixed_point(lambda z: 0.5 * z + 1.0, z0)
    assert events == ["enter", "solve", "exit"]

    events.clear()
    err_sampler = _ScriptedSampler(
        error=RuntimeError("backend failure"),
        on_solve=lambda: events.append("solve"),
    )
    deq_err = QDEQ(nn.Identity(), err_sampler, cfg)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        with pytest.raises(RuntimeError, match="backend failure"):
            deq_err.solve_fixed_point(lambda z: 0.5 * z + 1.0, z0)
    assert events == ["enter", "solve", "exit"]


def test_solve_fixed_point_terminates_immediately_at_exact_fixed_point_and_zero_budget() -> None:
    """Exact initial fixed points and f_thres=0 never invoke the Ising sampler."""
    sampler = _ScriptedSampler()
    z0 = torch.tensor([[1.0, -2.0], [0.5, 0.25]], dtype=torch.float64, device=CPU_DEVICE)

    deq_exact = QDEQ(nn.Identity(), sampler, QDEQConfig(f_thres=10, f_eps=1e-6))
    z_out, stats = deq_exact.solve_fixed_point(lambda z: z, z0)
    assert sampler.call_count() == 0
    assert stats["nstep"] == 0
    assert stats["residual"] == 0.0
    assert stats["sampler_time"] == 0.0
    assert torch.equal(z_out, z0)

    def non_fixed(z: torch.Tensor) -> torch.Tensor:
        return 0.5 * z + 1.0

    r0 = non_fixed(z0) - z0
    expected_abs = r0.norm().item()
    expected_rel = expected_abs / (non_fixed(z0).norm().item() + 1e-9)

    for mode, expected_res in (("abs", expected_abs), ("rel", expected_rel)):
        zero_sampler = _ScriptedSampler()
        deq_zero = QDEQ(nn.Identity(), zero_sampler, QDEQConfig(f_thres=0, stop_mode=mode))
        z_zero, zero_stats = deq_zero.solve_fixed_point(non_fixed, z0)
        assert zero_sampler.call_count() == 0
        assert zero_stats["nstep"] == 0
        assert zero_stats["sampler_time"] == 0.0
        assert zero_stats["residual"] == pytest.approx(expected_res, rel=1e-12, abs=1e-12)
        assert torch.equal(z_zero, z0)


def test_solve_fixed_point_stop_mode_abs_vs_rel_distinction() -> None:
    """stop_mode='rel' and 'abs' evaluate different stopping quantities at step 0."""
    # f(z0) = 99, residual = -1 => abs ~ 2.83 > eps(0.1) > rel ~ 0.0101.
    def map_fn(z: torch.Tensor) -> torch.Tensor:
        return 0.95 * z + 4.0

    z0 = torch.full((2, 4), 100.0, dtype=torch.float64, device=CPU_DEVICE)

    rel_sampler = _ScriptedSampler()
    deq_rel = QDEQ(
        nn.Identity(),
        rel_sampler,
        QDEQConfig(f_thres=3, f_eps=0.1, stop_mode="rel", num_basis=2, coeff_bits=2),
    )
    _, rel_stats = deq_rel.solve_fixed_point(map_fn, z0)
    assert rel_sampler.call_count() == 0
    assert rel_stats["nstep"] == 0
    assert rel_stats["residual"] < 0.1

    abs_sampler = _ScriptedSampler(solutions=[np.ones((1, 5), dtype=np.float64)])
    deq_abs = QDEQ(
        nn.Identity(),
        abs_sampler,
        QDEQConfig(f_thres=1, f_eps=0.1, stop_mode="abs", num_basis=2, coeff_bits=2),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        _, abs_stats = deq_abs.solve_fixed_point(map_fn, z0)
    assert abs_sampler.call_count() == 1
    assert abs_stats["nstep"] == 1


def test_solve_fixed_point_retains_best_iterate_across_nonmonotone_steps() -> None:
    """If Ising updates increase residual, the solver returns the lowest-residual iterate."""
    def map_fn(z: torch.Tensor) -> torch.Tensor:
        return 0.5 * z + 1.0

    z0 = torch.zeros(2, 3, dtype=torch.float64, device=CPU_DEVICE)
    r0_norm = (map_fn(z0) - z0).norm().item()

    # num_basis=1 gives direction -r/||r|| (pointing away from fixed point z*=2).
    # Returning all +1 spins picks coeff=+scale, moving farther from z*=2.
    bad_step_spins = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
    sampler = _ScriptedSampler(solutions=[bad_step_spins, bad_step_spins])
    cfg = QDEQConfig(
        f_thres=2,
        f_eps=1e-12,
        stop_mode="abs",
        num_basis=1,
        coeff_bits=2,
        coeff_range=2.0,
    )
    deq = QDEQ(nn.Identity(), sampler, cfg)
    best_z, stats = deq.solve_fixed_point(map_fn, z0)

    assert sampler.call_count() == 2
    assert stats["nstep"] == 2
    assert stats["residual"] == pytest.approx(r0_norm, rel=1e-12, abs=1e-12)
    assert torch.equal(best_z, z0)


def test_solve_fixed_point_stops_cleanly_on_nonfinite_residual_and_fd_probe() -> None:
    """Non-finite residuals or finite-difference probes exit without calling the sampler."""
    z0 = torch.ones(2, 2, dtype=torch.float64, device=CPU_DEVICE)
    cfg = QDEQConfig(f_thres=4, f_eps=1e-6, num_basis=2, coeff_bits=2)

    nan_sampler = _ScriptedSampler()
    deq_nan = QDEQ(nn.Identity(), nan_sampler, cfg)
    z_nan, nan_stats = deq_nan.solve_fixed_point(
        lambda z: torch.full_like(z, float("nan")), z0
    )
    assert nan_sampler.call_count() == 0
    assert nan_stats["nstep"] == 0
    assert math.isinf(nan_stats["residual"])
    assert torch.equal(z_nan, z0)

    def probe_nan_map(z: torch.Tensor) -> torch.Tensor:
        if torch.equal(z, z0):
            return 0.5 * z + 1.0
        return torch.full_like(z, float("nan"))

    probe_sampler = _ScriptedSampler()
    deq_probe = QDEQ(nn.Identity(), probe_sampler, cfg)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        z_probe, probe_stats = deq_probe.solve_fixed_point(probe_nan_map, z0)
    expected_rel = (probe_nan_map(z0) - z0).norm().item() / (
        probe_nan_map(z0).norm().item() + 1e-9
    )
    assert probe_sampler.call_count() == 0
    assert probe_stats["nstep"] == 0
    assert probe_stats["residual"] == pytest.approx(expected_rel, rel=1e-12, abs=1e-12)
    assert torch.equal(z_probe, z0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_solve_fixed_point_preserves_multidim_shape_dtype_and_determinism(
    dtype: torch.dtype,
) -> None:
    """3D tensors preserve shape/dtype/CPU device and yield bit-identical seeded runs."""
    def map_fn(z: torch.Tensor) -> torch.Tensor:
        return 0.4 * z + 0.6

    z0 = torch.linspace(-1.0, 1.0, 12, dtype=dtype, device=CPU_DEVICE).view(2, 3, 2)
    cfg = QDEQConfig(f_thres=2, f_eps=1e-12, num_basis=4, coeff_bits=3)

    def _run_once() -> Tuple[torch.Tensor, List[np.ndarray]]:
        sampler = _LocalSearchSampler(restarts=3, seed=9)
        deq = QDEQ(nn.Identity(), sampler, cfg)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(99)
            z_star, _ = deq.solve_fixed_point(map_fn, z0)
        return z_star, sampler.received_matrices

    z_a, mats_a = _run_once()
    z_b, mats_b = _run_once()

    assert z_a.shape == (2, 3, 2)
    assert z_a.dtype == dtype
    assert z_a.device == CPU_DEVICE
    assert torch.equal(z_a, z_b)
    assert len(mats_a) == len(mats_b) == 2
    for mat_a, mat_b in zip(mats_a, mats_b):
        np.testing.assert_array_equal(mat_a, mat_b)


@pytest.mark.parametrize("stop_mode", ["rel", "abs"])
def test_backward_anderson_converges_on_multidim_batch_and_is_batch_independent(
    stop_mode: str,
) -> None:
    """Backward Anderson solves 3D batched systems accurately and per-sample."""
    weight = _contractive_matrix(dim=4, spectral_norm=0.5, seed=11)
    cfg = QDEQConfig(b_thres=60, b_eps=1e-11, stop_mode=stop_mode)

    x_batch = torch.randn(
        3, 2, 4, generator=torch.Generator(device=CPU_DEVICE).manual_seed(12), dtype=torch.float64
    ).requires_grad_(True)
    grad_weights = torch.linspace(
        -1.0, 1.0, 24, dtype=torch.float64, device=CPU_DEVICE
    ).view(3, 2, 4)

    deq_batch = _ExactLinearQDEQ(weight, cfg)
    out_batch = deq_batch(x_batch)
    (out_batch * grad_weights).sum().backward()
    assert x_batch.grad is not None
    batch_grad = x_batch.grad.detach().clone()

    eye = torch.eye(4, dtype=torch.float64, device=CPU_DEVICE)
    expected = torch.linalg.solve(eye - weight.T, grad_weights.reshape(-1, 4).T).T.view_as(
        grad_weights
    )
    torch.testing.assert_close(batch_grad, expected, rtol=1e-9, atol=1e-9)

    # Confirm per-sample Anderson independence against singleton batches.
    for idx in range(3):
        x_single = x_batch[idx : idx + 1].detach().clone().requires_grad_(True)
        deq_single = _ExactLinearQDEQ(weight, cfg)
        (deq_single(x_single) * grad_weights[idx : idx + 1]).sum().backward()
        assert x_single.grad is not None
        torch.testing.assert_close(x_single.grad[0], batch_grad[idx], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("anderson_m", [1, 2])
def test_backward_anderson_handles_small_m_ring_buffer_wraparound(
    anderson_m: int,
) -> None:
    """Small history sizes (including m=1 clamped to 2) wrap ring buffers cleanly."""
    weight = _contractive_matrix(dim=6, spectral_norm=0.75, seed=21)
    cfg = QDEQConfig(
        b_thres=50,
        b_eps=1e-10,
        anderson_m=anderson_m,
        anderson_lam=1e-6,
    )
    x = torch.randn(
        2, 6, generator=torch.Generator(device=CPU_DEVICE).manual_seed(22), dtype=torch.float64
    ).requires_grad_(True)
    probe = torch.linspace(-1.5, 1.5, 12, dtype=torch.float64, device=CPU_DEVICE).view(2, 6)

    deq = _ExactLinearQDEQ(weight, cfg)
    (deq(x) * probe).sum().backward()
    stats = deq.get_last_stats()

    eye = torch.eye(6, dtype=torch.float64, device=CPU_DEVICE)
    expected = torch.linalg.solve(eye - weight.T, probe.T).T
    assert x.grad is not None
    torch.testing.assert_close(x.grad, expected, rtol=1e-8, atol=1e-8)
    assert stats["backward_nstep"] >= 3
    assert stats["backward_residual"] < 1e-10


def test_implicit_backward_exact_analytic_input_and_parameter_gradients() -> None:
    """End-to-end Ising forward + Anderson backward matches Theorem 1 on all params."""
    weight_z = _contractive_matrix(dim=4, spectral_norm=0.5, seed=31)
    weight_x = torch.tensor(
        [
            [0.6, -0.2, 0.1, 0.3],
            [-0.4, 0.5, 0.2, -0.1],
            [0.2, 0.3, -0.7, 0.4],
            [0.1, -0.5, 0.3, 0.6],
        ],
        dtype=torch.float64,
        device=CPU_DEVICE,
    )
    bias = torch.tensor([0.2, -0.3, 0.4, -0.1], dtype=torch.float64, device=CPU_DEVICE)
    layer = _AffineLayer(weight_z, weight_x, bias)

    cfg = QDEQConfig(f_thres=45, f_eps=1e-9, b_thres=80, b_eps=1e-11)
    deq = QDEQ(layer, _LocalSearchSampler(restarts=4, seed=3), cfg)

    x = torch.randn(
        3, 4, generator=torch.Generator(device=CPU_DEVICE).manual_seed(32), dtype=torch.float64
    ).requires_grad_(True)
    downstream_w = torch.linspace(
        -0.8, 0.9, 12, dtype=torch.float64, device=CPU_DEVICE
    ).view(3, 4)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(33)
        out = deq(x)
    (out * downstream_w).sum().backward()

    z_star = layer.exact_fixed_point(x)
    torch.testing.assert_close(out.detach(), z_star, rtol=1e-6, atol=1e-6)

    eye = torch.eye(4, dtype=torch.float64, device=CPU_DEVICE)
    adjoint = torch.linalg.solve(eye - weight_z.T, downstream_w.T).T

    assert x.grad is not None
    assert layer.weight_z.grad is not None
    assert layer.weight_x.grad is not None
    assert layer.bias.grad is not None

    torch.testing.assert_close(x.grad, adjoint @ weight_x, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(layer.weight_z.grad, adjoint.T @ z_star, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(layer.weight_x.grad, adjoint.T @ x.detach(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(layer.bias.grad, adjoint.sum(dim=0), rtol=1e-6, atol=1e-6)


def test_implicit_backward_nonlinear_equilibrium_matches_unrolled_and_finite_diff() -> None:
    """Nonlinear contractive QDEQ gradients match unrolled autograd and finite differences."""
    weight_z = _contractive_matrix(dim=4, spectral_norm=0.6, seed=41)
    weight_x = _contractive_matrix(dim=4, spectral_norm=0.7, seed=42)
    bias = torch.tensor([0.15, -0.25, 0.3, -0.1], dtype=torch.float64, device=CPU_DEVICE)

    x_data = torch.randn(
        2, 4, generator=torch.Generator(device=CPU_DEVICE).manual_seed(43), dtype=torch.float64
    )
    coeff = torch.linspace(0.5, 1.2, 8, dtype=torch.float64, device=CPU_DEVICE).view(2, 4)

    layer_deq = _TanhContractionLayer(weight_z, weight_x, bias, scale=0.4)
    cfg = QDEQConfig(f_thres=45, f_eps=1e-9, b_thres=80, b_eps=1e-11)
    deq = QDEQ(layer_deq, _LocalSearchSampler(restarts=4, seed=4), cfg)
    x_deq = x_data.clone().requires_grad_(True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(44)
        out_deq = deq(x_deq)
    (out_deq * coeff).sum().backward()

    # Reference 1: 80-step unrolled fixed-point iteration with full autograd.
    layer_unroll = _TanhContractionLayer(weight_z, weight_x, bias, scale=0.4)
    x_unroll = x_data.clone().requires_grad_(True)
    z_unroll = torch.zeros_like(x_unroll)
    for _ in range(80):
        z_unroll = layer_unroll(z_unroll, x_unroll)
    (z_unroll * coeff).sum().backward()

    torch.testing.assert_close(out_deq.detach(), z_unroll.detach(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x_deq.grad, x_unroll.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        layer_deq.weight_z.grad, layer_unroll.weight_z.grad, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        layer_deq.weight_x.grad, layer_unroll.weight_x.grad, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(layer_deq.bias.grad, layer_unroll.bias.grad, rtol=1e-5, atol=1e-5)

    # Reference 2: central finite differences on equilibrium fixed point.
    def _solve_loss(x_in: torch.Tensor, b_in: torch.Tensor) -> float:
        with torch.no_grad():
            z_cur = torch.zeros_like(x_in)
            for _ in range(100):
                z_cur = 0.4 * torch.tanh(z_cur @ weight_z.T + x_in @ weight_x.T + b_in) + 0.1 * x_in
            return float((z_cur * coeff).sum().item())

    fd_eps = 1e-6
    fd_x_grad = torch.zeros_like(x_data)
    for row in range(x_data.shape[0]):
        for col in range(x_data.shape[1]):
            delta = torch.zeros_like(x_data)
            delta[row, col] = fd_eps
            fd_x_grad[row, col] = (
                _solve_loss(x_data + delta, bias) - _solve_loss(x_data - delta, bias)
            ) / (2.0 * fd_eps)

    fd_b_grad = torch.zeros_like(bias)
    for idx in range(bias.shape[0]):
        delta_b = torch.zeros_like(bias)
        delta_b[idx] = fd_eps
        fd_b_grad[idx] = (
            _solve_loss(x_data, bias + delta_b) - _solve_loss(x_data, bias - delta_b)
        ) / (2.0 * fd_eps)

    torch.testing.assert_close(x_deq.grad, fd_x_grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(layer_deq.bias.grad, fd_b_grad, rtol=1e-5, atol=1e-5)


def test_implicit_backward_handles_z_independent_layer_where_vjp_is_none() -> None:
    """When layer ignores z (J=0, vjp is None), backward returns exact direct gradients."""

    class _ZIndependentLayer(nn.Module):
        """Equilibrium layer ``x @ W_x^T + b`` independent of ``z``."""

        def __init__(self, weight_x: torch.Tensor, bias: torch.Tensor) -> None:
            super().__init__()
            self.weight_x = nn.Parameter(weight_x.clone())
            self.bias = nn.Parameter(bias.clone())

        def forward(self, _z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            """Return ``x @ W_x^T + b`` ignoring ``_z``."""
            return x @ self.weight_x.T + self.bias

    weight_x = torch.tensor(
        [[0.5, -0.3], [0.2, 0.8]], dtype=torch.float64, device=CPU_DEVICE
    )
    bias = torch.tensor([0.4, -0.6], dtype=torch.float64, device=CPU_DEVICE)
    layer = _ZIndependentLayer(weight_x, bias)
    cfg = QDEQConfig(f_thres=25, f_eps=1e-9, b_thres=15, b_eps=1e-10)
    deq = QDEQ(layer, _LocalSearchSampler(restarts=4, seed=5), cfg)

    x = torch.tensor(
        [[1.2, -0.4], [0.3, 0.9]], dtype=torch.float64, device=CPU_DEVICE, requires_grad=True
    )
    weights = torch.tensor([[1.0, -2.0], [0.5, 1.5]], dtype=torch.float64, device=CPU_DEVICE)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(55)
        out = deq(x)
    (out * weights).sum().backward()

    stats = deq.get_last_stats()
    torch.testing.assert_close(out.detach(), x.detach() @ weight_x.T + bias, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x.grad, weights @ weight_x, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(layer.weight_x.grad, weights.T @ x.detach(), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(layer.bias.grad, weights.sum(dim=0), rtol=1e-9, atol=1e-9)
    assert stats["backward_residual"] == pytest.approx(0.0, abs=1e-12)


def test_explicit_z0_is_detached_from_autograd_and_accelerates_convergence() -> None:
    """Supplying exact z0 skips Ising steps and never propagates gradients into z0."""
    weight_z = _contractive_matrix(dim=4, spectral_norm=0.5, seed=61)
    weight_x = torch.eye(4, dtype=torch.float64, device=CPU_DEVICE)
    bias = torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=torch.float64, device=CPU_DEVICE)
    layer = _AffineLayer(weight_z, weight_x, bias)
    sampler = _ScriptedSampler()
    deq = QDEQ(layer, sampler, QDEQConfig(f_thres=20, f_eps=1e-9, b_thres=60, b_eps=1e-11))

    x = torch.randn(
        2, 4, generator=torch.Generator(device=CPU_DEVICE).manual_seed(62), dtype=torch.float64
    ).requires_grad_(True)
    z0 = layer.exact_fixed_point(x).clone().requires_grad_(True)

    out = deq(x, z0=z0)
    stats_forward = deq.get_last_stats()
    assert sampler.call_count() == 0
    assert stats_forward["forward_nstep"] == 0
    assert stats_forward["forward_sampler_time"] == 0.0

    out.sum().backward()
    assert z0.grad is None
    eye = torch.eye(4, dtype=torch.float64, device=CPU_DEVICE)
    ones = torch.ones(4, 2, dtype=torch.float64, device=CPU_DEVICE)
    expected_x_grad = torch.linalg.solve(eye - weight_z.T, ones).T
    torch.testing.assert_close(x.grad, expected_x_grad, rtol=1e-8, atol=1e-8)


def test_jacobian_loss_matches_exact_seeded_hutchinson_value_and_gradient() -> None:
    """Seeded jacobian_loss matches manual Hutchinson probes and resets when disabled."""
    weight = torch.tensor(
        [[0.3, -0.5, 0.2], [0.4, 0.1, -0.6], [-0.2, 0.7, 0.25]],
        dtype=torch.float64,
        device=CPU_DEVICE,
        requires_grad=True,
    )
    z = torch.tensor(
        [[0.5, -1.0, 0.2], [1.1, 0.3, -0.7]],
        dtype=torch.float64,
        device=CPU_DEVICE,
        requires_grad=True,
    )
    new_z = z @ weight.T

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        actual_jac = QDEQ.jacobian_loss(new_z, z, vecs=3)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        probes = [torch.randn_like(z) for _ in range(3)]
    expected_jac = sum((probe @ weight).norm() ** 2 for probe in probes) / (3 * z.numel())

    torch.testing.assert_close(actual_jac, expected_jac, rtol=1e-12, atol=1e-12)
    actual_w_grad = torch.autograd.grad(actual_jac, weight)[0]
    expected_w_grad = torch.autograd.grad(expected_jac, weight)[0]
    torch.testing.assert_close(actual_w_grad, expected_w_grad, rtol=1e-12, atol=1e-12)

    # Confirm last_jac_loss lifecycle on QDEQ instances across train and eval/no_grad.
    lin_w = _contractive_matrix(dim=3, spectral_norm=0.4, seed=78)
    deq = _ExactLinearQDEQ(lin_w, QDEQConfig(jac_loss_vecs=2, b_thres=40, b_eps=1e-10))
    x = torch.ones(2, 3, dtype=torch.float64, device=CPU_DEVICE, requires_grad=True)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(79)
        deq(x)
    assert deq.last_jac_loss is not None
    assert deq.last_jac_loss.requires_grad

    deq.eval()
    with torch.no_grad():
        deq(x)
    assert deq.last_jac_loss is None

    deq.train()
    deq.config.jac_loss_vecs = 0
    deq(x)
    assert deq.last_jac_loss is None


def test_stats_lifecycle_and_context_cleanup_on_errors() -> None:
    """Stats reset between forward passes, and solve/reattach contexts exit on error."""
    weight = _contractive_matrix(dim=3, spectral_norm=0.5, seed=81)
    deq = _ExactLinearQDEQ(weight, QDEQConfig(b_thres=40, b_eps=1e-10))
    x = torch.ones(2, 3, dtype=torch.float64, device=CPU_DEVICE, requires_grad=True)

    out1 = deq(x)
    stats_after_fwd = deq.get_last_stats()
    assert set(stats_after_fwd) == {"forward_nstep", "forward_residual"}

    out1.sum().backward()
    stats_after_bwd = deq.get_last_stats()
    assert "backward_nstep" in stats_after_bwd
    assert "backward_residual" in stats_after_bwd

    _ = deq(x)
    stats_after_second_fwd = deq.get_last_stats()
    assert "backward_nstep" not in stats_after_second_fwd
    assert "backward_residual" not in stats_after_second_fwd

    events: List[str] = []

    class _FaultySolverQDEQ(QDEQ):
        """QDEQ subclass whose contexts record lifecycle even on failures."""

        def __init__(self, fail_in: str) -> None:
            class _MaybeFailLayer(nn.Module):
                """Simple linear layer that raises during reattach if configured."""

                def forward(self, z: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
                    """Raise on reattach failure or return a contraction."""
                    if fail_in == "reattach":
                        raise RuntimeError("reattach boom")
                    return 0.5 * z + x_in

            super().__init__(_MaybeFailLayer(), sampler=None)
            self._fail_in = fail_in

        def solve_context(self) -> AbstractContextManager:
            return _RecordingContext(events, "solve")

        def reattach_context(self) -> AbstractContextManager:
            return _RecordingContext(events, "reattach")

        def solve_fixed_point(
            self,
            func: Callable[[torch.Tensor], torch.Tensor],
            z0: torch.Tensor,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            if self._fail_in == "solve":
                raise RuntimeError("solve boom")
            return z0, {"nstep": 0.0, "residual": 0.0}

    with pytest.raises(RuntimeError, match="solve boom"):
        _FaultySolverQDEQ(fail_in="solve")(torch.ones(1, 2, dtype=torch.float64))
    assert events == ["solve:enter", "solve:exit"]

    events.clear()
    with pytest.raises(RuntimeError, match="reattach boom"):
        _FaultySolverQDEQ(fail_in="reattach")(torch.ones(1, 2, dtype=torch.float64))
    assert events == ["solve:enter", "solve:exit", "reattach:enter", "reattach:exit"]

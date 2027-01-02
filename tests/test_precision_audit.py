"""Unit tests for QUBO precision auditing and parallel-tempering offline sampling."""

import importlib.util
import pathlib

import numpy as np
import pytest

_MOD_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "src" / "kaiwu" / "torch_plugin" / "optimization" / "precision_audit.py"
)
_SPEC = importlib.util.spec_from_file_location("precision_audit", _MOD_PATH)
pa = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pa)


def _make_sparse_penalty_qubo(seed: int, n_spins: int = 10) -> np.ndarray:
    """Build a sparse heavy-penalty QUBO (6 large outlier cells out of 100)."""
    rng = np.random.default_rng(seed)
    q_matrix = np.triu(rng.uniform(-2.0, 2.0, (n_spins, n_spins)), 1)
    q_matrix = q_matrix + q_matrix.T + np.diag(rng.uniform(-1.0, 1.0, n_spins))
    penalty = float(rng.uniform(150.0, 300.0))
    for row_i, col_j in ((0, 1), (2, 3), (4, 5)):
        q_matrix[row_i, col_j] += penalty
        q_matrix[col_j, row_i] += penalty
    return q_matrix


def test_qubo_ising_energy_conservation():
    rng = np.random.default_rng(7)
    q_matrix = rng.normal(0, 1, (10, 10))
    j_matrix, h_vec, const = pa.qubo_to_ising_exact(q_matrix)
    assert np.allclose(j_matrix, j_matrix.T)
    assert np.allclose(np.diag(j_matrix), 0.0)
    for _ in range(32):
        x_vec = rng.integers(0, 2, 10).astype(float)
        assert abs(pa.qubo_energy(q_matrix, x_vec)
                   - (pa.ising_energy(j_matrix, h_vec, 2 * x_vec - 1) + const)) < 1e-11


def test_zero_qubo_maps_to_zero_ising():
    j_matrix, h_vec, const = pa.qubo_to_ising_exact(np.zeros((5, 5)))
    assert np.allclose(j_matrix, 0.0) and np.allclose(h_vec, 0.0) and const == 0.0


def test_uniform_quantization_zero_matrix_safe():
    j_matrix, h_vec, scale = pa.uniform_quantize_ising(np.zeros((3, 3)), np.zeros(3), bits=8)
    assert np.allclose(j_matrix, 0.0) and np.allclose(h_vec, 0.0) and scale > 0


def test_uniform_quantization_bounded_error():
    rng = np.random.default_rng(3)
    j_matrix = rng.normal(0, 1, (6, 6))
    j_matrix = 0.5 * (j_matrix + j_matrix.T)
    h_vec = rng.normal(0, 1, 6)
    jq, hq, scale = pa.uniform_quantize_ising(j_matrix, h_vec, bits=8)
    step = 1.0 / scale
    assert np.max(np.abs(jq - j_matrix)) <= 0.5 * step + 1e-12
    assert np.max(np.abs(hq - h_vec)) <= 0.5 * step + 1e-12


def test_adaptive_quantization_preserves_small_weights_scale():
    q_matrix = _make_sparse_penalty_qubo(101)
    j_u, h_u, _ = pa.uniform_quantize_ising(*pa.qubo_to_ising_exact(q_matrix)[:2], bits=8)
    j_a, h_a, _, _ = pa.adaptive_quantize_qubo_to_ising(q_matrix, bits=8)
    # Adaptive mapping compresses outlier couplers and reduces the max-abs scale peak.
    peak_u = max(float(np.max(np.abs(j_u))), float(np.max(np.abs(h_u))))
    peak_a = max(float(np.max(np.abs(j_a))), float(np.max(np.abs(h_a))))
    assert peak_a < peak_u
    # At least half of the integer steps go to the smaller Ising couplers rather than penalties.
    assert np.sum(np.abs(j_a) < 20) > np.sum(np.abs(j_u) < 20)
    assert np.allclose(j_a, j_a.T)


def test_adaptive_quantization_zero_input():
    j_matrix, h_vec, const, scale = pa.adaptive_quantize_qubo_to_ising(np.zeros((4, 4)))
    assert np.allclose(j_matrix, 0) and np.allclose(h_vec, 0) and const == 0 and scale == 1.0


def test_exact_ground_state_matches_bruteforce():
    rng = np.random.default_rng(9)
    j_matrix = rng.normal(0, 1, (7, 7))
    j_matrix = 0.5 * (j_matrix + j_matrix.T)
    h_vec = rng.normal(0, 1, 7)
    best_e, best_s = pa.exact_ground_state(j_matrix, h_vec)
    assert np.allclose(np.abs(best_s), 1.0)
    energies = [
        pa.ising_energy(j_matrix, h_vec, np.array(bits))
        for bits in np.ndindex(*([2] * 7))
    ] if False else []
    for k in range(128):
        s = 2 * ((k >> np.arange(7)) & 1).astype(float) - 1
        energies.append(pa.ising_energy(j_matrix, h_vec, s))
    assert abs(min(energies) - best_e) < 1e-12


def test_exact_ground_state_rejects_large_n():
    with pytest.raises(ValueError):
        pa.exact_ground_state(np.zeros((15, 15)), np.zeros(15))


def test_parallel_tempering_finds_exact_ground_state():
    q_matrix = _make_sparse_penalty_qubo(101)
    j_matrix, h_vec, _ = pa.qubo_to_ising_exact(q_matrix)
    true_e, _ = pa.exact_ground_state(j_matrix, h_vec)
    sampler = pa.ParallelTemperingIsingSampler(n_replicas=8, n_sweeps=200, seed=42)
    best_s, best_e = sampler.solve(j_matrix, h_vec)
    assert len(best_s) == len(h_vec)
    assert abs(best_e - true_e) < 1e-6


def test_parallel_tempering_deterministic():
    rng = np.random.default_rng(12)
    j_matrix = rng.normal(0, 1, (8, 8))
    j_matrix = 0.5 * (j_matrix + j_matrix.T)
    h_vec = rng.normal(0, 1, 8)
    a_s, a_e = pa.ParallelTemperingIsingSampler(seed=7).solve(j_matrix, h_vec)
    b_s, b_e = pa.ParallelTemperingIsingSampler(seed=7).solve(j_matrix, h_vec)
    assert np.array_equal(a_s, b_s) and a_e == b_e
    assert np.allclose(a_e, pa.ising_energy(j_matrix, h_vec, a_s))


def test_parallel_tempering_sample_alias():
    j_matrix = np.zeros((4, 4))
    h_vec = np.array([1.0, -2.0, 3.0, -4.0])
    s1, e1 = pa.ParallelTemperingIsingSampler(seed=1).sample(j_matrix, h_vec)
    s2, e2 = pa.ParallelTemperingIsingSampler(seed=1).solve(j_matrix, h_vec)
    assert np.array_equal(s1, s2) and e1 == e2


def test_cim_ground_state_hit_rate_improves_under_heavy_penalties():
    """Across 30 fixed heavy-penalty instances, adaptive quantization beats naive scaling."""
    n_cases = 30
    uniform_hits = adaptive_hits = 0
    for seed in range(100, 100 + n_cases):
        q_matrix = _make_sparse_penalty_qubo(seed)
        j_true, h_true, _ = pa.qubo_to_ising_exact(q_matrix)
        _, s_best = pa.exact_ground_state(j_true, h_true)
        true_e = pa.ising_energy(j_true, h_true, s_best)

        ju, hu, _ = pa.uniform_quantize_ising(j_true, h_true, bits=8)
        ja, ha, _, _ = pa.adaptive_quantize_qubo_to_ising(q_matrix, bits=8)
        # Exhaustive ground state of each quantized Ising Hamiltonian (n = 10).
        _, best_u_s = pa.exact_ground_state(ju, hu)
        _, best_a_s = pa.exact_ground_state(ja, ha)
        if abs(pa.ising_energy(j_true, h_true, best_u_s) - true_e) < 1e-6:
            uniform_hits += 1
        if abs(pa.ising_energy(j_true, h_true, best_a_s) - true_e) < 1e-6:
            adaptive_hits += 1
    assert adaptive_hits >= 27
    assert adaptive_hits - uniform_hits >= 12

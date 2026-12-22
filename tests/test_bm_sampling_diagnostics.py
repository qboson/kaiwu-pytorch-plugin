"""Tests for the exact-enumeration BM sampling diagnostics example."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = (
    ROOT / "example" / "bm_sampling_diagnostics" / "run_sampling_diagnostics.py"
)


@pytest.fixture(scope="module")
def diagnostics():
    spec = importlib.util.spec_from_file_location("bm_sampling_diagnostics_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_distribution_matches_kpp_hamiltonian(diagnostics):
    """KPP's forward energy must agree with the independent float64 enumeration."""
    model = diagnostics.build_toy_model()
    states, energies, probabilities = diagnostics.enumerate_exact(model)

    assert states.shape == (256, 8)
    assert probabilities.shape == energies.shape == (256,)
    assert probabilities.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(probabilities > 0)

    with torch.no_grad():
        kpp_energies = model(torch.from_numpy(states).float()).cpu().numpy()
    np.testing.assert_allclose(energies, kpp_energies, rtol=0, atol=2e-5)
    assert diagnostics.effective_beta(energies, float(probabilities @ energies)) == pytest.approx(
        1.0, abs=1e-8
    )


def test_energy_scale_multiplies_the_hamiltonian(diagnostics):
    """Scaling both parameter groups corresponds to inverse temperature."""
    base = diagnostics.build_toy_model()
    warm_base = diagnostics.build_toy_model()
    scaled = diagnostics.build_toy_model(energy_scale=1.5)
    assert torch.equal(base.quadratic_coef, warm_base.quadratic_coef)
    assert torch.equal(base.linear_bias, warm_base.linear_bias)

    states = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 1, 1, 0, 1, 0, 1]],
        dtype=torch.float32,
    )
    with torch.no_grad():
        energy = base(states)
        scaled_energy = scaled(states)
    torch.testing.assert_close(scaled_energy, 1.5 * energy, rtol=0, atol=2e-6)


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), 1e100])
def test_toy_model_rejects_scales_producing_nonfinite_parameters(diagnostics, scale):
    with pytest.raises(ValueError, match="finite"):
        diagnostics.build_toy_model(energy_scale=scale)


@pytest.mark.parametrize("scale", [float("nan"), float("inf")])
def test_scale_grid_is_validated_before_any_sa_solve(diagnostics, monkeypatch, scale):
    def unexpected_sampler(*args, **kwargs):
        pytest.fail("the whole scale grid must be validated before an SA solve")

    monkeypatch.setattr(diagnostics, "make_sa_sampler", unexpected_sampler)
    with pytest.raises(ValueError, match="finite"):
        diagnostics.run_diagnostics(energy_scales=[1.0, scale], solves=1, include_gibbs=False)


def test_distribution_metrics_on_uniform_exact_law(diagnostics):
    """With a perfect empirical law, coverage is one and TV/KL are zero."""
    probabilities = np.full(4, 0.25)
    energies = np.array([-1.0, -1.0, 1.0, 1.0])
    # Two copies of every state: q equals p, including the additive KL floor.
    samples = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [0, 0], [0, 1], [1, 0], [1, 1]],
        dtype=np.int64,
    )
    metrics = diagnostics.distribution_metrics(samples, energies, probabilities)
    assert metrics["n"] == 8
    assert metrics["unique"] == 4
    assert metrics["coverage"] == pytest.approx(1.0)
    assert metrics["tv"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["kl_p_q_smoothed"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["mean_energy"] == pytest.approx(0.0)
    assert metrics["energy_bias"] == pytest.approx(0.0)
    assert metrics["beta_eff"] == pytest.approx(0.0)


def test_distribution_metrics_retain_duplicates_and_expose_cold_bias(diagnostics):
    """Repeated ground-state outputs are counted as samples, not deduplicated."""
    model = diagnostics.build_toy_model()
    states, energies, probabilities = diagnostics.enumerate_exact(model)
    ground = int(np.argmin(energies))
    samples = np.repeat(states[ground][None, :], 10, axis=0)

    metrics = diagnostics.distribution_metrics(samples, energies, probabilities)
    assert metrics["n"] == 10
    assert metrics["unique"] == 1
    assert metrics["coverage"] == pytest.approx(probabilities[ground])
    assert metrics["tv"] == pytest.approx(1.0 - probabilities[ground])
    assert metrics["mean_energy"] == pytest.approx(energies[ground])
    assert metrics["energy_bias"] == pytest.approx(
        abs(energies[ground] - probabilities @ energies)
    )
    assert metrics["beta_eff"] == pytest.approx(diagnostics.MAX_BETA)


@pytest.mark.parametrize("width", [7, 9])
def test_distribution_metrics_require_the_exact_state_width(diagnostics, width):
    """Even in-range indices from an incorrectly sized bit row are invalid."""
    _, energies, probabilities = diagnostics.enumerate_exact(diagnostics.build_toy_model())
    with pytest.raises(ValueError):
        diagnostics.distribution_metrics(np.zeros((2, width)), energies, probabilities)


def test_gibbs_reference_is_reproducible_and_close_to_exact(diagnostics):
    """KPP's built-in Gibbs sampler is a license-free CPU reference path."""
    model = diagnostics.build_toy_model()
    _, energies, probabilities = diagnostics.enumerate_exact(model)

    first = diagnostics.gibbs_reference(
        model, seed=9000, num_samples=1024, num_steps=200
    )
    second = diagnostics.gibbs_reference(
        model, seed=9000, num_samples=1024, num_steps=200
    )
    np.testing.assert_array_equal(first, second)

    metrics = diagnostics.distribution_metrics(first, energies, probabilities)
    assert metrics["coverage"] > 0.90
    assert metrics["tv"] < 0.25
    assert metrics["energy_bias"] < 0.05
    assert abs(metrics["beta_eff"] - 1.0) < 0.08


def test_gibbs_reference_preserves_cpu_rng(diagnostics):
    model = diagnostics.build_toy_model()
    state = torch.random.get_rng_state()
    try:
        diagnostics.gibbs_reference(model, seed=2026, num_samples=8, num_steps=2)
        assert torch.equal(torch.random.get_rng_state(), state)
    finally:
        torch.random.set_rng_state(state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_gibbs_reference_preserves_cuda_rng(diagnostics):
    """A CPU-only experiment must not reseed an active CUDA generator."""
    model = diagnostics.build_toy_model()
    original_state = torch.cuda.get_rng_state()
    try:
        torch.cuda.manual_seed(31415)
        state = torch.cuda.get_rng_state()
        diagnostics.gibbs_reference(model, seed=2026, num_samples=8, num_steps=2)
        assert torch.equal(torch.cuda.get_rng_state(), state)
    finally:
        torch.cuda.set_rng_state(original_state)


def test_sample_adapter_decodes_gauge_spin_and_keeps_all_rows(diagnostics, monkeypatch):
    """Exercise KPP's public sample() path with a scripted non-license solver."""
    model = diagnostics.build_toy_model()
    bits = np.array([[1, 0, 1, 1, 0, 1, 0, 1], [1, 0, 1, 1, 0, 1, 0, 1]], dtype=np.float32)

    class ScriptedOptimizer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def solve(self, ising_matrix):
            assert ising_matrix.shape == (9, 9)
            spins = 2.0 * bits - 1.0
            gauge = np.ones((len(bits), 1), dtype=np.float32)
            return np.concatenate([spins, gauge], axis=1)

    monkeypatch.setattr(diagnostics, "SimulatedAnnealingOptimizer", ScriptedOptimizer)
    samples = diagnostics.draw_sa_samples(model, seed=123, solves=1, size_limit=2)
    np.testing.assert_array_equal(samples, bits.astype(np.int64))
    assert samples.shape == (2, 8)


def test_sa_adapter_rejects_nonbinary_decoded_samples(diagnostics, monkeypatch):
    """An invalid Ising spin decodes to 0.5 and must not be truncated to zero."""
    model = diagnostics.build_toy_model()

    class InvalidSpinOptimizer:
        def __init__(self, **kwargs):
            pass

        def solve(self, ising_matrix):
            spins = np.ones((1, ising_matrix.shape[0]))
            spins[0, 0] = 0.0
            return spins

    monkeypatch.setattr(diagnostics, "SimulatedAnnealingOptimizer", InvalidSpinOptimizer)
    with pytest.raises(ValueError, match="binary"):
        diagnostics.draw_sa_samples(model, seed=123, solves=1, size_limit=1)


@pytest.mark.parametrize("validation_seed", [1000, 1001])
def test_seed_blocks_must_not_overlap(diagnostics, monkeypatch, validation_seed):
    with pytest.raises(ValueError, match="overlap"):
        diagnostics._check_seed_blocks("calibration", [1000, 1001], 4)

    def unexpected_sampler(*args, **kwargs):
        pytest.fail("overlapping seed blocks must be rejected before an SA solve")

    monkeypatch.setattr(diagnostics, "make_sa_sampler", unexpected_sampler)
    with pytest.raises(ValueError, match="overlap"):
        diagnostics.run_diagnostics(
            calibration_seeds=[1000],
            validation_seeds=[validation_seed],
            solves=4,
            size_limit=1,
            include_gibbs=False,
            energy_scales=[1.0],
        )


def test_aggregate_runs_reports_mean_and_population_std(diagnostics):
    runs = [
        {"n": 2.0, "coverage": 0.5, "tv": 0.5, "kl_p_q_smoothed": 1.0,
         "mean_energy": 0.0, "energy_bias": 0.1, "beta_eff": 1.0, "unique": 1.0},
        {"n": 2.0, "coverage": 1.0, "tv": 0.0, "kl_p_q_smoothed": 0.0,
         "mean_energy": 2.0, "energy_bias": 0.3, "beta_eff": 3.0, "unique": 2.0},
    ]
    aggregate = diagnostics.aggregate_runs(runs)
    assert aggregate["coverage"]["mean"] == pytest.approx(0.75)
    assert aggregate["coverage"]["std"] == pytest.approx(0.25)
    assert aggregate["tv"]["mean"] == pytest.approx(0.25)
    assert aggregate["n"]["std"] == 0.0


def test_run_diagnostics_pipeline_with_scripted_sa(diagnostics, monkeypatch, capsys):
    """Exercise selection, validation, summary, and JSON serialization."""
    fixed_bits = np.array([1, 0, 0, 1, 0, 1, 1, 0], dtype=np.float32)

    class FixedStateOptimizer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def solve(self, ising_matrix):
            assert ising_matrix.shape == (9, 9)
            spins = 2.0 * fixed_bits - 1.0
            return np.concatenate([spins, [1.0]]).astype(np.float32)[None, :]

    monkeypatch.setattr(diagnostics, "SimulatedAnnealingOptimizer", FixedStateOptimizer)
    report = diagnostics.run_diagnostics(
        energy_scales=[1.0, 2.0],
        calibration_seeds=[1000, 2000],
        validation_seeds=[8000, 9000],
        solves=1,
        size_limit=1,
        include_gibbs=False,
    )
    assert report["selected_energy_scale"] in {1.0, 2.0}
    assert report["validation"]["unscaled_sa"]["aggregate"]["unique"]["mean"] == 1.0
    assert report["gibbs_reference"] is None
    assert report["validation"]["unscaled_sa"]["per_seed"][0]["n"] == 1.0
    json.dumps(report)
    diagnostics._print_summary(report)
    assert "Held-out validation" in capsys.readouterr().out

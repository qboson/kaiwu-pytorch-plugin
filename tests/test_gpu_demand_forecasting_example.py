"""Unit and integration-contract tests for the GPU demand forecasting example.

All inputs are small deterministic fixtures generated inside temporary
directories; external solvers (SA/CIM) are replaced by local test doubles and
never contact a real SDK, license server, or remote task service. The suite
covers configuration/data loading, DDA-H/Gray encoding and PMF helpers, QAC
calibration boundaries, KPP-derived CRBM math/training, Gibbs/SA sampling
paths, all four training/prediction backend combinations, CLI/error
handling, and public README/import hygiene.
"""

from __future__ import annotations

import ast
import csv
import dataclasses
from datetime import date, timedelta
import inspect
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ROOT = ROOT / "example" / "gpu_demand_forecasting"
if str(EXAMPLE_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_ROOT))

from kaiwu.torch_plugin import RestrictedBoltzmannMachine  # noqa: E402

try:  # Optional SDK surface used by the README CIM signature contract test.
    from kaiwu.cim import CIMOptimizer  # noqa: E402
except Exception:  # noqa: BLE001 - skip only the CIM signature test when absent
    CIMOptimizer = None

from gpu_forecasting import (  # noqa: E402
    config,
    data,
    forecasting,
    metrics,
    model as model_module,
    sampling,
    training,
    utils,
)
from gpu_forecasting.config import (  # noqa: E402
    BITS_PER_HORIZON,
    CALENDAR_FEATURES,
    DEFAULT_CONFIG,
    DEFAULT_SA_CALLS_PER_ORIGIN,
    FIXED_CENTER_RADIUS,
    GPU_ORDER,
    GPU_PROFILES,
    GPU_SOURCE_LABEL,
    HORIZONS,
    NEGATIVE_STATES,
    POSITIVE_STATES,
    SA_N_SPINS,
    STATES_PER_HORIZON,
    VISIBLE_DIM,
    ZERO_STATE,
    CalibrationConfig,
    Config,
    DataConfig,
    GibbsSamplingConfig,
    ModelConfig,
    SAConfig,
    SamplingConfig,
    TrainingConfig,
    condition_dim_for_window,
)
from gpu_forecasting.model import ConditionalRBM  # noqa: E402
import run_demo as run_demo_module  # noqa: E402
from run_demo import _build_config, build_parser, run_demo  # noqa: E402


# ---------------------------------------------------------------------------
# Small fixed fixture files and model fixtures (unit tests only)
# ---------------------------------------------------------------------------

_FIXTURE_HOURS = 80
_FIXTURE_PATTERN = (1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1)
_FIXTURE_DATA_CONFIG = DataConfig(
    bin_seconds=3600,
    calendar_anchor="2024-03-01 00:00:00",
    train_origins=(20, 35),
    validation_origins=(40, 50),
    qac_fit_origins=(40, 43),
    qac_embargo_origins=(44, 47),
    assessment_origins=(48, 50),
    test_origins=(55, 60),
)


def _write_fixture_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write a small deterministic input fixture for loader/regression tests.

    Creates an 80-hour job CSV with a repeating HP pattern across the six
    canonical GPU streams, one oversized Spot row (must be filtered out), one
    zero-GCU HP sentinel row at hour 80 (fixes the time axis at 80 full hours),
    a 10-day calendar covering 2024-03-01 onward, and a six-row node inventory
    whose labels exercise raw GPU label validation.

    Returns:
        tuple[Path, Path, Path]: Paths to the generated job CSV, calendar CSV,
        and optional node-info CSV.
    """
    jobs_path = tmp_path / "job_info_df.csv"
    calendar_path = tmp_path / "china_2024_calendar.csv"
    node_path = tmp_path / "node_info_df.csv"
    jobs = []
    for hour in range(_FIXTURE_HOURS):
        for gpu_index, gpu_name in enumerate(GPU_ORDER):
            if _FIXTURE_PATTERN[(hour + gpu_index) % len(_FIXTURE_PATTERN)]:
                jobs.append(
                    {
                        "job_name": f"hp-{hour}-{gpu_index}",
                        "organization": 1,
                        "gpu_model": GPU_PROFILES[gpu_name].raw_label,
                        "cpu_request": 1.0,
                        "gpu_request": 2000.0,
                        "worker_num": 1,
                        "submit_time": float(hour * 3600),
                        "duration": 3600.0,
                        "job_type": "HP",
                    }
                )
    # Spot row must be filtered out of target and condition features.
    jobs.append(
        {
            "job_name": "spot-ignored",
            "organization": 1,
            "gpu_model": "A10",
            "cpu_request": 1.0,
            "gpu_request": 100000.0,
            "worker_num": 1,
            "submit_time": 2 * 3600.0,
            "duration": 3600.0,
            "job_type": "Spot",
        }
    )
    # Inert zero-GCU row fixes the time axis at exactly 80 complete hours.
    jobs.append(
        {
            "job_name": "axis-sentinel",
            "organization": 1,
            "gpu_model": "A10",
            "cpu_request": 1.0,
            "gpu_request": 0.0,
            "worker_num": 1,
            "submit_time": float(_FIXTURE_HOURS * 3600),
            "duration": 1.0,
            "job_type": "HP",
        }
    )
    with open(jobs_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(jobs[0]))
        writer.writeheader()
        writer.writerows(jobs)
    start = date(2024, 3, 1)
    with open(calendar_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["date", "day_of_week", "is_workday", "is_holiday", "is_adjustment_workday"]
        )
        for offset in range(10):
            day = start + timedelta(days=offset)
            writer.writerow(
                [
                    day.isoformat(),
                    day.weekday(),
                    int(day.weekday() < 5),
                    0,
                    0,
                ]
            )
    with open(node_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gpu_model", "gpu_capacity_num", "cpu_num", "node_name"])
        for index, gpu_name in enumerate(GPU_ORDER):
            writer.writerow([GPU_PROFILES[gpu_name].raw_label, 8, 128, index])
    return jobs_path, calendar_path, node_path


def _fixture_config(
    *,
    gpu: str = "A100-P00",
    train_backend: str = "gibbs",
    predict_backend: str = "gibbs",
    sa_calls: int = 1,
    min_fit_pits: int = 4,
) -> Config:
    """Build a reduced one-epoch Configuration for a specific fixture test.

        Args:
            gpu (str): Canonical GPU profile name to select.
            train_backend (str): ``"gibbs"`` or ``"sa"`` training backend.
            predict_backend (str): ``"gibbs"`` or ``"sa"`` prediction backend.
            sa_calls (int): Explicit reduced SA calls per origin.
            min_fit_pits (int): Calibration minimum PIT count for fixture checks.

        Returns:
            Config: Configuration referencing ``_FIXTURE_DATA_CONFIG`` with small
            chain/batch/epoch budgets suitable for fast deterministic tests.
    """
    return Config(
        gpu=gpu,
        data=_FIXTURE_DATA_CONFIG,
        training=TrainingConfig(
            backend=train_backend,
            k=1,
            epochs=1,
            batch_size=2,
            learning_rate=0.05,
            seed=7,
        ),
        sampling=SamplingConfig(
            backend=predict_backend,
            seed=11,
            gibbs=GibbsSamplingConfig(
                n_chains=2,
                samples_per_chain=2,
                burn_in=1,
                thinning=1,
            ),
            sa=SAConfig(calls_per_origin=sa_calls),
        ),
        calibration=CalibrationConfig(min_fit_pits=min_fit_pits),
    )


def _make_arrays(seed: int, condition_dim: int = 5, scale: float = 0.15):
    """Generate deterministic CRBM parameter arrays for a test seed.

        Args:
            seed (int): NumPy random generator seed.
            condition_dim (int): Condition-vector dimension C.
            scale (float): Standard deviation for Gaussian parameter entries.

        Returns:
            dict: Arrays ``W`` [28,8], ``a`` [28], ``b`` [8], ``U`` [28,C], and
            ``V`` [8,C] matching the fixed visible/hidden geometry.
    """
    rng = np.random.default_rng(seed)
    return {
        "W": rng.normal(0.0, scale, size=(28, 8)),
        "a": rng.normal(0.0, scale, size=28),
        "b": rng.normal(0.0, scale, size=8),
        "U": rng.normal(0.0, scale, size=(28, condition_dim)),
        "V": rng.normal(0.0, scale, size=(8, condition_dim)),
    }


def _make_model(arrays: dict, dtype=torch.float64, condition_dim: int | None = None):
    """Construct a ConditionalRBM from generated parameter arrays.

        Args:
            arrays (dict): Mapping with ``W``, ``a``, ``b``, ``U``, and ``V``.
            dtype (torch.dtype): Parameter dtype (default float64 for exact tests).
            condition_dim (int | None): Optional condition width override.

        Returns:
            ConditionalRBM: CPU model whose parameters are copied from ``arrays``.
    """
    dim = arrays["U"].shape[1] if condition_dim is None else condition_dim
    return ConditionalRBM(
        28,
        8,
        dim,
        quadratic_coef=torch.tensor(arrays["W"], dtype=dtype),
        linear_bias=torch.tensor(
            np.concatenate([arrays["a"], arrays["b"]]), dtype=dtype
        ),
        visible_condition_coef=torch.tensor(arrays["U"], dtype=dtype),
        hidden_condition_coef=torch.tensor(arrays["V"], dtype=dtype),
        device=torch.device("cpu"),
    )


def _small_model():
    """Construct a tiny two-visible/two-hidden CRBM for exact enumeration tests.

        Returns:
            ConditionalRBM: Two-visible, two-hidden, one-condition float64 model on
            CPU with fixed hand-written parameters.
    """
    return ConditionalRBM(
        2,
        2,
        1,
        quadratic_coef=torch.tensor(
            [[0.25, -0.15], [-0.10, 0.20]], dtype=torch.float64
        ),
        linear_bias=torch.tensor([0.10, -0.05, 0.06, -0.08], dtype=torch.float64),
        visible_condition_coef=torch.tensor([[0.12], [-0.09]], dtype=torch.float64),
        hidden_condition_coef=torch.tensor([[-0.07], [0.11]], dtype=torch.float64),
        device=torch.device("cpu"),
    )


class FakeIsingSampler:
    """Minimal KPP sampler.solve(matrix) test double; never calls a real SDK."""

    def __init__(self, spins):
        """Store fixed spin rows and an empty matrix log.

            Args:
                spins (array-like): Raw spin rows returned by every ``solve`` call.
        """
        self.spins = np.asarray(spins)
        self.matrices = []

    def solve(self, matrix):
        """Record the received Ising matrix and return fixed spins.

            Args:
                matrix (np.ndarray): KPP Ising matrix passed by ``folded.sample``.

            Returns:
                np.ndarray: Spin rows supplied at construction.
        """
        self.matrices.append(np.asarray(matrix).copy())
        return self.spins


class FakeSDKSimulatedAnnealingSampler:
    """Fake official-sampler class recording constructor/solve arguments."""

    instances = []

    def __init__(self, **kwargs):
        """Store recorder state and register the instance for assertions.

            Args:
                **kwargs: Constructor keyword arguments passed by sample_sa_once.
        """
        self.init_kwargs = dict(kwargs)
        self.solve_calls = []
        FakeSDKSimulatedAnnealingSampler.instances.append(self)

    def solve(self, ising_matrix=None, negtail_flip=True, sort_solutions=False):
        """Record effective solve arguments and return deterministic 32x37 spins.

            The last spin column is fixed at +1 (auxiliary spin); the first 36 spins
            are drawn from the seed passed to the fake constructor. This double never
            instantiates or calls a real Kaiwu solver.
        """
        matrix_array = np.asarray(ising_matrix).copy()
        self.solve_calls.append(
            {
                "matrix": matrix_array,
                "matrix_dtype": str(matrix_array.dtype),
                "kwargs": {
                    "negtail_flip": bool(negtail_flip),
                    "sort_solutions": bool(sort_solutions),
                },
            }
        )
        seed = int(self.init_kwargs.get("rand_seed", 0))
        rng = np.random.default_rng(seed)
        n_spins = int(matrix_array.shape[0])
        bits = rng.integers(0, 2, size=(32, n_spins - 1))
        spins = np.column_stack([2.0 * bits - 1.0, np.ones(32)])
        return spins.astype(np.int64)


# ---------------------------------------------------------------------------
# Configuration and real-data loader
# ---------------------------------------------------------------------------


def test_config_profiles_geometry_frozen_defaults_and_validation():
    """Check fixed geometry, GPU profiles, reference defaults, and validation errors."""
    expected_windows = {
        "A10-P01": 24,
        "A100-P00": 12,
        "A800-P00": 12,
        "GPU1-P00": 12,
        "GPU2-P01": 24,
        "H800-P00": 12,
    }
    assert tuple(GPU_PROFILES) == GPU_ORDER
    for name, window in expected_windows.items():
        profile = GPU_PROFILES[name]
        assert profile.window == window
        assert profile.condition_dim == 18 * window + 11
        assert profile.raw_label in GPU_SOURCE_LABEL
        assert GPU_SOURCE_LABEL[profile.raw_label] == name
        assert GPU_SOURCE_LABEL[profile.short_label] == name
        if window == 24:
            assert profile.condition_dim == 443
        else:
            assert profile.condition_dim == 227
    assert GPU_PROFILES["A100-P00"].raw_label == "A100-SXM4-80GB"
    assert GPU_PROFILES["GPU1-P00"].raw_label == "GPU-series-1"
    cfg = DEFAULT_CONFIG
    assert cfg.gpu == "A100-P00"
    assert cfg.condition_dim == cfg.profile.condition_dim == 227
    assert condition_dim_for_window(12) == 227
    assert condition_dim_for_window(24) == 443
    assert (HORIZONS, BITS_PER_HORIZON, VISIBLE_DIM) == (4, 7, 28)
    assert STATES_PER_HORIZON == 128 and ZERO_STATE == 64
    assert (NEGATIVE_STATES, POSITIVE_STATES) == (64, 63)
    assert FIXED_CENTER_RADIUS == 16
    assert SA_N_SPINS == 37
    assert cfg.data.bin_seconds == 3600
    assert cfg.data.calendar_anchor == "2024-03-01 00:00:00"
    assert cfg.data.train_origins == (47, 3086)
    assert cfg.data.validation_origins == (3091, 3748)
    assert cfg.data.qac_fit_origins == (3091, 3417)
    assert cfg.data.qac_embargo_origins == (3418, 3421)
    assert cfg.data.assessment_origins == (3422, 3748)
    assert cfg.data.test_origins == (3753, 4412)
    # Independent training and prediction defaults equal the reference protocol.
    assert cfg.training == TrainingConfig()
    assert cfg.training.backend == "gibbs"
    assert (cfg.training.k, cfg.training.epochs, cfg.training.batch_size) == (5, 10, 32)
    assert cfg.training.learning_rate == 0.01
    assert cfg.training.seed == 42
    assert cfg.sampling.backend == "gibbs"
    assert cfg.sampling.seed == 42
    assert cfg.sampling.gibbs.n_chains == 32
    assert cfg.sampling.gibbs.samples_per_chain == 64
    assert cfg.sampling.gibbs.burn_in == 200
    assert cfg.sampling.gibbs.thinning == 10
    assert cfg.sampling.gibbs.total_samples == 2048
    assert cfg.sampling.sa.initial_temperature == 1.0
    assert cfg.sampling.sa.alpha == 0.5
    assert cfg.sampling.sa.cutoff_temperature == 0.50000000005
    assert cfg.sampling.sa.iterations_per_t == 256
    assert cfg.sampling.sa.size_limit == 32
    assert cfg.sampling.sa.process_num == 32
    assert cfg.sampling.sa.samples_per_call == 32
    assert cfg.sampling.sa.calls_per_origin == DEFAULT_SA_CALLS_PER_ORIGIN == 64
    assert cfg.sampling.sa.is_default_budget
    assert cfg.calibration.min_fit_pits == 1000
    assert cfg.calibration.shrinkage == 0.5
    assert len(cfg.calibration.nodes) == 11
    assert ModelConfig(hidden_dim=4, init_scale=0.05).visible_dim == 28
    with pytest.raises(ValueError):
        condition_dim_for_window(0)
    with pytest.raises(ValueError):
        ModelConfig(hidden_dim=0)
    with pytest.raises(ValueError):
        TrainingConfig(backend="exact")
    with pytest.raises(ValueError):
        TrainingConfig(k=0)
    with pytest.raises(ValueError):
        TrainingConfig(epochs=0)
    with pytest.raises(ValueError):
        TrainingConfig(batch_size=0)
    with pytest.raises(ValueError):
        TrainingConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        TrainingConfig(seed=-1)
    with pytest.raises(ValueError):
        GibbsSamplingConfig(n_chains=0)
    with pytest.raises(ValueError):
        GibbsSamplingConfig(samples_per_chain=0)
    with pytest.raises(ValueError):
        GibbsSamplingConfig(burn_in=-1)
    with pytest.raises(ValueError):
        GibbsSamplingConfig(thinning=0)
    with pytest.raises(ValueError):
        SamplingConfig(backend="exact")
    with pytest.raises(ValueError):
        SAConfig(initial_temperature=2.0)
    with pytest.raises(ValueError):
        SAConfig(alpha=0.8)
    with pytest.raises(ValueError):
        SAConfig(samples_per_call=16)
    with pytest.raises(ValueError):
        SAConfig(process_num=1)
    with pytest.raises(ValueError):
        SAConfig(calls_per_origin=0)
    with pytest.raises(ValueError):
        CalibrationConfig(min_fit_pits=0)
    with pytest.raises(ValueError):
        CalibrationConfig(shrinkage=1.5)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg, gpu="UNKNOWN")


def test_real_data_loader_fixture_curves_features_and_optional_node_info(tmp_path):
    """Verify fixture CSV parsing, HP filtering, hourly curves, calendar, and node summary."""
    jobs_path, calendar_path, node_path = _write_fixture_files(tmp_path)
    hourly = data.load_hourly_data(
        jobs_path, calendar_path, node_info_csv=node_path
    )
    assert hourly.target.shape == (_FIXTURE_HOURS, 6)
    assert hourly.submitted_gcu.shape == hourly.target.shape
    assert hourly.submitted_count.shape == hourly.target.shape
    assert hourly.active_gcu.shape == hourly.target.shape
    assert hourly.calendar.shape == (_FIXTURE_HOURS, CALENDAR_FEATURES)
    for array in (
        hourly.target,
        hourly.submitted_gcu,
        hourly.submitted_count,
        hourly.active_gcu,
        hourly.calendar,
    ):
        assert np.all(np.isfinite(array))
    for array in (
        hourly.target,
        hourly.submitted_gcu,
        hourly.submitted_count,
        hourly.active_gcu,
    ):
        assert np.all(array >= 0.0)
    assert all(np.any(hourly.target[:, gi] > 0.0) for gi in range(6))
    # Raw job labels map to the six canonical streams; Spot is filtered out.
    expected_target = np.array(
        [
            [
                2000.0
                * _FIXTURE_PATTERN[(hour + gpu_index) % len(_FIXTURE_PATTERN)]
                for gpu_index in range(6)
            ]
            for hour in range(_FIXTURE_HOURS)
        ]
    )
    np.testing.assert_allclose(hourly.target, expected_target)
    np.testing.assert_allclose(hourly.submitted_gcu, expected_target)
    np.testing.assert_allclose(hourly.submitted_count, expected_target / 2000.0)
    expected_active = np.vstack([expected_target[1:], np.zeros((1, 6))])
    np.testing.assert_allclose(hourly.active_gcu, expected_active)
    # Spot huge job at hour 2 must not enter A10 target/sg/sc active curve.
    assert hourly.target[2, 0] == pytest.approx(0.0)
    assert hourly.submitted_count[2, 0] == pytest.approx(0.0)
    assert hourly.calendar.shape[1] == 5
    expected_workday = np.array([1] * 23 + [0] * 48 + [1] * 9, dtype=float)
    np.testing.assert_allclose(hourly.calendar[:, 4], expected_workday)
    assert hourly.source["n_hours"] == _FIXTURE_HOURS
    assert hourly.source["n_hp_jobs"] == int(expected_target.astype(bool).sum()) + 1
    assert hourly.source["node_info"]["rows"] == 6
    assert set(hourly.source["node_info"]["gpu_models"]) == {
        profile.raw_label for profile in GPU_PROFILES.values()
    }


def test_build_target_curve_peak_carry_in_hp_filter_and_label_validation():
    """Verify peak/carry-in computation, HP filtering, label mapping, and input errors."""
    def job(gpu_model, gpu_request=1, worker_num=1, submit_time=0.0, duration=3600.0, job_type="HP"):
        return {
            "job_type": job_type,
            "gpu_model": gpu_model,
            "gpu_request": gpu_request,
            "worker_num": worker_num,
            "submit_time": submit_time,
            "duration": duration,
        }

    jobs = [
        job("A10", gpu_request=2, duration=7200.0),
        job("A10", gpu_request=10, submit_time=1800.0, duration=1800.0),
        job("A100-SXM4-80GB", gpu_request=3, worker_num=2, duration=3600.0),
        job("A100", gpu_request=2, duration=7200.0),
        job("A800-SXM4-80GB", gpu_request=100, duration=7200.0, job_type="Spot"),
        job("GPU-series-1", gpu_request=4, duration=3600.0),
        job("GPU1", gpu_request=5, submit_time=3600.0, duration=3600.0),
        job("H800", gpu_request=7, submit_time=7200.0, duration=1.0),
    ]
    y, n_hours = data.build_target_curve(jobs, bin_seconds=3600)
    assert (y.shape, n_hours) == ((2, 6), 2)
    assert y[0, 0] == pytest.approx(12.0)
    assert y[1, 0] == pytest.approx(2.0)
    assert y[0, 1] == pytest.approx(8.0)  # mixed raw + short aliases combine
    assert y[0, 2] == pytest.approx(0.0)  # Spot excluded
    assert y[0, 3] == pytest.approx(4.0)
    assert y[1, 3] == pytest.approx(5.0)
    assert np.all(y[0, 5] == 0.0) and np.all(y[1, 5] == 0.0)
    with pytest.raises(data.DataError, match="Unsupported gpu_model"):
        data.build_target_curve([job("A100-UNKNOWN", gpu_request=0)])
    with pytest.raises(data.DataError, match="missing gpu_model"):
        data.build_target_curve([job(None, gpu_request=0)])
    with pytest.raises(data.DataError, match="no HP jobs"):
        data.build_target_curve([job("A10", gpu_request=1, job_type="Spot")])
    with pytest.raises(data.DataError, match="missing columns"):
        data.build_target_curve([{"job_type": "HP"}])


def test_data_errors_are_explicit_for_missing_files_and_unknown_labels(tmp_path):
    """Check explicit DataError messages for missing paths and invalid labels/values."""
    jobs_path, calendar_path, _ = _write_fixture_files(tmp_path)
    missing_jobs = tmp_path / "missing_jobs.csv"
    with pytest.raises(data.DataError, match="Raw job CSV not found"):
        data.load_hourly_data(missing_jobs, calendar_path)
    with pytest.raises(data.DataError, match="Calendar CSV not found"):
        data.load_hourly_data(jobs_path, tmp_path / "missing_calendar.csv")
    bad_jobs = tmp_path / "bad_jobs.csv"
    with open(bad_jobs, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "job_name",
                "organization",
                "gpu_model",
                "cpu_request",
                "gpu_request",
                "worker_num",
                "submit_time",
                "duration",
                "job_type",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "job_name": "bad",
                "organization": 1,
                "gpu_model": "A100-UNKNOWN",
                "cpu_request": 1,
                "gpu_request": 1,
                "worker_num": 1,
                "submit_time": 0,
                "duration": 3600,
                "job_type": "HP",
            }
        )
    with pytest.raises(data.DataError, match="Unsupported gpu_model"):
        data.load_hourly_data(bad_jobs, calendar_path)
    with pytest.raises(data.DataError, match="empty gpu_model"):
        data.build_target_curve(
            [
                {
                    "job_type": "HP",
                    "gpu_model": "   ",
                    "gpu_request": 1,
                    "worker_num": 1,
                    "submit_time": 0,
                    "duration": 3600,
                }
            ]
        )


def test_condition_and_preprocessor_train_only_standardization():
    """Check Condition-R1 ordering, shapes, standardization, and non-finite errors."""
    rng = np.random.default_rng(5)
    n_hours, window = 30, 2
    target = rng.uniform(0.0, 1000.0, size=(n_hours, 6))
    sg = rng.uniform(0.0, 2000.0, size=(n_hours, 6))
    sc = rng.uniform(0.0, 100.0, size=(n_hours, 6))
    active = rng.uniform(0.0, 800.0, size=(n_hours, 6))
    calendar = rng.uniform(-1.0, 1.0, size=(n_hours, 5))
    condition = data.build_condition(5, target, sg, sc, active, calendar, window)
    assert condition.shape == (18 * window + 11,)
    assert np.array_equal(condition[: 6 * window], sg[4:6].ravel())
    assert np.array_equal(condition[6 * window : 12 * window], sc[4:6].ravel())
    assert np.array_equal(condition[12 * window : 18 * window], target[4:6].ravel())
    assert np.array_equal(condition[-11:-5], active[5])
    assert np.array_equal(condition[-5:], calendar[5])
    with pytest.raises(data.DataError):
        data.build_condition(0, target, sg, sc, active, calendar, window)
    with pytest.raises(data.DataError):
        data.build_condition(5, target[:-1], sg, sc, active, calendar, window)
    train_raw = np.stack(
        [data.build_condition(h, target, sg, sc, active, calendar, window) for h in range(3, 12)]
    )
    prep = data.ConditionPreprocessor(window).fit(train_raw)
    transformed = prep.transform(train_raw)
    assert transformed.shape == train_raw.shape
    assert np.allclose(transformed[:, -5:], train_raw[:, -5:])
    single = prep.transform(train_raw[0])
    assert single.shape == (prep.condition_dim,)
    np.testing.assert_allclose(single, transformed[0], atol=1e-12, rtol=0)
    # Changing later data must not change fitted scaler moments.
    saved = prep.window_means.copy()
    later = rng.uniform(0.0, 5000.0, size=train_raw.shape)
    assert not np.allclose(prep.transform(later), transformed)
    np.testing.assert_array_equal(prep.window_means, saved)
    with pytest.raises(data.DataError, match="must be fitted"):
        data.ConditionPreprocessor(window).transform(train_raw[0])
    with pytest.raises(data.DataError):
        prep.transform(np.zeros(prep.condition_dim - 1))
    bad = train_raw[0].copy()
    bad[0] = np.nan
    with pytest.raises(data.DataError, match="non-finite"):
        prep.transform(bad)


def test_prepare_real_data_anchors_splits_fit_and_explicit_limits(tmp_path):
    """Check raw anchors, split ranges, train-fitted scaler/codec, and deterministic limits."""
    jobs_path, calendar_path, _ = _write_fixture_files(tmp_path)
    hourly = data.load_hourly_data(jobs_path, calendar_path)
    cfg = _fixture_config()
    prepared = data.prepare_real_data(hourly, cfg)
    assert prepared.profile.name == "A100-P00"
    assert prepared.train.origins.size == 16
    assert prepared.validation.origins.size == 11
    assert prepared.qac_fit.origins.size == 4
    assert prepared.assessment.origins.size == 3
    assert prepared.test.origins.size == 6
    gpu_index = GPU_ORDER.index("A100-P00")
    for bundle in (
        prepared.train,
        prepared.validation,
        prepared.qac_fit,
        prepared.assessment,
        prepared.test,
    ):
        assert bundle.conditions.dtype == np.float32
        assert bundle.conditions.shape[1] == cfg.condition_dim
        assert bundle.bits.shape == (bundle.origins.size, 28)
        np.testing.assert_array_equal(bundle.anchors, hourly.target[bundle.origins, gpu_index])
        expected_targets = hourly.target[
            bundle.origins[:, None] + np.arange(1, HORIZONS + 1)[None, :], gpu_index
        ]
        np.testing.assert_array_equal(bundle.targets, expected_targets)
        assert bundle.identity["anchor_rule"] == "RAW_TARGET_DEMAND_ALL_SPLITS"
    # Train raw conditions and full-Train scaler match an independent refit.
    full_train_origins = np.arange(20, 36)
    raw_train = np.stack(
        [
            data.build_series_condition(hourly, int(origin), prepared.profile.window)
            for origin in full_train_origins
        ]
    )
    refit = data.ConditionPreprocessor(prepared.profile.window).fit(raw_train)
    np.testing.assert_allclose(prepared.preprocessor.window_means, refit.window_means)
    np.testing.assert_allclose(prepared.preprocessor.target_stds, refit.target_stds)
    assert prepared.codec.centres.shape == (4, 128)
    np.testing.assert_array_equal(
        prepared.codec.centres[:, ZERO_STATE], np.zeros(4, dtype=np.int64)
    )
    # Explicit limits only subsample selected origins; fit/codec remain full Train.
    limited = data.prepare_real_data(
        hourly,
        cfg,
        train_limit=4,
        validation_limit=3,
        qac_fit_limit=2,
        assessment_limit=2,
        test_limit=1,
    )
    assert limited.train.origins.size == 4
    assert limited.validation.origins.size == 3
    assert limited.qac_fit.origins.size == 2
    assert limited.assessment.origins.size == 2
    assert limited.test.origins.size == 1
    np.testing.assert_array_equal(limited.codec.centres, prepared.codec.centres)
    np.testing.assert_allclose(limited.preprocessor.window_means, prepared.preprocessor.window_means)
    assert limited.identity["preprocessor_fit_count"] == 16
    assert limited.identity["codec_fit_count"] == 16
    assert limited.identity["selected_counts"]["train"] == 4
    with pytest.raises(data.DataError, match="exceeds data length"):
        data.prepare_real_data(
            data.HourlyData(
                target=hourly.target[:50],
                submitted_gcu=hourly.submitted_gcu[:50],
                submitted_count=hourly.submitted_count[:50],
                active_gcu=hourly.active_gcu[:50],
                calendar=hourly.calendar[:50],
                source=hourly.source,
            ),
            cfg,
        )


def test_validate_node_info_optional_file(tmp_path):
    """Check optional node-info validation summary and malformed-file errors."""
    jobs_path, calendar_path, node_path = _write_fixture_files(tmp_path)
    summary = data.validate_node_info(node_path)
    assert summary["rows"] == 6
    assert summary["gpu_models"]
    with pytest.raises(data.DataError, match="Node-info CSV not found"):
        data.validate_node_info(tmp_path / "missing.csv")
    bad = tmp_path / "bad_node.csv"
    bad.write_text("gpu_model,node_name\nUNKNOWN,0\n", encoding="utf-8")
    with pytest.raises(data.DataError, match="missing columns"):
        data.validate_node_info(bad)


# ---------------------------------------------------------------------------
# Utils: DDA-H/Gray, PMF helpers, QAC
# ---------------------------------------------------------------------------


def test_qac_fit_assessment_isolation_validation_and_target_hour_sets(tmp_path):
    """Check QAC Fit/Assessment target-hour isolation and bounded QAC API execution."""
    def data_config(**overrides):
        values = {
            "train_origins": (20, 35),
            "validation_origins": (40, 50),
            "qac_fit_origins": (40, 43),
            "qac_embargo_origins": (44, 47),
            "assessment_origins": (48, 50),
            "test_origins": (55, 60),
        }
        values.update(overrides)
        return DataConfig(**values)

    def target_hours(origin_range):
        start, end = origin_range
        return {origin + horizon for origin in range(start, end + 1) for horizon in range(1, HORIZONS + 1)}

    # 1. An overlapping QAC Fit/Assessment split must be rejected at construction.
    with pytest.raises(ValueError, match="assessment_start > fit_end"):
        DataConfig(
            train_origins=(47, 3086),
            validation_origins=(3091, 3748),
            qac_fit_origins=(3091, 3419),
            qac_embargo_origins=(3420, 3420),
            assessment_origins=(3421, 3748),
            test_origins=(3753, 4412),
        )
    # The old invalid configuration did overlap at target hours 3422 and 3423.
    assert target_hours((3091, 3419)) & target_hours((3421, 3748)) == {3422, 3423}

    # 2. One-origin-short isolation (assessment_start == fit_end + HORIZONS) fails.
    with pytest.raises(ValueError, match="assessment_start > fit_end"):
        data_config(qac_fit_origins=(40, 43), qac_embargo_origins=(44, 44), assessment_origins=(47, 50))
    with pytest.raises(ValueError, match="assessment_start > fit_end"):
        DataConfig(
            train_origins=(47, 3086),
            validation_origins=(3091, 3748),
            qac_fit_origins=(3091, 3419),
            qac_embargo_origins=(3420, 3420),
            assessment_origins=(3423, 3748),
            test_origins=(3753, 4412),
        )

    # 3. Minimum legal isolation passes and target hours are disjoint.
    minimum = data_config()
    assert minimum.assessment_origins[0] == minimum.qac_fit_origins[1] + HORIZONS + 1
    assert target_hours(minimum.qac_fit_origins).isdisjoint(target_hours(minimum.assessment_origins))

    # 4. Longer legal isolation also passes.
    longer = data_config(qac_embargo_origins=(44, 49), assessment_origins=(50, 50))
    assert target_hours(longer.qac_fit_origins).isdisjoint(target_hours(longer.assessment_origins))
    assert target_hours((20, 35)).isdisjoint(target_hours(longer.validation_origins))
    assert target_hours(longer.validation_origins).isdisjoint(target_hours(longer.test_origins))

    # 5. Default partition remains unchanged and valid.
    default = DEFAULT_CONFIG.data
    assert default.qac_fit_origins == (3091, 3417)
    assert default.qac_embargo_origins == (3418, 3421)
    assert default.assessment_origins == (3422, 3748)
    assert default.assessment_origins[0] > default.qac_fit_origins[1] + HORIZONS
    fit_targets = target_hours(default.qac_fit_origins)
    assessment_targets = target_hours(default.assessment_origins)
    assert (min(fit_targets), max(fit_targets)) == (3092, 3421)
    assert (min(assessment_targets), max(assessment_targets)) == (3423, 3752)
    assert fit_targets.isdisjoint(assessment_targets)
    # 6. Independent target-hour sets for all valid configs never overlap.
    for cfg in (minimum, longer):
        assert target_hours(cfg.qac_fit_origins).isdisjoint(target_hours(cfg.assessment_origins))

    # 7. Reduced legal QAC API flow executes before/with real prepared data.
    jobs_path, calendar_path, _ = _write_fixture_files(tmp_path)
    result = run_demo(
        _fixture_config(min_fit_pits=4),
        jobs_csv=jobs_path,
        calendar_csv=calendar_path,
        max_updates=1,
        train_limit=4,
        qac_fit_limit=4,
        assessment_limit=2,
        test_limit=1,
        calibrate=True,
        verbose=False,
    )
    assert result["calibration"] is not None
    assert result["calibration"]["fitted_map"]["algorithm_id"] == "QAC_V1"
    assert result["calibration"]["fitted_map"]["n_fit_pits"] == 4 * HORIZONS
    assert result["calibration"]["assessment_origins"] == 2
    assert result["split_sizes"]["assessment"] == 2
    assert result["configured_split_sizes"]["assessment"] == 3
    # Invalid overlapping configuration is rejected before files are read.
    with pytest.raises(ValueError, match="assessment_start > fit_end"):
        run_demo(
            Config(
                data=DataConfig(
                    train_origins=(20, 35),
                    validation_origins=(40, 50),
                    qac_fit_origins=(40, 43),
                    qac_embargo_origins=(44, 44),
                    assessment_origins=(47, 50),
                    test_origins=(55, 60),
                )
            ),
            jobs_csv=tmp_path / "missing.csv",
            calendar_csv=tmp_path / "missing.csv",
            verbose=False,
        )


def test_ddah_minimum_support_boundary_and_rejection():
    """Check minimum DDA-H support [-64,63], full grid output, and narrow-support errors."""
    assert (utils.NEGATIVE_SLOTS, utils.POSITIVE_SLOTS) == (47, 46)
    assert (utils.MIN_NEGATIVE_ENDPOINT, utils.MAX_POSITIVE_ENDPOINT) == (-64, 63)
    # Exactly 47/46 tail slots exist for [-64, 63], yielding the full integer grid.
    residuals = np.zeros((8, HORIZONS), dtype=np.float64)
    residuals[0] = [-64.0, -64.0, -64.0, -64.0]
    residuals[1] = [63.0, 63.0, 63.0, 63.0]
    residuals[2] = [-1.0, 0.0, 1.0, -0.5]
    codec = utils.construct_ddah(residuals)
    assert codec.centres.shape == (HORIZONS, STATES_PER_HORIZON)
    for horizon in range(HORIZONS):
        np.testing.assert_array_equal(codec.centres[horizon], np.arange(-64, 64))
        assert codec.centres[horizon, ZERO_STATE] == 0
        assert np.all(np.diff(codec.centres[horizon]) > 0)
    codes = np.array([[0, 63, 64, 127]], dtype=np.int64)
    np.testing.assert_array_equal(
        utils.gray_bits_to_codes(utils.codes_to_gray_bits(codes)), codes
    )
    assert codec.decode_codes(codes).tolist() == [[-64.0, -1.0, 0.0, 63.0]]
    # Narrower supports no longer provide enough candidate tail slots.
    for negative, positive in ((-63, 63), (-64, 62)):
        bad = residuals.copy()
        bad[:, 0] = np.clip(bad[:, 0], float(negative), float(positive))
        bad[0, 0] = float(negative)
        bad[1, 0] = float(positive)
        with pytest.raises(utils.EncodingError) as excinfo:
            utils.construct_ddah(bad)
        message = str(excinfo.value)
        assert "[-64, 63]" in message
        assert f"got [{negative}, {positive}]" in message


def test_gray_mapping_and_ddah_codec_roundtrip():
    """Check Gray/Gray-inverse, bit validation, DDA-H encoding, and decode round trips."""
    assert utils.gray_inverse_xor(utils.physical_to_gray_table()).tolist() == list(
        range(128)
    )
    codes = np.array([[0, 63, 64, 65], [127, 1, 126, 64]], dtype=np.int64)
    assert utils.gray_to_physical(utils.physical_to_gray(codes)).tolist() == codes.tolist()
    bits = utils.codes_to_gray_bits(codes)
    np.testing.assert_array_equal(utils.gray_bits_to_codes(bits), codes)
    # Valid numeric binary variants keep working.
    for variant in (
        bits.astype(np.int64),
        bits.astype(bool),
        bits.astype(np.float64),
        bits.astype(np.float32),
    ):
        np.testing.assert_array_equal(utils.gray_bits_to_codes(variant), codes)
    # Invalid values are rejected before integer conversion.
    for bad_value in (0.5, 2.0, -1.0, 0.25, float("nan"), float("inf")):
        bad = bits.astype(np.float64).copy()
        bad[0, 0] = bad_value
        with pytest.raises(utils.EncodingError):
            utils.gray_bits_to_codes(bad)
        with pytest.raises(utils.EncodingError):
            utils.bits_to_integers(bad)
    with pytest.raises(utils.EncodingError):
        utils.gray_bits_to_codes(np.array([["0"] * VISIBLE_DIM]))
    with pytest.raises(utils.EncodingError):
        utils.bits_to_integers(np.ones(29, dtype=np.int64))
    rng = np.random.default_rng(12)
    residuals = rng.normal(0.0, 40.0, size=(120, 4))
    residuals[0] = [-100.0, -100.0, -100.0, -100.0]
    residuals[1] = [100.0, 100.0, 100.0, 100.0]
    codec = utils.construct_ddah(residuals)
    assert codec.centres.shape == (4, 128)
    np.testing.assert_array_equal(codec.centres[:, ZERO_STATE], np.zeros(4, dtype=np.int64))
    for horizon in range(4):
        assert np.all(np.diff(codec.centres[horizon]) > 0)
        assert int(np.sum(codec.centres[horizon] < 0)) == 64
        assert int(np.sum(codec.centres[horizon] > 0)) == 63
        assert np.all(np.isin(np.arange(-16, 17), codec.centres[horizon]))
    encoded = codec.encode_residuals(residuals[:8])
    assert encoded["bits"].shape == (8, 28)
    np.testing.assert_array_equal(utils.gray_bits_to_codes(encoded["bits"]), encoded["codes"])
    decoded = codec.decode_demand(encoded["codes"], anchor=3.0)
    assert decoded.shape == (8, 4) and np.all(decoded >= 0.0)
    assert codec.physical_atoms(3.0).shape == (4, 128)
    with pytest.raises(utils.EncodingError):
        utils.construct_ddah(np.zeros((5, 4)))
    with pytest.raises(utils.EncodingError):
        utils.gray_bits_to_codes(np.zeros((2, 27)))


def test_pmf_helpers_and_basic_metrics():
    """Check duplicate-atom PMF aggregation, empirical PMFs, and basic scoring metrics."""
    atoms, pmf = utils.aggregate_duplicate_atoms(
        np.array([0.2, 0.3, 0.5]), np.array([1.0, 1.0, 2.0])
    )
    np.testing.assert_array_equal(atoms, [1.0, 2.0])
    np.testing.assert_allclose(pmf, [0.5, 0.5])
    values, probs = utils.empirical_pmf([0.0, 0.0, 4.0])
    np.testing.assert_array_equal(values, [0.0, 4.0])
    np.testing.assert_allclose(probs, [2.0 / 3.0, 1.0 / 3.0])
    assert metrics.crps_pmf([1.0], [3.0], 5.0) == pytest.approx(2.0)
    assert metrics.crps_pmf([0.5, 0.5], [0.0, 10.0], 4.0) == pytest.approx(2.5)
    assert metrics.pinball(2.0, 5.0, 0.25) == pytest.approx(0.75)
    assert metrics.interval_score(2.0, 8.0, 5.0, 0.2) == pytest.approx(6.0)
    row = metrics.pmf_metrics([0.25, 0.75], [1.0, 3.0], 2.0)
    assert set(row) >= {
        "crps",
        "mae",
        "is80",
        "picp80",
        "width80",
        "pinball99",
        "q10",
        "q99",
    }
    summary = metrics.summarize_metrics([row, {**row, "sse": 4.0}])
    assert summary["rmse"] == pytest.approx(math.sqrt(summary["sse"]))
    with pytest.raises(metrics.MetricError):
        utils.aggregate_duplicate_atoms([-1.0, 2.0], [0.0, 1.0])
    with pytest.raises(metrics.MetricError):
        utils.empirical_pmf([0.0], weights=[-1.0])
    with pytest.raises(metrics.MetricError):
        metrics.pmf_quantile([1.0], [1.0], 1.1)
    with pytest.raises(metrics.MetricError):
        metrics.summarize_metrics([])


def test_qac_monotone_map_pit_coincidence_mass_and_roundoff_boundaries():
    """Check QAC monotonicity, PIT atom coincidence, mass conservation, and roundoff guards."""
    nodes = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert utils.monotone_map(np.array([0.0, 0.5, 1.0]), nodes).tolist() == [0.0, 0.5, 1.0]
    values = [0.0, 0.2, 0.6, 0.8, 1.0]
    mapped = utils.monotone_map(np.array([0.0, 0.25, 1.0]), nodes, values)
    assert mapped[0] == 0.0 and mapped[-1] == 1.0
    assert np.all(np.diff(mapped) >= 0.0)
    with pytest.raises(utils.CalibrationError):
        utils.monotone_map([0.5], nodes, [0.0, 0.2, 0.1, 0.8, 1.0])
    atoms = np.array([100.0, 101.0])
    pmf = np.array([0.6, 0.4])
    lo, hi, jump = utils.pit_interval(pmf, atoms, 100.0)
    assert (lo, hi, jump) == pytest.approx((0.0, 0.6, 0.6))
    almost_atom = 101.0 + np.spacing(101.0)
    lo2, hi2, jump2 = utils.pit_interval(pmf, atoms, almost_atom)
    assert jump2 == pytest.approx(0.4)
    assert lo2 == pytest.approx(0.6)
    assert utils.pit_interval(pmf, atoms, 100.5)[2] == pytest.approx(0.0)
    observations = [100.0, 100.5, 101.0, 99.0, 102.0, 100.0, 101.0, 100.0]
    pairs = [(atoms, pmf)] * len(observations)
    cfg = dataclasses.replace(DEFAULT_CONFIG.calibration, min_fit_pits=4)
    fitted = utils.fit_qac_from_observations(pairs, observations, config=cfg)
    assert fitted["algorithm_id"] == "QAC_V1"
    assert fitted["endpoints_pinned"] and fitted["monotone"]
    assert np.all(np.diff(fitted["values"]) >= 0.0)
    new_atoms, new_pmf, diagnostics = utils.calibrate_pmf(
        pmf, atoms, fitted["nodes"], fitted["values"], mass_atol=cfg.mass_atol
    )
    np.testing.assert_array_equal(new_atoms, atoms)
    assert np.isclose(new_pmf.sum(), 1.0, atol=cfg.mass_atol)
    assert diagnostics["support_preserved"] and diagnostics["n_new_atoms"] == 0

    # Boundary: normalized non-binary PMF with summation roundoff > 1.
    counts = np.array([9.0, 4.0, 9.0, 5.0, 1.0])
    round_atoms = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    round_pmf = counts / counts.sum()
    assert float(round_pmf.sum()) > 1.0
    for observation in (-10.0, 0.0, 10.0, 15.0, 20.0, 50.0, 60.0, 100.0):
        lo, hi, jump = utils.pit_interval(round_pmf, round_atoms, observation)
        assert 0.0 <= lo <= hi <= 1.0
        assert 0.0 <= jump <= 1.0
        assert jump == pytest.approx(hi - lo, abs=1e-15)
    round_obs = [-5.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 100.0, 15.0]
    fitted_round = utils.fit_qac_from_observations(
        [(round_atoms, round_pmf)] * len(round_obs), round_obs, config=cfg
    )
    assert fitted_round["monotone"] and fitted_round["endpoints_pinned"]
    # Tiny endpoint roundoff is snapped; genuinely illegal values are rejected.
    tiny_over = 1.0 + 0.5 * utils.PIT_BOUNDARY_ATOL
    tiny_fit = utils.fit_raw_map(
        np.array([tiny_over, 0.5]), np.zeros(2), fitted["nodes"], min_fit_pits=2
    )
    assert tiny_fit["monotone"]
    simple_nodes = np.array([0.0, 0.5, 1.0])
    for bad in (-0.1, 1.05, float("nan")):
        with pytest.raises(utils.CalibrationError):
            utils.monotone_map(np.array([bad]), simple_nodes)
    for lower, width in (
        (np.array([1.05, 0.5]), np.zeros(2)),
        (np.array([-0.05, 0.5]), np.zeros(2)),
        (np.array([0.5, 0.5]), np.array([0.6, 0.2])),
        (np.array([0.5, 0.5]), np.array([-0.1, 0.2])),
        (np.array([np.nan, 0.5]), np.zeros(2)),
    ):
        with pytest.raises(utils.CalibrationError):
            utils.fit_raw_map(lower, width, simple_nodes, min_fit_pits=2)
    with pytest.raises(utils.CalibrationError):
        utils.pit_interval(pmf, atoms, float("nan"))


# ---------------------------------------------------------------------------
# ConditionalRBM math, gradients, Gibbs, exact, Ising
# ---------------------------------------------------------------------------


def test_conditional_rbm_inheritance_registration_energy_probabilities_and_broadcast():
    """Check KPP inheritance, parameters, energy/probabilities/free energy, and broadcasting."""
    torch.manual_seed(1)
    small = ConditionalRBM(4, 3, 5, init_scale=0.2, device=torch.device("cpu"))
    assert isinstance(small, RestrictedBoltzmannMachine)
    assert RestrictedBoltzmannMachine in type(small).__mro__
    assert set(small.state_dict()) == {
        "quadratic_coef",
        "linear_bias",
        "visible_condition_coef",
        "hidden_condition_coef",
    }
    assert tuple(small.quadratic_coef.shape) == (4, 3)
    assert tuple(small.linear_bias.shape) == (7,)
    assert tuple(small.visible_condition_coef.shape) == (4, 5)
    assert tuple(small.hidden_condition_coef.shape) == (3, 5)
    assert small.num_nodes == 7
    arrays = _make_arrays(5, condition_dim=4)
    source = _make_model(arrays, condition_dim=4)
    restored = ConditionalRBM(28, 8, 4, device=torch.device("cpu")).to(torch.float64)
    restored.load_state_dict(
        {
            "quadratic_coef": torch.tensor(arrays["W"], dtype=torch.float64),
            "linear_bias": torch.tensor(
                np.concatenate([arrays["a"], arrays["b"]]), dtype=torch.float64
            ),
            "visible_condition_coef": torch.tensor(arrays["U"], dtype=torch.float64),
            "hidden_condition_coef": torch.tensor(arrays["V"], dtype=torch.float64),
        },
        strict=True,
    )
    for key, tensor in source.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], tensor)

    arrays = _make_arrays(7, condition_dim=5)
    model = _make_model(arrays)
    rng = np.random.default_rng(7)
    v = torch.tensor(rng.integers(0, 2, size=(5, 28)), dtype=torch.float64)
    h = torch.tensor(rng.integers(0, 2, size=(5, 8)), dtype=torch.float64)
    c = torch.tensor(rng.normal(size=(5, 5)), dtype=torch.float64)
    a_eff = arrays["a"] + c.numpy() @ arrays["U"].T
    b_eff = arrays["b"] + c.numpy() @ arrays["V"].T
    v_np, h_np = v.numpy(), h.numpy()
    expected_energy = (
        -(v_np * a_eff).sum(1)
        - (h_np * b_eff).sum(1)
        - np.sum((v_np @ arrays["W"]) * h_np, axis=1)
    )
    state = torch.cat([v, h], dim=-1)
    np.testing.assert_allclose(model(state, condition=c).detach().numpy(), expected_energy, atol=1e-12, rtol=0)
    broadcast = model(state, condition=c[:1]).detach().numpy()
    a_row = arrays["a"] + c[0].numpy() @ arrays["U"].T
    b_row = arrays["b"] + c[0].numpy() @ arrays["V"].T
    expected_broadcast = (
        -(v_np * a_row).sum(1)
        - (h_np * b_row).sum(1)
        - np.sum((v_np @ arrays["W"]) * h_np, axis=1)
    )
    np.testing.assert_allclose(broadcast, expected_broadcast, atol=1e-12, rtol=0)
    expected_hidden_prob = 1.0 / (1.0 + np.exp(-(v_np @ arrays["W"] + b_eff)))
    expected_visible_prob = 1.0 / (1.0 + np.exp(-(h_np @ arrays["W"].T + a_eff)))
    np.testing.assert_allclose(model.hidden_prob(v, c).detach().numpy(), expected_hidden_prob, atol=1e-12)
    np.testing.assert_allclose(model.visible_prob(h, c).detach().numpy(), expected_visible_prob, atol=1e-12)
    expected_free = -(v_np * a_eff).sum(1) - np.logaddexp(0.0, b_eff + v_np @ arrays["W"]).sum(1)
    np.testing.assert_allclose(model.free_energy(v, c).detach().numpy(), expected_free, atol=1e-12)
    bits = np.arange(256, dtype=np.int64)[:, None]
    shifts = np.arange(8, dtype=np.int64)[None, :]
    hidden_table = torch.tensor(((bits >> shifts) & 1).astype(np.float64), dtype=torch.float64)
    for index in range(2):
        states = torch.cat([v[index : index + 1].expand(256, -1), hidden_table], dim=-1)
        brute = -torch.logsumexp(-model(states, condition=c[index : index + 1]), dim=0)
        torch.testing.assert_close(
            model.free_energy(v[index : index + 1], c[index : index + 1])[0],
            brute,
            atol=1e-11,
            rtol=0,
        )
    hidden_state = model.get_hidden(v, condition=c)
    visible_state = model.get_visible(h, condition=c)
    torch.testing.assert_close(hidden_state[:, :28], v)
    torch.testing.assert_close(hidden_state[:, 28:], model.hidden_prob(v, c))
    torch.testing.assert_close(visible_state[:, 28:], h)
    torch.testing.assert_close(visible_state[:, :28], model.visible_prob(h, c))
    assert not hidden_state.requires_grad
    s_random = torch.tensor(rng.integers(0, 2, size=(4, 36)), dtype=torch.float64)
    torch.testing.assert_close(model(s_random), RestrictedBoltzmannMachine.forward(model, s_random))
    torch.testing.assert_close(
        model.objective(s_random[:2], s_random[2:]),
        model(s_random[:2]).mean() - model(s_random[2:]).mean(),
    )
    with pytest.raises(ValueError):
        model(state, condition=torch.zeros(4, 5, dtype=torch.float64))


def test_visible_rb_gradient_and_one_sgd_step_match_manual_reference():
    """Check Visible-RB detach, objective gradients, and one manual plain-SGD step."""
    arrays = _make_arrays(21, condition_dim=5, scale=0.12)
    model = _make_model(arrays)
    rng = np.random.default_rng(11)
    v_pos = torch.tensor(rng.integers(0, 2, size=(6, 28)), dtype=torch.float64)
    c = torch.tensor(rng.normal(size=(6, 5)), dtype=torch.float64)
    v_neg = torch.tensor(rng.integers(0, 2, size=(6, 28)), dtype=torch.float64)
    h_pos = model.hidden_prob(v_pos, c)
    h_neg = model.hidden_prob(v_neg, c)
    s_pos = training.visible_rb_state(model, v_pos, c)
    s_neg = training.visible_rb_state(model, v_neg, c)
    assert not s_pos.requires_grad and not s_neg.requires_grad
    torch.testing.assert_close(s_pos[:, 28:], h_pos.detach())
    torch.testing.assert_close(s_neg[:, 28:], h_neg.detach())
    vp, vn, cc = v_pos.numpy(), v_neg.numpy(), c.numpy()
    hp, hn = h_pos.detach().numpy(), h_neg.detach().numpy()
    batch = vp.shape[0]
    update = {
        "W": (vp.T @ hp - vn.T @ hn) / batch,
        "a": (vp - vn).mean(axis=0),
        "b": (hp - hn).mean(axis=0),
        "U": (vp.T @ cc - vn.T @ cc) / batch,
        "V": (hp.T @ cc - hn.T @ cc) / batch,
    }
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    optimizer.zero_grad(set_to_none=True)
    loss = model.objective(s_pos, s_neg, c, c)
    loss.backward()
    np.testing.assert_allclose(-model.quadratic_coef.grad.numpy(), update["W"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(-model.linear_bias.grad[:28].numpy(), update["a"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(-model.linear_bias.grad[28:].numpy(), update["b"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(-model.visible_condition_coef.grad.numpy(), update["U"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(-model.hidden_condition_coef.grad.numpy(), update["V"], atol=1e-12, rtol=0)
    old = {name: tensor.detach().clone() for name, tensor in model.named_parameters()}
    optimizer.step()
    expected = {
        "quadratic_coef": old["quadratic_coef"] + 0.05 * torch.tensor(update["W"]),
        "linear_bias": old["linear_bias"]
        + 0.05 * torch.tensor(np.concatenate([update["a"], update["b"]])),
        "visible_condition_coef": old["visible_condition_coef"] + 0.05 * torch.tensor(update["U"]),
        "hidden_condition_coef": old["hidden_condition_coef"] + 0.05 * torch.tensor(update["V"]),
    }
    for name, tensor in model.named_parameters():
        torch.testing.assert_close(tensor, expected[name], atol=1e-12, rtol=0)


def test_gibbs_transition_stationary_marginal_and_reproducibility():
    """Check conditional block Gibbs transitions, stationary agreement, and seeded repeatability."""
    model = _small_model()
    c = torch.tensor([[0.4]], dtype=torch.float64)
    generator = torch.Generator(device="cpu").manual_seed(1234)
    chains = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
    new_visible, hidden = sampling.gibbs_step(model, chains, c, generator)
    assert new_visible.shape == chains.shape and hidden.shape == chains.shape
    assert torch.isin(new_visible, torch.tensor([0.0, 1.0])).all()
    assert torch.isin(hidden, torch.tensor([0.0, 1.0])).all()
    assert sampling.gibbs_cd_k(model, chains, c, 3, generator).shape == chains.shape
    states = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
    with torch.no_grad():
        exact = torch.softmax(-model.free_energy(states, c.expand(4, -1)), dim=0).numpy()
    gen2 = torch.Generator(device="cpu").manual_seed(99)
    samples = sampling.sample_gibbs(
        model, c, n_chains=2048, n_samples=100, burn_in=0, thinning=1, generator=gen2
    )
    assert samples.shape == (2048, 100, 2)
    final = samples[:, -1, :].numpy().astype(int)
    empirical = np.bincount((final[:, 0] * 2 + final[:, 1]).astype(int), minlength=4) / final.shape[0]
    assert float(np.max(np.abs(empirical - exact))) < 0.05
    g_a = torch.Generator(device="cpu").manual_seed(7)
    g_b = torch.Generator(device="cpu").manual_seed(7)
    a = sampling.sample_gibbs(model, c, n_chains=4, n_samples=3, burn_in=2, thinning=1, generator=g_a)
    b = sampling.sample_gibbs(model, c, n_chains=4, n_samples=3, burn_in=2, thinning=1, generator=g_b)
    torch.testing.assert_close(a, b)


def test_exact_marginal_matches_bruteforce_and_forecasting_exact_pmfs():
    """Compare exact Gray marginals with brute-force hidden enumeration and PMFs."""
    arrays = _make_arrays(31, condition_dim=4, scale=0.1)
    model = _make_model(arrays)
    rng = np.random.default_rng(2)
    condition = torch.tensor(rng.normal(size=(1, 4)), dtype=torch.float64)
    exact = model.exact_marginal_gray(condition)
    assert tuple(exact.shape) == (1, 4, 128)
    torch.testing.assert_close(exact.sum(dim=2), torch.ones(1, 4, dtype=torch.float64), atol=1e-12, rtol=0)
    assert torch.all(exact >= 0.0)
    c_np = condition.numpy()
    a_eff = arrays["a"] + c_np @ arrays["U"].T
    b_eff = arrays["b"] + c_np @ arrays["V"].T
    hidden_table = ((np.arange(256)[:, None] >> np.arange(8)[None, :]) & 1).astype(np.float64)
    log_weights = b_eff[0] @ hidden_table.T + np.logaddexp(
        0.0, a_eff[0][:, None] + arrays["W"] @ hidden_table.T
    ).sum(axis=0)
    weights = np.exp(log_weights) / np.exp(log_weights).sum()
    words = ((np.arange(128)[:, None] >> np.arange(7)[None, :]) & 1).astype(np.float64)
    words = np.hstack([words, 1.0 - words])
    for horizon in range(4):
        logits = a_eff[0][horizon * 7 : (horizon + 1) * 7, None] + (
            arrays["W"][horizon * 7 : (horizon + 1) * 7] @ hidden_table.T
        )
        log_p_word = -words[:, :7] @ np.logaddexp(0.0, -logits) - words[:, 7:] @ np.logaddexp(0.0, logits)
        unnormalized = np.exp(log_p_word) @ weights
        np.testing.assert_allclose(
            exact.detach().numpy()[0, horizon], unnormalized / unnormalized.sum(), atol=1e-10, rtol=0
        )
    codec = utils.DDAHCodec.from_centres(
        np.stack([np.arange(-64, 64, dtype=np.int64) for _ in range(4)])
    )
    pmfs = forecasting.exact_marginal_pmfs(model, condition, codec, anchor=50.0)
    assert len(pmfs) == 4
    for atoms, pmf in pmfs:
        assert np.isclose(pmf.sum(), 1.0, atol=1e-12)
        assert atoms.shape == pmf.shape


def test_kpp_ising_folding_fake_sampler_gauge_and_validation():
    """Check KPP conditioning/Ising folding, fake sampler decoding, gauge, and validation."""
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    dim = 3
    W = torch.tensor(rng.normal(0, 0.15, size=(28, 8)), dtype=torch.float32)
    a = torch.tensor(rng.normal(0, 0.12, size=28), dtype=torch.float32)
    b = torch.tensor(rng.normal(0, 0.12, size=8), dtype=torch.float32)
    U = torch.tensor(rng.normal(0, 0.05, size=(28, dim)), dtype=torch.float32)
    V = torch.tensor(rng.normal(0, 0.05, size=(8, dim)), dtype=torch.float32)
    model = ConditionalRBM(
        28, 8, dim, quadratic_coef=W, linear_bias=torch.cat([a, b]),
        visible_condition_coef=U, hidden_condition_coef=V, device=torch.device("cpu")
    )
    condition = torch.tensor(rng.normal(size=(1, dim)), dtype=torch.float32)
    with torch.no_grad():
        a_eff, b_eff = model.effective_biases(condition)
        folded = model.conditioned_rbm(condition)
    assert isinstance(folded, RestrictedBoltzmannMachine)
    assert all(not p.requires_grad for p in folded.parameters())
    np.testing.assert_allclose(folded.linear_bias[:28].numpy(), a_eff[0].numpy(), atol=1e-7)
    np.testing.assert_allclose(folded.linear_bias[28:].numpy(), b_eff[0].numpy(), atol=1e-7)
    expected_J = np.zeros((37, 37), dtype=np.float64)
    w_np = W.numpy().astype(np.float64)
    bias_np = np.concatenate([a_eff[0].numpy(), b_eff[0].numpy()]).astype(np.float64)
    expected_J[:28, 28:-1] = w_np / 8.0
    expected_J[28:-1, :28] = w_np.T / 8.0
    expected_J[:36, -1] = bias_np / 4.0 + expected_J.sum(axis=0)[:-1]
    expected_J[-1, :36] = expected_J[:36, -1]
    np.testing.assert_allclose(folded.get_ising_matrix().astype(np.float64), expected_J, atol=2e-6, rtol=0)
    target_bits = rng.integers(0, 2, size=(3, 36)).astype(np.float64)
    standard_spins = np.column_stack([2.0 * target_bits - 1.0, np.ones(3)]).astype(int)
    gauge_spins = -standard_spins
    fake = FakeIsingSampler(np.vstack([standard_spins, gauge_spins]))
    states = sampling.sample_with_kpp_sampler(model, condition, fake)
    assert len(fake.matrices) == 1
    np.testing.assert_array_equal(fake.matrices[0], folded.get_ising_matrix())
    assert tuple(states.shape) == (6, 36) and states.dtype == torch.float32
    assert torch.all((states == 0) | (states == 1))
    expected_bits = torch.tensor(np.vstack([target_bits, target_bits]), dtype=torch.float32)
    torch.testing.assert_close(states, expected_bits)
    assert torch.isfinite(states).all()
    with pytest.raises(sampling.SamplingError):
        sampling.sample_with_kpp_sampler(model, condition, FakeIsingSampler(np.ones((2, 35), dtype=int)))
    with pytest.raises(sampling.SamplingError):
        sampling.sample_with_kpp_sampler(model, condition, FakeIsingSampler(np.full((2, 36), 2, dtype=float)))
    with pytest.raises(sampling.SamplingError):
        sampling.sample_with_kpp_sampler(model, condition, object())


# ---------------------------------------------------------------------------
# SA seeds, direct official sampler contract, SA training and prediction
# ---------------------------------------------------------------------------


def test_seed_derivation_matches_frozen_customer_rules():
    """Check deterministic SA training/prediction and Gibbs seed test vectors."""
    assert sampling.sa_training_seed("A100-P00", "SA256_N32_VISIBLE_RB", 42, 1, 0) == 1635092083
    assert sampling.sa_training_seed("A100-P00", "SA256_N32_VISIBLE_RB", 42, 1, 1) == 72379439
    assert sampling.sa_training_seed("A10-P01", "SA256_N32_VISIBLE_RB", 43, 950, 31) == 1270211770
    assert sampling.sa_training_seed("GPU2-P01", "SA256_N32_VISIBLE_RB", 7, 12, 3) == 1736253378
    assert sampling.sdk_seed("A100-P00", 42, 42, 3753, 0) == 1379436044
    assert sampling.sdk_seed("A100-P00", 42, 42, 3753, 63) == 1332771980
    assert sampling.sdk_seed("A10-P01", 43, 7, 4412, 12) == 1904671651
    assert sampling.gibbs_seed("A100-P00", 42, 42, 3753) == 88590688
    assert sampling.gibbs_seed("H800-P00", 43, 7, 3091) == 679070099
    assert sampling.fallback_sa_call_seed(42, 0) == 62261337
    assert 0 <= sampling.sdk_seed("H800-P00", 1, 2, 3, 4) < 2**31 - 1
    assert 0 <= sampling.fallback_sa_call_seed(1, 2) < 2**31 - 1


def test_sa_direct_official_sampler_parameters_contract_gauge_and_validation(monkeypatch):
    """Check direct official SA sampler construction, KPP decode, order/gauge, and error contracts."""
    assert not hasattr(sampling, "KaiwuSASamplerAdapter")
    FakeSDKSimulatedAnnealingSampler.instances.clear()
    monkeypatch.setattr(
        sampling, "SimulatedAnnealingSampler", FakeSDKSimulatedAnnealingSampler
    )
    torch.manual_seed(3)
    model = ConditionalRBM(28, 8, 3, device=torch.device("cpu"))
    condition = torch.randn(1, 3)
    cfg = SAConfig(calls_per_origin=2)
    states, meta = sampling.sample_sa_once(
        model, condition, sa_config=cfg, seed=12345, call_index=1
    )
    assert tuple(states.shape) == (32, 36) and states.dtype == torch.float32
    assert torch.isfinite(states).all()
    assert torch.all((states == 0) | (states == 1))
    assert meta["seed"] == 12345 and meta["call_index"] == 1
    assert meta["calls"] == 1 and meta["samples"] == 32 and meta["failures"] == 0
    assert meta["samples_per_call"] == 32
    assert meta["sdk_environment"]["sampler_class"] == "FakeSDKSimulatedAnnealingSampler"
    assert len(FakeSDKSimulatedAnnealingSampler.instances) == 1
    instance = FakeSDKSimulatedAnnealingSampler.instances[0]
    assert instance.init_kwargs == {
        "initial_temperature": 1.0,
        "alpha": 0.5,
        "cutoff_temperature": 0.50000000005,
        "iterations_per_t": 256,
        "size_limit": 32,
        "flag_evolution_history": False,
        "verbose": False,
        "rand_seed": 12345,
        "process_num": 32,
    }
    assert len(instance.solve_calls) == 1
    call = instance.solve_calls[0]
    # KPP's sample(sampler) calls solve(matrix) directly; the official SDK
    # defaults negtail_flip=True and sort_solutions=False apply unchanged.
    assert call["kwargs"] == {"negtail_flip": True, "sort_solutions": False}
    assert call["matrix_dtype"] == "float32"
    assert call["matrix"].shape == (37, 37)
    assert np.array_equal(call["matrix"], call["matrix"].T)
    np.testing.assert_array_equal(
        call["matrix"], model.conditioned_rbm(condition).get_ising_matrix()
    )
    rng = np.random.default_rng(12345)
    raw_bits = rng.integers(0, 2, size=(32, 36))
    raw_spins = np.column_stack([2.0 * raw_bits - 1.0, np.ones(32)])
    expected_bits = ((raw_spins[:, :-1] * raw_spins[:, [-1]] + 1.0) / 2.0).astype(
        np.float32
    )
    torch.testing.assert_close(states, torch.tensor(expected_bits), atol=0, rtol=0)
    # Each call constructs a fresh official sampler with its own seed.
    states_second, _ = sampling.sample_sa_once(
        model, condition, sa_config=cfg, seed=54321, call_index=0
    )
    assert tuple(states_second.shape) == (32, 36)
    assert len(FakeSDKSimulatedAnnealingSampler.instances) == 2
    assert (
        FakeSDKSimulatedAnnealingSampler.instances[1].init_kwargs["rand_seed"] == 54321
    )

    # Fixed raw spins with duplicate rows, preserved order, and gauge-flipped rows
    # (aux=-1) decode through KPP to the same binary sequence, keeping duplicates.
    pattern = np.random.default_rng(77).integers(0, 2, size=(32, 36))
    pattern[1] = pattern[0]
    pattern[10] = pattern[0]
    pattern[20] = pattern[10]
    fixed_spins = np.column_stack([2.0 * pattern - 1.0, np.ones(32)])
    gauge_rows = [5, 13, 29]
    fixed_spins[gauge_rows] = -fixed_spins[gauge_rows]
    expected_fixed_bits = pattern.astype(np.float32)

    class DuplicateGaugeSampler(FakeSDKSimulatedAnnealingSampler):
        def solve(self, ising_matrix=None, negtail_flip=True, sort_solutions=False):
            return fixed_spins.copy()

    monkeypatch.setattr(sampling, "SimulatedAnnealingSampler", DuplicateGaugeSampler)
    gauge_states, gauge_meta = sampling.sample_sa_once(
        model, condition, sa_config=cfg, seed=7, call_index=0
    )
    torch.testing.assert_close(
        gauge_states, torch.tensor(expected_fixed_bits), atol=0, rtol=0
    )
    assert gauge_meta["samples"] == 32
    assert len(np.unique(gauge_states.numpy(), axis=0)) < 32

    class BadShapeSampler(FakeSDKSimulatedAnnealingSampler):
        def solve(self, ising_matrix=None, negtail_flip=True, sort_solutions=False):
            return np.ones((31, 37), dtype=int)

    class BadValuesSampler(FakeSDKSimulatedAnnealingSampler):
        def solve(self, ising_matrix=None, negtail_flip=True, sort_solutions=False):
            out = np.ones((32, 37), dtype=float)
            out[0, 0] = 0.0
            return out

    class GaugeAuxSampler(FakeSDKSimulatedAnnealingSampler):
        def solve(self, ising_matrix=None, negtail_flip=True, sort_solutions=False):
            return -np.ones((32, 37), dtype=float)

    for bad_class in (BadShapeSampler, BadValuesSampler):
        monkeypatch.setattr(sampling, "SimulatedAnnealingSampler", bad_class)
        with pytest.raises(sampling.SamplingError):
            sampling.sample_sa_once(model, condition, seed=1)
    monkeypatch.setattr(sampling, "SimulatedAnnealingSampler", GaugeAuxSampler)
    gauge_aux_states, _ = sampling.sample_sa_once(model, condition, seed=1)
    assert torch.all(gauge_aux_states == 1)

    class RaisingInitSampler(FakeSDKSimulatedAnnealingSampler):
        def __init__(self, **kwargs):
            raise RuntimeError("init boom")

    class RaisingSolveSampler(FakeSDKSimulatedAnnealingSampler):
        def solve(self, ising_matrix=None, negtail_flip=True, sort_solutions=False):
            raise RuntimeError("solve boom")

    monkeypatch.setattr(sampling, "SimulatedAnnealingSampler", RaisingInitSampler)
    with pytest.raises(sampling.SamplingError, match="Kaiwu SA call failed.*init boom"):
        sampling.sample_sa_once(model, condition, seed=1)
    monkeypatch.setattr(sampling, "SimulatedAnnealingSampler", RaisingSolveSampler)
    with pytest.raises(sampling.SamplingError, match="Kaiwu SA call failed.*solve boom"):
        sampling.sample_sa_once(model, condition, seed=1)
    for invalid_kwargs in (
        {"seed": -1},
        {"seed": True},
        {"seed": 1, "call_index": -1},
        {"seed": 1, "call_index": True},
    ):
        with pytest.raises(sampling.SamplingError):
            sampling.sample_sa_once(model, condition, **invalid_kwargs)
    monkeypatch.setattr(sampling, "SimulatedAnnealingSampler", None)
    with pytest.raises(sampling.SamplingError, match="No Gibbs fallback"):
        sampling.sample_sa_once(model, condition, seed=1)
    assert sampling.sa_environment()["sampler_available"] is False


def test_build_cim_sampler_optional_dependency_and_contract(monkeypatch):
    """Check optional CIM builder dependency errors, wrapper options, and forwarded kwargs."""
    monkeypatch.setattr(sampling, "CIMOptimizer", None)
    with pytest.raises(sampling.SamplingError, match="No Gibbs fallback"):
        sampling.build_cim_sampler(task_name="demo")
    constructed = []

    class FakeCIM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.solve_args = None
            constructed.append(self)

        def solve(self, matrix, *args, **kwargs):
            self.solve_args = (matrix, args, kwargs)
            return np.ones((32, matrix.shape[0]), dtype=int)

    class FakePrecision:
        def __init__(self, sampler, precision):
            self.sampler = sampler
            self.precision = precision

    class FakeCheckpoint:
        save_dir = None

    class FakeKaiwu:
        class common:
            CheckpointManager = FakeCheckpoint

    monkeypatch.setattr(sampling, "CIMOptimizer", FakeCIM)
    monkeypatch.setattr(sampling, "PrecisionReducer", FakePrecision)
    monkeypatch.setattr(sampling, "_kaiwu", FakeKaiwu)
    with pytest.raises(sampling.SamplingError, match="task_name"):
        sampling.build_cim_sampler(wait=True)
    sampler = sampling.build_cim_sampler(
        task_name="gpu_demand_forecast",
        wait=True,
        interval=6,
        project_no="<project>",
        save_dir="/tmp/kaiwu-cache",
        precision=8,
    )
    assert isinstance(sampler, FakePrecision)
    assert sampler.precision == 8
    assert sampler.sampler.kwargs == {
        "task_name": "gpu_demand_forecast",
        "wait": True,
        "interval": 6,
        "project_no": "<project>",
    }
    assert FakeCheckpoint.save_dir == "/tmp/kaiwu-cache"


def test_sa_training_pairs_conditions_and_matches_manual_visible_rb_update(monkeypatch):
    """Check SA per-condition sampling, condition pairing, Visible-RB update, and seed order."""
    arrays = _make_arrays(102, condition_dim=3, scale=0.1)
    model = _make_model(arrays, dtype=torch.float64)
    rng = np.random.default_rng(103)
    v_pos = rng.integers(0, 2, size=(2, 28)).astype(np.float64)
    c = rng.normal(size=(2, 3)).astype(np.float64)
    v_samples = np.empty((2, 32, 28), dtype=np.float64)
    v_samples[0] = rng.integers(0, 2, size=(32, 28))
    v_samples[1] = rng.integers(0, 2, size=(32, 28))
    captured = []

    def fake_sample_sa_once(model_, condition, *, sa_config=None, seed, call_index=0):
        index = 0 if float(condition.reshape(-1)[0]) == float(c[0, 0]) else 1
        captured.append((int(seed), int(call_index), index))
        states = torch.zeros(32, 36, dtype=torch.float64)
        states[:, :28] = torch.tensor(v_samples[index])
        return states, {
            "seed": int(seed),
            "call_index": int(call_index),
            "calls": 1,
            "samples": 32,
            "failures": 0,
            "sdk_environment": {"sampler_class": "Fake", "sampler_module": "tests"},
        }

    monkeypatch.setattr(sampling, "sample_sa_once", fake_sample_sa_once)
    cfg = TrainingConfig(
        backend="sa", k=1, epochs=1, batch_size=2, learning_rate=0.05, seed=7
    )
    sampling_cfg = SamplingConfig(backend="gibbs", sa=SAConfig(calls_per_origin=1))
    result = training.train_model(
        model,
        torch.tensor(v_pos),
        torch.tensor(c),
        cfg,
        sampling_config=sampling_cfg,
        gpu="A100-P00",
    )
    assert result["steps"] == 1
    assert result["sa_calls"] == 2 and result["sa_samples"] == 64
    assert result["sa_failures"] == 0
    assert len(captured) == 2
    expected_seeds = {
        sampling.sa_training_seed("A100-P00", "SA256_N32_VISIBLE_RB", 7, 1, 0),
        sampling.sa_training_seed("A100-P00", "SA256_N32_VISIBLE_RB", 7, 1, 1),
    }
    assert {item[0] for item in captured} == expected_seeds
    assert {item[1] for item in captured} == {0, 1}

    # Independent manual Visible-RB positive-minus-negative statistics.
    W = arrays["W"]
    a = arrays["a"]
    b = arrays["b"]
    U = arrays["U"]
    V = arrays["V"]

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    r_pos = sigmoid(v_pos @ W + b[None, :] + c @ V.T)
    pos = {
        "mu_v": v_pos.mean(0),
        "mu_h": r_pos.mean(0),
        "M_vh": v_pos.T @ r_pos / 2.0,
        "U_stat": v_pos.T @ c / 2.0,
        "V_stat": r_pos.T @ c / 2.0,
    }
    hidden_field = b[None, :] + c @ V.T
    r_all = sigmoid(np.einsum("bsi,ij->bsj", v_samples, W) + hidden_field[:, None, :])
    mu_v = v_samples.mean(1)
    mu_h = r_all.mean(1)
    neg = {
        "mu_v": mu_v.mean(0),
        "mu_h": mu_h.mean(0),
        "M_vh": np.einsum("bsi,bsj->bij", v_samples, r_all).mean(0) / 32.0,
        "U_stat": mu_v.T @ c / 2.0,
        "V_stat": mu_h.T @ c / 2.0,
    }
    lr = 0.05
    expected_W = W + lr * (pos["M_vh"] - neg["M_vh"])
    expected_a = a + lr * (pos["mu_v"] - neg["mu_v"])
    expected_b = b + lr * (pos["mu_h"] - neg["mu_h"])
    expected_U = U + lr * (pos["U_stat"] - neg["U_stat"])
    expected_V = V + lr * (pos["V_stat"] - neg["V_stat"])
    np.testing.assert_allclose(model.quadratic_coef.detach().numpy(), expected_W, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.linear_bias.detach().numpy()[:28], expected_a, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.linear_bias.detach().numpy()[28:], expected_b, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.visible_condition_coef.detach().numpy(), expected_U, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.hidden_condition_coef.detach().numpy(), expected_V, atol=1e-12, rtol=0)


def test_sa_training_missing_sdk_fails_without_gibbs_fallback(monkeypatch):
    """Check missing SA SDK raises TrainingError and leaves model parameters unchanged."""
    arrays = _make_arrays(1, condition_dim=3)
    model = _make_model(arrays, dtype=torch.float32)
    monkeypatch.setattr(sampling, "SimulatedAnnealingSampler", None)
    cfg = TrainingConfig(backend="sa", epochs=1, batch_size=2, k=1, seed=1)
    bits = torch.zeros(2, 28)
    conditions = torch.zeros(2, 3)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with pytest.raises(training.TrainingError, match="SA training backend failed"):
        training.train_model(
            model,
            bits,
            conditions,
            cfg,
            sampling_config=SamplingConfig(backend="gibbs"),
            gpu="A100-P00",
        )
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


# ---------------------------------------------------------------------------
# Forecasting and complete fixture flows (four backend combinations)
# ---------------------------------------------------------------------------


def test_gibbs_prediction_and_decode_bits_to_pmf_shapes():
    """Check Gibbs prediction output, Gray/demand decoding, and PMF shapes."""
    arrays = _make_arrays(18, condition_dim=3)
    model = _make_model(arrays, dtype=torch.float64)
    codec = utils.DDAHCodec.from_centres(
        np.stack([np.arange(-64, 64, dtype=np.int64) for _ in range(4)])
    )
    sampled = forecasting._predict_origin_gibbs(
        model,
        torch.zeros(1, 3, dtype=torch.float64),
        cfg=SamplingConfig(
            backend="gibbs",
            gibbs=GibbsSamplingConfig(n_chains=4, samples_per_chain=3, burn_in=2, thinning=1),
            sa=SAConfig(calls_per_origin=1),
        ),
        gpu="A100-P00",
        training_seed=7,
        origin=55,
    )
    assert tuple(sampled["bits"].shape) == (12, 28)
    assert sampled["meta"]["backend"] == "gibbs"
    assert sampled["meta"]["seed_basis"] == "C5DD_FROZEN_GIBBS_SEED"
    assert sampled["meta"]["n_samples"] == 12
    decoded = forecasting.decode_bits_to_demand(sampled["bits"], codec, anchor=100.0)
    assert decoded["codes"].shape == (12, 4)
    assert decoded["values"].shape == (12, 4)
    assert np.all(decoded["values"] >= 0.0)
    pmfs = forecasting.samples_to_pmfs(decoded["values"])
    assert len(pmfs) == 4
    for atoms, pmf in pmfs:
        assert atoms.shape == pmf.shape and np.isclose(pmf.sum(), 1.0, atol=1e-12)
    with pytest.raises(forecasting.ForecastError):
        forecasting.samples_to_pmfs(np.zeros((3, 3)))
    with pytest.raises(forecasting.ForecastError):
        forecasting.decode_bits_to_demand(np.zeros((2, 27)), codec, 1.0)


def test_sa_prediction_calls_seeds_samples_and_metadata(monkeypatch):
    """Check bounded SA prediction call count, seeds, returned samples, and metadata."""
    FakeSDKSimulatedAnnealingSampler.instances.clear()
    monkeypatch.setattr(sampling, "SimulatedAnnealingSampler", FakeSDKSimulatedAnnealingSampler)
    arrays = _make_arrays(22, condition_dim=3)
    model = _make_model(arrays, dtype=torch.float32)
    codec = utils.DDAHCodec.from_centres(
        np.stack([np.arange(-64, 64, dtype=np.int64) for _ in range(4)])
    )
    cfg = SamplingConfig(
        backend="sa",
        seed=13,
        sa=SAConfig(calls_per_origin=3),
    )
    condition = torch.zeros(1, 3, dtype=torch.float32)
    prediction = forecasting.predict_origin(
        model,
        condition,
        codec=codec,
        anchor=100.0,
        sampling_config=cfg,
        gpu="A100-P00",
        training_seed=7,
        origin=55,
    )
    assert prediction["bits"].shape == (96, 28)
    assert prediction["values"].shape == (96, 4)
    assert len(prediction["pmfs"]) == 4
    meta = prediction["meta"]
    assert meta["backend"] == "sa"
    assert meta["n_calls"] == 3 and meta["n_samples"] == 96
    assert meta["returned_samples"] == 96 and meta["failures"] == 0
    assert meta["seed_basis"] == "C5DD_FROZEN_SDK_SEED"
    assert meta["call_seeds"] == [
        sampling.sdk_seed("A100-P00", 7, 13, 55, call) for call in range(3)
    ]
    assert meta["protocol_frozen_default"] is False
    assert meta["protocol_mode"] == "custom_or_reduced"
    assert meta["solver_classification"] == "CUSTOM_OR_MOCK_SAMPLER"
    assert len(FakeSDKSimulatedAnnealingSampler.instances) == 3
    for instance, seed in zip(FakeSDKSimulatedAnnealingSampler.instances, meta["call_seeds"]):
        assert instance.init_kwargs["rand_seed"] == seed
        assert instance.solve_calls[0]["kwargs"] == {
            "negtail_flip": True,
            "sort_solutions": False,
        }
        assert instance.solve_calls[0]["matrix_dtype"] == "float32"
    # Reduced calls must keep all returned samples including duplicates.
    unique_rows = len(np.unique(prediction["bits"], axis=0))
    assert unique_rows <= prediction["bits"].shape[0]


def test_four_training_prediction_backend_combinations_and_qac_flow(
    tmp_path, monkeypatch
):
    """Run all four backend combinations and the optional reduced QAC flow on fixtures."""
    jobs_path, calendar_path, _ = _write_fixture_files(tmp_path)
    FakeSDKSimulatedAnnealingSampler.instances.clear()
    monkeypatch.setattr(sampling, "SimulatedAnnealingSampler", FakeSDKSimulatedAnnealingSampler)
    summaries = {}
    for train_backend in ("gibbs", "sa"):
        for predict_backend in ("gibbs", "sa"):
            cfg = _fixture_config(
                train_backend=train_backend,
                predict_backend=predict_backend,
                sa_calls=1,
            )
            result = run_demo(
                cfg,
                jobs_csv=jobs_path,
                calendar_csv=calendar_path,
                max_updates=1,
                train_limit=4,
                qac_fit_limit=2,
                assessment_limit=1,
                test_limit=1,
                verbose=False,
            )
            assert result["protocol"]["training_backend"] == train_backend
            assert result["protocol"]["prediction_backend"] == predict_backend
            assert result["protocol"]["reduced_validation"] is True
            assert result["training"]["steps"] == 1
            assert result["training"]["sa_calls"] == (2 if train_backend == "sa" else 0)
            if train_backend == "sa":
                assert result["training"]["sa_samples"] == 64
                assert result["training"]["sdk_environment"]["sampler_class"] == (
                    "FakeSDKSimulatedAnnealingSampler"
                )
            overview = result["test_metrics"]["overall"]
            for key in ("crps", "mae", "is80", "picp80", "width80"):
                assert math.isfinite(overview[key])
            assert 0.0 <= result["test_metrics"]["overall"]["picp80"] <= 1.0
            summaries[(train_backend, predict_backend)] = result
    # Check SA prediction metadata and actual call counts from run_demo.
    sa_result = summaries[("gibbs", "sa")]
    assert sa_result["config"].sampling.sa.calls_per_origin == 1
    assert len(FakeSDKSimulatedAnnealingSampler.instances) >= 1
    # Optional QAC flow on explicit bounded partitions (4 fit origins -> 16 PITs).
    cfg = _fixture_config(min_fit_pits=4)
    calibrated = run_demo(
        cfg,
        jobs_csv=jobs_path,
        calendar_csv=calendar_path,
        max_updates=1,
        train_limit=4,
        qac_fit_limit=4,
        assessment_limit=2,
        test_limit=2,
        calibrate=True,
        verbose=False,
    )
    assert calibrated["calibration"] is not None
    fitted = calibrated["calibration"]["fitted_map"]
    assert fitted["algorithm_id"] == "QAC_V1"
    assert fitted["n_fit_pits"] == 4 * HORIZONS
    for section in (
        "assessment_metrics",
        "calibrated_assessment_metrics",
        "calibrated_test_metrics",
    ):
        overall = calibrated["calibration"][section]["overall"]
        for key in ("crps", "mae", "is80", "picp80", "width80"):
            assert math.isfinite(overall[key])
    with pytest.raises(utils.CalibrationError, match="below the minimum"):
        run_demo(
            _fixture_config(min_fit_pits=1000),
            jobs_csv=jobs_path,
            calendar_csv=calendar_path,
            max_updates=1,
            train_limit=4,
            qac_fit_limit=1,
            assessment_limit=1,
            test_limit=1,
            calibrate=True,
            verbose=False,
        )


def test_cli_defaults_seed_override_and_error_handling(tmp_path, capsys):
    """Check CLI config building, shared seed override, missing-file errors, and help output."""
    parser = build_parser()
    default_args = parser.parse_args([])
    default_cfg = _build_config(default_args)
    assert default_cfg == DEFAULT_CONFIG
    assert parser.parse_args([]).max_updates is None
    assert parser.parse_args([]).sa_prediction_calls is None
    explicit_args = parser.parse_args(
        [
            "--gpu",
            "A10-P01",
            "--train-backend",
            "sa",
            "--predict-backend",
            "gibbs",
            "--epochs",
            "2",
            "--batch-size",
            "4",
            "--k",
            "3",
            "--seed",
            "7",
            "--sa-prediction-calls",
            "2",
        ]
    )
    explicit = _build_config(explicit_args)
    assert explicit.gpu == "A10-P01"
    assert explicit.training.backend == "sa"
    assert explicit.training.epochs == 2 and explicit.training.batch_size == 4
    assert explicit.training.k == 3
    assert explicit.training.seed == explicit.sampling.seed == 7
    assert explicit.sampling.backend == "gibbs"
    assert explicit.sampling.sa.calls_per_origin == 2
    assert explicit.sampling.is_frozen_protocol is True  # Gibbs backend still default
    with pytest.raises(ValueError):
        _build_config(parser.parse_args(["--sa-prediction-calls", "0"]))
    missing = tmp_path / "missing.csv"
    rc = run_demo_module.main(
        [
            "--jobs-csv",
            str(missing),
            "--calendar-csv",
            str(missing),
            "--batch-size",
            "2",
            "--max-train-origins",
            "4",
            "--max-updates",
            "1",
            "--max-test-origins",
            "1",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert "[ERROR]" in captured.out
    assert "Raw job CSV not found" in captured.out
    # Help path is available and mentions the key data/backend options.
    help_cmd = [
        sys.executable,
        str(EXAMPLE_ROOT / "run_demo.py"),
        "--help",
    ]
    completed = subprocess.run(
        help_cmd, cwd=str(EXAMPLE_ROOT), capture_output=True, text=True, timeout=60
    )
    assert completed.returncode == 0
    for token in ("--jobs-csv", "--calendar-csv", "--train-backend", "--predict-backend", "--max-updates"):
        assert token in completed.stdout


def test_public_example_tree_and_readme_hygiene():
    """Check public source tree, ignore rules, docstrings/imports, README blocks/tokens, and forbidden text."""
    allowed_suffixes = {".py", ".md", ".gitignore"}
    ignored_runtime_suffixes = {".pt", ".pth", ".pkl", ".npz", ".npy", ".log"}

    def is_local_runtime_file(relative_path: str) -> bool:
        """Classify user-created Git-ignored data/output files outside public source."""
        parts = Path(relative_path).parts
        if parts and parts[0] in {"data", "outputs"}:
            return True
        return Path(relative_path).suffix in ignored_runtime_suffixes

    all_files = sorted(
        path
        for path in EXAMPLE_ROOT.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    all_relative = {str(path.relative_to(EXAMPLE_ROOT)) for path in all_files}
    public_relative = sorted(
        rel for rel in all_relative if not is_local_runtime_file(rel)
    )
    expected_public = {
        ".gitignore",
        "README.md",
        "README_ZH.md",
        "run_demo.py",
        "gpu_forecasting/__init__.py",
        "gpu_forecasting/config.py",
        "gpu_forecasting/data.py",
        "gpu_forecasting/forecasting.py",
        "gpu_forecasting/metrics.py",
        "gpu_forecasting/model.py",
        "gpu_forecasting/sampling.py",
        "gpu_forecasting/training.py",
        "gpu_forecasting/utils.py",
    }
    assert public_relative == sorted(expected_public)
    assert len(list(EXAMPLE_ROOT.rglob("README*.md"))) == 2
    assert not (EXAMPLE_ROOT / "data" / ".gitignore").exists()
    assert not (EXAMPLE_ROOT / "data" / ".gitkeep").exists()
    ignore_text = (EXAMPLE_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("data/*", "outputs/", "*.pt", "*.pth", "*.pkl", "*.npz", "*.npy", "*.log"):
        assert pattern in ignore_text, pattern
    assert "!data/.gitignore" not in ignore_text
    assert "!data/.gitkeep" not in ignore_text
    files = [EXAMPLE_ROOT / rel for rel in public_relative]
    for path in files:
        assert (path.suffix in allowed_suffixes) or (path.name in allowed_suffixes), path
        text = path.read_text(encoding="utf-8")
        for forbidden in (
            "final_delivery/",
            "customer_feedback/",
            "handoff/outbox",
            "KAIWU_USER_ID",
            "KAIWU_SDK_CODE",
            "frozen_data_entry",
            "sa_ledger",
            "training_protocol",
            "Customer Delivery",
            "SimulatedAnnealingOptimizer",
            "PersistenceBaseline",
            "generate_synthetic_hourly",
            "prepare_synthetic_data",
        ):
            assert forbidden not in text, (path, forbidden)
        if path.suffix == ".py":
            assert "encoding.py" not in text and "calibration.py" not in text
            tree = ast.parse(text)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    for child in ast.walk(node):
                        if isinstance(child, (ast.Import, ast.ImportFrom)):
                            # Only allow docstring-like? Regular/local imports
                            # are not permitted; all imports live at module top.
                            raise AssertionError(
                                f"local import in {path}: {ast.dump(child)}"
                            )
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if not node.name.startswith("__"):
                        assert ast.get_docstring(node), f"missing docstring in {path}:{node.name}"
                    if isinstance(node, ast.ClassDef):
                        for method in node.body:
                            if (
                                isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and not method.name.startswith("__")
                            ):
                                assert ast.get_docstring(method), (
                                    f"missing method docstring in {path}:{node.name}.{method.name}"
                                )
    for readme_name in ("README.md", "README_ZH.md"):
        text = (EXAMPLE_ROOT / readme_name).read_text(encoding="utf-8")
        assert "data/.gitignore" not in text and "data/.gitkeep" not in text
        blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
        assert blocks, f"no Python example block in {readme_name}"
        parsed_run_demo = []
        for block in blocks:
            compile(block, readme_name, "exec")
            block_tree = ast.parse(block)
            for node in ast.walk(block_tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "run_demo"
                ):
                    parsed_run_demo.append(
                        {
                            keyword.arg: ast.literal_eval(keyword.value)
                            for keyword in node.keywords
                        }
                    )
        assert len(parsed_run_demo) == 1, readme_name
        assert parsed_run_demo[0]["max_updates"] == 1
        assert parsed_run_demo[0]["train_limit"] == 32
        assert parsed_run_demo[0]["test_limit"] == 1
        for phrase in (
            "job_info_df.csv",
            "china_2024_calendar.csv",
            "data/raw/",
            "mkdir -p data/raw",
            "--train-backend",
            "--predict-backend",
            "run_demo.py",
            "build_cim_sampler",
            "sample_with_kpp_sampler",
            "task_name",
            "pandas",
            "1,000",
            "250",
            "min_fit_pits",
            "assessment_start > fit_end + HORIZONS",
            "train_limit=32",
            "README_ZH.md" if readme_name == "README.md" else "README.md",
        ):
            assert phrase in text, (readme_name, phrase)
        lowered = text.lower()
        assert "synthetic" not in lowered and "persistence" not in lowered
    assert "build_cim_sampler" in (
        EXAMPLE_ROOT / "gpu_forecasting" / "sampling.py"
    ).read_text(encoding="utf-8")
    assert "Persistence" not in (EXAMPLE_ROOT / "run_demo.py").read_text(encoding="utf-8")


@pytest.mark.skipif(CIMOptimizer is None, reason="Kaiwu CIMOptimizer is unavailable")
def test_readme_sa_cim_contract_matches_installed_sdk_signature(tmp_path, monkeypatch):
    """Check both README CIM examples against SDK signature and offline fake solver path."""
    signature = inspect.signature(CIMOptimizer)
    assert signature.parameters["task_name"].default is inspect.Parameter.empty
    for option in ("wait", "interval", "project_no", "task_mode", "sample_number"):
        assert option in signature.parameters
    reference_cim_kwargs = None
    for readme_name in ("README.md", "README_ZH.md"):
        text = (EXAMPLE_ROOT / readme_name).read_text(encoding="utf-8")
        blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
        assert len(blocks) == 1, readme_name
        block = blocks[0]
        tree = ast.parse(block)
        calls = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"build_cim_sampler", "run_demo"}
            ):
                kwargs = {
                    keyword.arg: ast.literal_eval(keyword.value)
                    for keyword in node.keywords
                    if keyword.arg is not None
                }
                calls[node.func.id] = kwargs
        assert set(calls) == {"build_cim_sampler", "run_demo"}, readme_name
        run_kwargs = calls["run_demo"]
        assert run_kwargs["jobs_csv"] == "data/raw/job_info_df.csv"
        assert run_kwargs["calendar_csv"] == "data/china_2024_calendar.csv"
        assert run_kwargs["max_updates"] == 1
        assert run_kwargs["train_limit"] == 32
        assert run_kwargs["test_limit"] == 1
        assert run_kwargs["verbose"] is False
        assert run_kwargs["train_limit"] >= DEFAULT_CONFIG.training.batch_size == 32
        cim_kwargs = calls["build_cim_sampler"]
        assert cim_kwargs["task_name"] == "gpu_demand_forecast"
        assert cim_kwargs["wait"] is True
        assert cim_kwargs["interval"] == 6
        assert cim_kwargs["project_no"] == "<your-project-id>"
        assert cim_kwargs["save_dir"] == "/path/to/kaiwu-cache"
        assert cim_kwargs["precision"] == 8
        forwarded = {
            key: value for key, value in cim_kwargs.items() if key not in {"save_dir", "precision"}
        }
        bound = signature.bind(**forwarded)
        assert bound.arguments["task_name"] == "gpu_demand_forecast"
        for token in (
            "sample_with_kpp_sampler(",
            "decode_bits_to_demand(",
            "prepared.preprocessor.transform(raw_condition)",
            "model.conditioned_rbm",
        ):
            assert token in block, (readme_name, token)
        if reference_cim_kwargs is None:
            reference_cim_kwargs = dict(cim_kwargs)
        else:
            assert cim_kwargs == reference_cim_kwargs
    # Missing CIM task_name fails before constructing a solver; no real call.
    with pytest.raises(sampling.SamplingError, match="task_name"):
        sampling.build_cim_sampler()
    # Offline fixture check: README train_limit=32 yields one complete update
    # (default batch_size=32) before handing the fitted model to the CIM path.
    jobs_path, calendar_path, _ = _write_fixture_files(tmp_path)
    fixture_cfg = Config(
        gpu="A100-P00",
        data=DataConfig(
            bin_seconds=3600,
            calendar_anchor="2024-03-01 00:00:00",
            train_origins=(20, 55),
            validation_origins=(60, 68),
            qac_fit_origins=(60, 60),
            qac_embargo_origins=(61, 61),
            assessment_origins=(65, 68),
            test_origins=(73, 75),
        ),
        training=TrainingConfig(
            backend="gibbs",
            k=1,
            epochs=1,
            batch_size=32,
            learning_rate=0.05,
            seed=7,
        ),
        sampling=SamplingConfig(
            backend="gibbs",
            seed=11,
            gibbs=GibbsSamplingConfig(
                n_chains=2,
                samples_per_chain=2,
                burn_in=1,
                thinning=1,
            ),
            sa=SAConfig(calls_per_origin=1),
        ),
        calibration=CalibrationConfig(min_fit_pits=4),
    )
    result = run_demo(
        fixture_cfg,
        jobs_csv=jobs_path,
        calendar_csv=calendar_path,
        max_updates=1,
        train_limit=32,
        test_limit=1,
        verbose=False,
    )
    assert result["split_sizes"]["train"] == 32
    assert result["training"]["steps"] == 1
    assert result["training"]["planned_steps"] == 1
    assert math.isfinite(result["test_metrics"]["overall"]["crps"])
    # Execute the README CIM call path with a fake CIM solver only; KPP
    # construction/decoding remains real.
    class FakeCIMSampler:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.matrices = []

        def solve(self, matrix):
            self.matrices.append(np.asarray(matrix).copy())
            rng = np.random.default_rng(17)
            bits = rng.integers(0, 2, size=(4, matrix.shape[0] - 1))
            return np.column_stack([2.0 * bits - 1.0, np.ones(4)]).astype(float)

    class FakePrecision:
        def __init__(self, sampler, precision):
            self.sampler = sampler
            self.precision = precision

    constructed = []

    def fake_builder(**kwargs):
        sampler = FakeCIMSampler(**kwargs)
        constructed.append(sampler)
        return FakePrecision(sampler, kwargs.get("precision"))

    monkeypatch.setattr(sampling, "build_cim_sampler", fake_builder)
    model = result["model"]
    prepared = result["prepared"]
    origin = int(prepared.test.origins[0])
    raw_condition = data.build_series_condition(
        prepared.series, origin, prepared.profile.window
    )
    condition = prepared.preprocessor.transform(raw_condition)
    anchor = float(
        prepared.series.target[
            origin, prepared.series.gpu_order.index(prepared.profile.name)
        ]
    )
    sampler = sampling.build_cim_sampler(**reference_cim_kwargs)
    states = sampling.sample_with_kpp_sampler(model, condition, sampler.sampler)
    decoded = forecasting.decode_bits_to_demand(
        states[:, : model.num_visible], prepared.codec, anchor
    )
    assert decoded["values"].shape == (4, 4)
    assert torch.isfinite(states).all()
    assert torch.all((states == 0) | (states == 1))
    expected_matrix = model.conditioned_rbm(condition).get_ising_matrix()
    np.testing.assert_array_equal(constructed[0].matrices[0], expected_matrix)

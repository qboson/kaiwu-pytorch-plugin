#!/usr/bin/env python3
"""Run the KPP-native GPU demand forecasting example on local CSV data.

Workflow executed by :func:`run_demo`:

1. load local ``job_info_df.csv`` and ``china_2024_calendar.csv`` from explicit
   or default paths (optional ``node_info_df.csv`` is validated if supplied);
2. build six-GPU hourly demand/condition arrays and fit the Condition-R1
   standardizer and DDA-H codec on the complete Train origin range only;
3. train a ``ConditionalRBM`` with Gibbs CD-k or SA Visible-RB negative phases
   using KPP's energy-difference objective and plain PyTorch SGD;
4. forecast Test origins with conditional block Gibbs or Kaiwu SDK SA, decode
   physical demand PMFs, and report CRPS/MAE/interval metrics;
5. optionally fit QAC on ``qac_fit`` and report uncalibrated/calibrated
   Assessment and Test metrics when ``--calibrate`` is enabled.

Reference defaults use 10 epochs, batch size 32, 32 chains x 64 samples Gibbs
prediction, or 64 calls x 32 samples SA prediction (2,048 samples per origin).
Bounded validation can pass explicit update/origin/call limits; result metadata
and the printed summary label such runs as reduced/custom rather than reference
defaults. This script reads local business files and never writes raw data,
derived arrays, or trained models into the repository.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gpu_forecasting import sampling, training
from gpu_forecasting.config import (
    DEFAULT_CONFIG,
    GPU_ORDER,
    Config,
    TrainingConfig,
)
from gpu_forecasting.data import (
    DataError,
    load_hourly_data,
    prepare_real_data,
)
from gpu_forecasting.forecasting import (
    ForecastError,
    predict_bundle,
    score_forecasts,
)
from gpu_forecasting.metrics import MetricError
from gpu_forecasting.model import ConditionalRBM
from gpu_forecasting.training import TrainingError
from gpu_forecasting.utils import (
    CalibrationError,
    calibrate_pmf,
    fit_qac_from_observations,
)

EXAMPLE_ROOT = Path(__file__).resolve().parent
# Default local paths (git-ignored data directory); CLI flags override both.
DEFAULT_JOBS_CSV = EXAMPLE_ROOT / "data" / "raw" / "job_info_df.csv"
DEFAULT_CALENDAR_CSV = EXAMPLE_ROOT / "data" / "china_2024_calendar.csv"


def _calibrate_predictions(predictions, fitted_map, mass_atol: float) -> list[dict]:
    """Apply a fitted QAC map to every horizon PMF in predictions.

    Each prediction dictionary is copied; every per-horizon ``(atoms, pmf)``
    pair is calibrated with :func:`utils.calibrate_pmf` using the fitted map's
    fixed nodes/values. Physical atom support is preserved and metadata is
    marked ``calibrated=True`` with the calibration algorithm id.

    Args:
        predictions (list[dict]): Prediction dictionaries containing four
            ``(atoms, pmf)`` pairs each.
        fitted_map (dict): Fitted QAC map with ``nodes``, ``values``, and
            ``algorithm_id``.
        mass_atol (float): Allowed mass-conservation tolerance passed to
            :func:`utils.calibrate_pmf`.

    Returns:
        list[dict]: New prediction dictionaries with calibrated PMFs and
        updated metadata (inputs are not mutated).
    """
    calibrated = []
    for prediction in predictions:
        pmfs = []
        for atoms, pmf in prediction["pmfs"]:
            new_atoms, new_pmf, _ = calibrate_pmf(
                pmf,
                atoms,
                fitted_map["nodes"],
                fitted_map["values"],
                mass_atol=mass_atol,
            )
            pmfs.append((new_atoms, new_pmf))
        copied = dict(prediction)
        copied["pmfs"] = pmfs
        copied["meta"] = {
            **prediction["meta"],
            "calibrated": True,
            "calibration_algorithm": fitted_map["algorithm_id"],
        }
        calibrated.append(copied)
    return calibrated


def _configured_split_sizes(cfg: Config) -> dict[str, int]:
    """Return full origin counts implied by configured inclusive ranges.

    Inclusive bounds ``(start, end)`` contain ``end - start + 1`` origins.
    These counts describe the configuration before any explicit per-split
    origin limits are applied.
    """
    data = cfg.data
    return {
        "train": int(data.train_origins[1] - data.train_origins[0] + 1),
        "validation": int(data.validation_origins[1] - data.validation_origins[0] + 1),
        "qac_fit": int(data.qac_fit_origins[1] - data.qac_fit_origins[0] + 1),
        "assessment": int(data.assessment_origins[1] - data.assessment_origins[0] + 1),
        "test": int(data.test_origins[1] - data.test_origins[0] + 1),
    }


def run_demo(
    config: Config | None = None,
    *,
    jobs_csv=None,
    calendar_csv=None,
    node_info_csv=None,
    max_updates: int | None = None,
    train_limit: int | None = None,
    validation_limit: int | None = None,
    qac_fit_limit: int | None = None,
    assessment_limit: int | None = None,
    test_limit: int | None = None,
    calibrate: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute real-data load -> train -> forecast -> evaluate.

    Configuration is passed through one :class:`Config` object: model width and
    initialization, data ranges, training backend/budget, prediction backend
    and sampler settings, and optional QAC parameters. Explicit limit arguments
    only subsample split bundles or cap updates/calls for bounded validation;
    scaler and codec fitting always uses the complete configured Train range.

    Args:
        config (Config, optional): Complete configuration; defaults to
            ``DEFAULT_CONFIG`` with reference training/sampling defaults.
        jobs_csv (str | Path, optional): Local raw job CSV; defaults to
            ``example/gpu_demand_forecasting/data/raw/job_info_df.csv``.
        calendar_csv (str | Path, optional): Local calendar CSV; defaults to
            ``example/gpu_demand_forecasting/data/china_2024_calendar.csv``.
        node_info_csv (str | Path, optional): Optional node-info CSV validated
            for input completeness but not used in target/condition formulas.
        max_updates (int | None): Explicit positive cap on training updates.
        train_limit (int | None): Explicit positive cap on training origins.
        validation_limit (int | None): Explicit positive cap on Validation.
        qac_fit_limit (int | None): Explicit positive cap on QAC Fit origins.
        assessment_limit (int | None): Explicit positive cap on Assessment.
        test_limit (int | None): Explicit positive cap on Test origins.
        calibrate (bool): Fit QAC on ``qac_fit`` and report calibrated
            Assessment/Test metrics.
        verbose (bool): Print a compact summary to stdout.

    Returns:
        dict[str, Any]: Configuration/profile, selected and configured split
        sizes, data identity, codec support, protocol/reduced-mode metadata,
        training metadata, Test metrics and output diagnostics, optional QAC
        results, trained model, and prepared data bundles.

    Raises:
        DataError: If local data files are missing/malformed or ranges fail.
        TrainingError: If training configuration/inputs/SA calls fail.
        ForecastError: If prediction or SA prediction fails.
        CalibrationError: If optional QAC fitting/application fails.
        ValueError: If ``max_updates`` is not a positive integer or None.
    """
    cfg = config or DEFAULT_CONFIG
    # Resolve explicit path arguments against the example's ignored data/
    # defaults; no network access or file writing occurs here.
    resolved_jobs = DEFAULT_JOBS_CSV if jobs_csv is None else jobs_csv
    resolved_calendar = DEFAULT_CALENDAR_CSV if calendar_csv is None else calendar_csv
    if max_updates is not None and (
        isinstance(max_updates, bool) or not isinstance(max_updates, int) or max_updates < 1
    ):
        raise ValueError("max_updates must be a positive integer or None")
    series = load_hourly_data(
        resolved_jobs,
        resolved_calendar,
        node_info_csv=node_info_csv,
        bin_seconds=cfg.data.bin_seconds,
        anchor=cfg.data.calendar_anchor,
    )
    prepared = prepare_real_data(
        series,
        cfg,
        train_limit=train_limit,
        validation_limit=validation_limit,
        qac_fit_limit=qac_fit_limit,
        assessment_limit=assessment_limit,
        test_limit=test_limit,
    )
    # Initialize the CPU model under a forked RNG so caller torch RNG state is
    # left unchanged; training seed controls initialization/ordering/sampling.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(cfg.training.seed))
        model = ConditionalRBM(
            cfg.model.visible_dim,
            cfg.model.hidden_dim,
            cfg.condition_dim,
            init_scale=cfg.model.init_scale,
            device=torch.device("cpu"),
        )

    training_result = training.train_model(
        model,
        prepared.train.bits,
        prepared.train.conditions,
        cfg.training,
        sampling_config=cfg.sampling,
        gpu=cfg.gpu,
        max_updates=max_updates,
    )
    # Forecast every selected Test origin with the configured prediction
    # backend and score four-horizon marginal PMFs against raw Test targets.
    test_predictions = predict_bundle(
        model,
        prepared.test,
        prepared.codec,
        cfg.sampling,
        gpu=cfg.gpu,
        training_seed=cfg.training.seed,
    )
    test_metrics = score_forecasts(test_predictions, prepared.test.targets)
    # Summarize basic output sanity (sample counts, PMF mass, finite range) for
    # the printed summary and result metadata.
    max_mass_error = 0.0
    all_values_finite = True
    min_value = float("inf")
    max_value = float("-inf")
    sample_counts = set()
    for prediction in test_predictions:
        sample_counts.add(int(prediction["bits"].shape[0]))
        for _, pmf in prediction["pmfs"]:
            max_mass_error = max(max_mass_error, abs(float(pmf.sum()) - 1.0))
        values = prediction["values"]
        all_values_finite = all_values_finite and bool(np.all(np.isfinite(values)))
        min_value = min(min_value, float(np.min(values)))
        max_value = max(max_value, float(np.max(values)))
    test_output_diagnostics = {
        "n_origins": len(test_predictions),
        "n_samples_per_origin": sorted(sample_counts),
        "max_pmf_mass_error": float(max_mass_error),
        "all_values_finite": bool(all_values_finite),
        "min_value": float(min_value),
        "max_value": float(max_value),
        "first_prediction_meta": test_predictions[0]["meta"],
    }

    # Record whether the run used reference defaults and which explicit limits
    # were supplied; any override marks the run as reduced/custom validation.
    limit_kwargs = {
        "train_limit": train_limit,
        "validation_limit": validation_limit,
        "qac_fit_limit": qac_fit_limit,
        "assessment_limit": assessment_limit,
        "test_limit": test_limit,
    }
    configured_sizes = _configured_split_sizes(cfg)
    split_sizes = {
        "train": int(prepared.train.origins.size),
        "validation": int(prepared.validation.origins.size),
        "qac_fit": int(prepared.qac_fit.origins.size),
        "assessment": int(prepared.assessment.origins.size),
        "test": int(prepared.test.origins.size),
    }
    training_default = (
        cfg.training == TrainingConfig()
        and max_updates is None
        and split_sizes["train"] == configured_sizes["train"]
    )
    prediction_default = bool(cfg.sampling.is_frozen_protocol)
    reduced_validation = bool(
        not training_default
        or not prediction_default
        or any(value is not None for value in limit_kwargs.values())
    )
    protocol = {
        "training_backend": cfg.training.backend,
        "prediction_backend": cfg.sampling.backend,
        "training_mode": "frozen_default" if training_default else "custom_or_reduced",
        "prediction_mode": "frozen_default" if prediction_default else "custom_or_reduced",
        "reduced_validation": reduced_validation,
        "max_updates": max_updates,
        "limits": limit_kwargs,
        "frozen_training_defaults": {
            "epochs": TrainingConfig().epochs,
            "batch_size": TrainingConfig().batch_size,
            "k": TrainingConfig().k,
            "learning_rate": TrainingConfig().learning_rate,
        },
        "configured_prediction_samples_per_origin": cfg.sampling.total_samples,
        "frozen_prediction_samples_per_origin": 2048,
    }

    result: dict[str, Any] = {
        "config": cfg,
        "profile": prepared.profile,
        "split_sizes": split_sizes,
        "configured_split_sizes": configured_sizes,
        "data_identity": prepared.identity,
        "codec_support": {
            "low": [int(x) for x in prepared.codec.centres[:, 0]],
            "high": [int(x) for x in prepared.codec.centres[:, -1]],
        },
        "protocol": protocol,
        "training": training_result,
        "test_metrics": test_metrics,
        "test_output_diagnostics": test_output_diagnostics,
        "calibration": None,
        "model": model,
        "prepared": prepared,
    }

    if calibrate:
        # QAC fitting: forecast qac_fit origins and collect one (atoms, pmf) /
        # observation pair per horizon; Assessment remains evaluation-only.
        qac_predictions = predict_bundle(
            model,
            prepared.qac_fit,
            prepared.codec,
            cfg.sampling,
            gpu=cfg.gpu,
            training_seed=cfg.training.seed,
        )
        pairs = []
        observations = []
        for index, prediction in enumerate(qac_predictions):
            for horizon in range(prepared.qac_fit.targets.shape[1]):
                pairs.append(prediction["pmfs"][horizon])
                observations.append(float(prepared.qac_fit.targets[index, horizon]))
        fitted_map = fit_qac_from_observations(
            pairs,
            observations,
            config=cfg.calibration,
        )
        # Evaluate Assessment before and after applying the fitted map, and
        # report Test metrics after applying the same fitted map.
        assessment_predictions = predict_bundle(
            model,
            prepared.assessment,
            prepared.codec,
            cfg.sampling,
            gpu=cfg.gpu,
            training_seed=cfg.training.seed,
        )
        assessment_metrics = score_forecasts(
            assessment_predictions, prepared.assessment.targets
        )
        calibrated_assessment = _calibrate_predictions(
            assessment_predictions, fitted_map, cfg.calibration.mass_atol
        )
        calibrated_assessment_metrics = score_forecasts(
            calibrated_assessment, prepared.assessment.targets
        )
        calibrated_test = _calibrate_predictions(
            test_predictions, fitted_map, cfg.calibration.mass_atol
        )
        calibrated_test_metrics = score_forecasts(
            calibrated_test, prepared.test.targets
        )
        result["calibration"] = {
            "fitted_map": fitted_map,
            "qac_fit_origins": int(prepared.qac_fit.origins.size),
            "assessment_origins": int(prepared.assessment.origins.size),
            "test_origins": int(prepared.test.origins.size),
            "qac_fit_prediction_mode": (
                "frozen_default" if prediction_default else "custom_or_reduced"
            ),
            "assessment_metrics": assessment_metrics,
            "calibrated_assessment_metrics": calibrated_assessment_metrics,
            "calibrated_test_metrics": calibrated_test_metrics,
        }

    if verbose:
        _print_summary(result)
    return result


def _print_summary(result: dict[str, Any]) -> None:
    """Print a compact human-readable run summary.

    Prints profile/window/data hours, selected origin counts, scaler/codec fit
    sizes and anchor rule, backend/protocol-mode labels, codec support bounds,
    training step/loss/SA counts, per-horizon and overall Test metrics (CRPS,
    MAE, PICP80, IS80, Width80 in GCU/dimensionless), output diagnostics, and
    optional calibrated Assessment/Test summaries.
    """
    split = result["split_sizes"]
    protocol = result["protocol"]
    training_info = result["training"]
    print("KPP-native ConditionalRBM real-data GPU demand forecast")
    print(
        f"profile={result['profile'].name} window={result['profile'].window} "
        f"condition_dim={result['profile'].condition_dim} "
        f"data_hours={result['data_identity']['n_hours']}"
    )
    print(
        f"origins: train={split['train']} validation={split['validation']} "
        f"qac_fit={split['qac_fit']} assessment={split['assessment']} "
        f"test={split['test']}"
    )
    print(
        f"fit: scaler={result['data_identity']['preprocessor_fit_count']} "
        f"codec={result['data_identity']['codec_fit_count']} train origins; "
        f"anchor_rule={result['data_identity']['anchor_rule']}"
    )
    print(
        f"backends: train={protocol['training_backend']} "
        f"predict={protocol['prediction_backend']}; "
        f"protocol_mode: train={protocol['training_mode']} "
        f"predict={protocol['prediction_mode']} "
        f"reduced_validation={protocol['reduced_validation']}"
    )
    print(
        f"codec support: low={result['codec_support']['low']} "
        f"high={result['codec_support']['high']}"
    )
    print(
        f"training: steps={training_info['steps']} "
        f"planned_steps={training_info['planned_steps']} "
        f"final_loss={training_info['final_loss']:.6f} "
        f"sa_calls={training_info['sa_calls']}"
    )
    print(f"test metrics (backend={protocol['prediction_backend']}):")
    header = "  horizon      CRPS       MAE    PICP80      IS80   Width80"
    print(header)
    for index, metrics in enumerate(result["test_metrics"]["per_horizon"], start=1):
        print(
            f"  H{index:<9} {metrics['crps']:9.4f} {metrics['mae']:9.4f} "
            f"{metrics['picp80']:9.4f} {metrics['is80']:9.4f} "
            f"{metrics['width80']:9.4f}"
        )
    overall = result["test_metrics"]["overall"]
    print(
        f"  overall   {overall['crps']:9.4f} {overall['mae']:9.4f} "
        f"{overall['picp80']:9.4f} {overall['is80']:9.4f} "
        f"{overall['width80']:9.4f}"
    )
    diagnostics = result["test_output_diagnostics"]
    print(
        f"test output: origins={diagnostics['n_origins']} "
        f"samples_per_origin={diagnostics['n_samples_per_origin']} "
        f"max_pmf_mass_error={diagnostics['max_pmf_mass_error']:.3e} "
        f"finite={diagnostics['all_values_finite']} "
        f"value_range=[{diagnostics['min_value']:.4f},{diagnostics['max_value']:.4f}]"
    )
    if result["calibration"] is not None:
        calibration = result["calibration"]
        fitted = calibration["fitted_map"]
        assessment = calibration["calibrated_assessment_metrics"]["overall"]
        calibrated_test = calibration["calibrated_test_metrics"]["overall"]
        print(
            f"QAC calibration ({fitted['algorithm_id']}, "
            f"fit_pits={fitted['n_fit_pits']}, "
            f"fit_origins={calibration['qac_fit_origins']}):"
        )
        print(
            "  Assessment calibrated overall: "
            f"CRPS={assessment['crps']:.4f} MAE={assessment['mae']:.4f} "
            f"PICP80={assessment['picp80']:.4f} "
            f"IS80={assessment['is80']:.4f}"
        )
        print(
            "  Test calibrated overall: "
            f"CRPS={calibrated_test['crps']:.4f} "
            f"MAE={calibrated_test['mae']:.4f} "
            f"PICP80={calibrated_test['picp80']:.4f} "
            f"IS80={calibrated_test['is80']:.4f}"
        )


def _build_config(args: argparse.Namespace) -> Config:
    """Build a Config from parsed CLI arguments without hidden overrides.

    CLI values are applied on top of ``DEFAULT_CONFIG`` using
    ``dataclasses.replace``: training backend/k/epochs/batch size, prediction
    backend, optional shared seed override (applies to both training and
    sampling configs), and optional SA ``calls_per_origin`` override. Omitted
    flags leave reference defaults intact.
    """
    training_cfg = replace(
        DEFAULT_CONFIG.training,
        backend=args.train_backend,
        k=args.k,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    sampling_cfg = DEFAULT_CONFIG.sampling
    if args.sa_prediction_calls is not None:
        sampling_cfg = replace(
            sampling_cfg,
            sa=replace(
                sampling_cfg.sa, calls_per_origin=int(args.sa_prediction_calls)
            ),
        )
    sampling_cfg = replace(sampling_cfg, backend=args.predict_backend)
    if args.seed is not None:
        training_cfg = replace(training_cfg, seed=int(args.seed))
        sampling_cfg = replace(sampling_cfg, seed=int(args.seed))
    return replace(
        DEFAULT_CONFIG,
        gpu=args.gpu,
        training=training_cfg,
        sampling=sampling_cfg,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser with explicit paths and limits."""
    parser = argparse.ArgumentParser(description=__doc__)
    # Input paths and optional node-inventory validation path.
    parser.add_argument(
        "--jobs-csv",
        default=str(DEFAULT_JOBS_CSV),
        help="Local raw job_info_df.csv path",
    )
    parser.add_argument(
        "--calendar-csv",
        default=str(DEFAULT_CALENDAR_CSV),
        help="Local china_2024_calendar.csv path",
    )
    parser.add_argument(
        "--node-info-csv",
        default=None,
        help="Optional local node_info_df.csv path (validated, not used in formulas)",
    )
    # Model/backend selection options.
    parser.add_argument(
        "--gpu",
        choices=list(GPU_ORDER),
        default=DEFAULT_CONFIG.gpu,
        help="Canonical GPU stream to train and forecast",
    )
    parser.add_argument(
        "--train-backend",
        choices=("gibbs", "sa"),
        default=DEFAULT_CONFIG.training.backend,
        help="Training negative-phase backend",
    )
    parser.add_argument(
        "--predict-backend",
        choices=("gibbs", "sa"),
        default=DEFAULT_CONFIG.sampling.backend,
        help="Prediction sampling backend",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_CONFIG.training.epochs,
        help="Training epochs (default: frozen 10)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_CONFIG.training.batch_size,
        help="Training batch size (default: frozen 32)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_CONFIG.training.k,
        help="Gibbs CD-k transitions (default: frozen 5)",
    )
    # Optimization and bounded-run limits (all default to None = reference).
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override training and sampling inference seeds together; omit for defaults",
    )
    parser.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Explicit positive cap on total training updates for bounded validation",
    )
    parser.add_argument(
        "--max-train-origins",
        type=int,
        default=None,
        help="Explicit cap on train origins used for updates (scaler/codec still fit full Train)",
    )
    parser.add_argument(
        "--max-validation-origins",
        type=int,
        default=None,
        help="Explicit cap on Validation origins",
    )
    parser.add_argument(
        "--max-qac-fit-origins",
        type=int,
        default=None,
        help="Explicit cap on QAC Fit origins",
    )
    parser.add_argument(
        "--max-assessment-origins",
        type=int,
        default=None,
        help="Explicit cap on Assessment origins",
    )
    parser.add_argument(
        "--max-test-origins",
        type=int,
        default=None,
        help="Explicit cap on Test origins",
    )
    parser.add_argument(
        "--sa-prediction-calls",
        type=int,
        default=None,
        help="Explicit SA prediction calls per origin override (default: frozen 64)",
    )
    # Optional marginal QAC calibration path.
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Fit QAC on qac_fit origins and report calibrated assessment/test metrics",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns 0 on success and 2 on input/domain errors.

    Builds a config from parsed flags, runs :func:`run_demo`, and catches
    data/training/sampling/forecast/calibration/metric/value errors to print a
    concise ``[ERROR]`` line and return status 2.
    """
    args = build_parser().parse_args(argv)
    try:
        cfg = _build_config(args)
        run_demo(
            cfg,
            jobs_csv=args.jobs_csv,
            calendar_csv=args.calendar_csv,
            node_info_csv=args.node_info_csv,
            max_updates=args.max_updates,
            train_limit=args.max_train_origins,
            validation_limit=args.max_validation_origins,
            qac_fit_limit=args.max_qac_fit_origins,
            assessment_limit=args.max_assessment_origins,
            test_limit=args.max_test_origins,
            calibrate=bool(args.calibrate),
            verbose=True,
        )
    except (
        DataError,
        TrainingError,
        sampling.SamplingError,
        ForecastError,
        CalibrationError,
        MetricError,
        ValueError,
    ) as exc:
        print(f"[ERROR] {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

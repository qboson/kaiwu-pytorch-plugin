#!/usr/bin/env python3
"""Run the complete synthetic KPP-native forecasting example.

No external data, pretrained model or Kaiwu license is required. The default
run trains a ConditionalRBM with KPP's objective and conditional block Gibbs,
predicts per-horizon demand distributions on a held-out synthetic test split,
and compares them with a minimal Persistence baseline. Pass ``--calibrate`` to
also fit the compact QAC marginal map on validation origins and report the
calibrated test scores. The returned dictionary includes the trained ``model``
and ``prepared`` synthetic data for optional downstream sampling.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Any

import torch

from gpu_forecasting.baselines import PersistenceBaseline
from gpu_forecasting.calibration import (
    calibrate_pmf,
    fit_qac_from_observations,
)
from gpu_forecasting.config import DEFAULT_CONFIG, Config
from gpu_forecasting.data import prepare_synthetic_data
from gpu_forecasting.forecasting import (
    predict_bundle,
    score_forecasts,
)
from gpu_forecasting.model import ConditionalRBM
from gpu_forecasting.training import train_cd_k


def _calibrate_predictions(predictions, fitted_map, mass_atol: float) -> list[dict]:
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


def run_demo(
    config: Config | None = None,
    *,
    calibrate: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute synthetic data -> train -> Gibbs predict -> evaluate."""
    cfg = config or DEFAULT_CONFIG
    prepared = prepare_synthetic_data(cfg)
    # Fork the global RNG so model initialization is deterministic without
    # changing the caller's random state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(cfg.training.seed))
        model = ConditionalRBM(
            cfg.model.visible_dim,
            cfg.model.hidden_dim,
            cfg.condition_dim,
            init_scale=cfg.model.init_scale,
            device=torch.device("cpu"),
        )

    training = train_cd_k(
        model,
        torch.from_numpy(prepared.train.bits),
        torch.from_numpy(prepared.train.conditions),
        cfg.training,
    )

    test_predictions = predict_bundle(
        model,
        prepared.test,
        prepared.codec,
        cfg.sampling,
        seed=cfg.sampling.seed,
    )
    test_metrics = score_forecasts(test_predictions, prepared.test.targets)

    baseline = PersistenceBaseline.fit_from_bundle(prepared.train)
    persistence_predictions = baseline.forecast_bundle(prepared.test)
    persistence_metrics = score_forecasts(
        persistence_predictions, prepared.test.targets
    )

    result: dict[str, Any] = {
        "config": cfg,
        "profile": prepared.profile,
        "split_sizes": {
            "train": int(prepared.train.origins.size),
            "validation": int(prepared.validation.origins.size),
            "test": int(prepared.test.origins.size),
        },
        "codec_support": {
            "low": [int(x) for x in prepared.codec.centres[:, 0]],
            "high": [int(x) for x in prepared.codec.centres[:, -1]],
        },
        "training": training,
        "test_metrics": test_metrics,
        "persistence_metrics": persistence_metrics,
        "calibration": None,
        "model": model,
        "prepared": prepared,
    }

    if calibrate:
        validation_predictions = predict_bundle(
            model,
            prepared.validation,
            prepared.codec,
            cfg.sampling,
            seed=cfg.sampling.seed + 1,
        )
        pairs = []
        observations = []
        for index, prediction in enumerate(validation_predictions):
            for horizon in range(prepared.validation.targets.shape[1]):
                pairs.append(prediction["pmfs"][horizon])
                observations.append(
                    float(prepared.validation.targets[index, horizon])
                )
        fitted_map = fit_qac_from_observations(
            pairs,
            observations,
            config=cfg.calibration,
        )
        calibrated_predictions = _calibrate_predictions(
            test_predictions,
            fitted_map,
            cfg.calibration.mass_atol,
        )
        calibrated_metrics = score_forecasts(
            calibrated_predictions, prepared.test.targets
        )
        result["calibration"] = {
            "fitted_map": fitted_map,
            "test_metrics": calibrated_metrics,
        }

    if verbose:
        _print_summary(result)
    return result


def _print_summary(result: dict[str, Any]) -> None:
    split = result["split_sizes"]
    print("KPP-native ConditionalRBM synthetic GPU demand forecast")
    print(
        f"profile={result['profile'].name} window={result['profile'].window} "
        f"condition_dim={result['profile'].condition_dim}"
    )
    print(
        f"origins: train={split['train']} validation={split['validation']} "
        f"test={split['test']}"
    )
    print(
        f"codec support: low={result['codec_support']['low']} "
        f"high={result['codec_support']['high']}"
    )
    print(
        f"training: steps={result['training']['steps']} "
        f"final_loss={result['training']['final_loss']:.6f}"
    )
    print("test metrics (default conditional Gibbs):")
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
    persistence = result["persistence_metrics"]["overall"]
    print(
        "Persistence overall: "
        f"CRPS={persistence['crps']:.4f} MAE={persistence['mae']:.4f} "
        f"PICP80={persistence['picp80']:.4f} IS80={persistence['is80']:.4f} "
        f"Width80={persistence['width80']:.4f}"
    )
    if result["calibration"] is not None:
        calibrated = result["calibration"]["test_metrics"]["overall"]
        fitted = result["calibration"]["fitted_map"]
        print(
            f"QAC calibration ({fitted['algorithm_id']}, "
            f"fit_pits={fitted['n_fit_pits']}) test overall: "
            f"CRPS={calibrated['crps']:.4f} MAE={calibrated['mae']:.4f} "
            f"PICP80={calibrated['picp80']:.4f} "
            f"IS80={calibrated['is80']:.4f}"
        )


def _build_config(args: argparse.Namespace) -> Config:
    training = replace(DEFAULT_CONFIG.training, epochs=args.epochs)
    sampling = replace(
        DEFAULT_CONFIG.sampling, samples_per_chain=args.samples
    )
    data = replace(
        DEFAULT_CONFIG.data,
        max_test_origins=args.test_origins,
        max_validation_origins=args.validation_origins,
    )
    if args.seed is not None:
        # Explicit --seed overrides all three stochastic configuration seeds;
        # omitting it preserves each component's own default seed.
        training = replace(training, seed=int(args.seed))
        sampling = replace(sampling, seed=int(args.seed))
        data = replace(data, seed=int(args.seed))
    return replace(
        DEFAULT_CONFIG,
        training=training,
        sampling=sampling,
        data=data,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "override the data, training and sampling seeds with one value; "
            "omit to keep each configuration default"
        ),
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG.training.epochs)
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_CONFIG.sampling.samples_per_chain,
        help="Gibbs samples retained per chain",
    )
    parser.add_argument(
        "--test-origins",
        type=int,
        default=DEFAULT_CONFIG.data.max_test_origins,
    )
    parser.add_argument(
        "--validation-origins",
        type=int,
        default=DEFAULT_CONFIG.data.max_validation_origins,
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="fit QAC on validation origins and report calibrated test scores",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.epochs < 1 or args.samples < 1 or args.test_origins < 1:
        raise SystemExit("epochs, samples and test-origins must be positive")
    if args.validation_origins < 1:
        raise SystemExit("validation-origins must be positive")
    if args.seed is not None and args.seed < 0:
        raise SystemExit("seed must be non-negative")
    cfg = _build_config(args)
    run_demo(cfg, calibrate=bool(args.calibrate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

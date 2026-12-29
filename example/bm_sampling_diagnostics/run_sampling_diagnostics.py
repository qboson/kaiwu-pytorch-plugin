#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exact-enumeration diagnostics for KPP Boltzmann-machine sampling.

The example compares the samples returned by KPP's public interfaces with the
exact Boltzmann distribution of an eight-spin model.  It can be run from the
repository root:

    python example/bm_sampling_diagnostics/run_sampling_diagnostics.py

Only classical, local computation is involved.  The example does not claim a
quantum advantage and does not describe the chosen SA schedule as a KPP
default.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, pstdev
import sys
from typing import Sequence

import numpy as np
import torch

from kaiwu.classical import SimulatedAnnealingOptimizer
from kaiwu.torch_plugin import BoltzmannMachine


NUM_NODES = 8
NUM_STATES = 1 << NUM_NODES

# Explicit, fixed SA schedule used by this example.  These are not KPP
# defaults: a solver is a general-purpose optimizer, not a promise of exact
# i.i.d. draws from the Boltzmann distribution.
SA_INITIAL_TEMPERATURE = 2.0
SA_ALPHA = 0.95
SA_CUTOFF_TEMPERATURE = 0.001
SA_ITERATIONS_PER_T = 10

DEFAULT_ENERGY_SCALES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
DEFAULT_CALIBRATION_SEEDS = (1000, 2000, 3000)
DEFAULT_VALIDATION_SEEDS = (7000, 8000, 9000)
KL_SMOOTHING = 0.5
MAX_BETA = 20.0

_AGGREGATED_KEYS = (
    "n",
    "coverage",
    "tv",
    "kl_p_q_smoothed",
    "mean_energy",
    "energy_bias",
    "beta_eff",
    "unique",
)


def build_toy_model(
    seed: int = 42, energy_scale: float = 1.0
) -> BoltzmannMachine:
    """Build the fixed eight-spin CPU model with an optional energy scale.

    Multiplying both parameter groups by ``s`` multiplies every Hamiltonian
    value by ``s``.  Thus ``s`` is an inverse-temperature factor relative to
    the target model (whose exact distribution uses ``s = 1``).
    """
    if not math.isfinite(energy_scale) or energy_scale <= 0:
        raise ValueError("energy_scale must be positive and finite")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    raw = torch.randn((NUM_NODES, NUM_NODES), generator=generator) * 0.4
    coupling = torch.triu(raw, diagonal=1)
    coupling = coupling + coupling.t()
    bias = torch.randn(NUM_NODES, generator=generator)
    coupling = coupling * float(energy_scale)
    bias = bias * float(energy_scale)
    if not (torch.isfinite(coupling).all() and torch.isfinite(bias).all()):
        raise ValueError("energy_scale must produce finite model parameters")
    return BoltzmannMachine(
        NUM_NODES,
        quadratic_coef=coupling,
        linear_bias=bias,
        device="cpu",
    )


def make_sa_sampler(size_limit: int, seed: int) -> SimulatedAnnealingOptimizer:
    """Construct the explicit SA optimizer used by the example."""
    if size_limit <= 0:
        raise ValueError("size_limit must be positive")
    return SimulatedAnnealingOptimizer(
        initial_temperature=SA_INITIAL_TEMPERATURE,
        alpha=SA_ALPHA,
        cutoff_temperature=SA_CUTOFF_TEMPERATURE,
        iterations_per_t=SA_ITERATIONS_PER_T,
        size_limit=int(size_limit),
        rand_seed=int(seed),
    )


def enumerate_exact(
    model: BoltzmannMachine,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return all states, their energies, and the exact Boltzmann law.

    The construction uses the same Hamiltonian as ``BoltzmannMachine.forward``
    for the upper-triangular convention documented by KPP, evaluated in
    float64 for a stable numerical reference.
    """
    num_nodes = int(model.num_nodes)
    states = (
        (
            np.arange(1 << num_nodes, dtype=np.int64)[:, None]
            >> np.arange(num_nodes - 1, -1, -1, dtype=np.int64)
        )
        & 1
    ).astype(np.float64)
    with torch.no_grad():
        coupling = (
            model.symmetrized_quadratic_coef()
            .detach()
            .to(torch.float64)
            .cpu()
            .numpy()
        )
        bias = model.linear_bias.detach().to(torch.float64).cpu().numpy()
    energies = -(states @ bias + 0.5 * np.sum((states @ coupling) * states, axis=1))
    log_weights = -energies - np.max(-energies)
    probabilities = np.exp(log_weights)
    probabilities /= probabilities.sum()
    return states.astype(np.uint8), energies.astype(np.float64), probabilities


def _binary_rows(bits: np.ndarray, num_nodes: int) -> np.ndarray:
    """Validate decoded states before converting them to integer bit rows."""
    bits = np.asarray(bits)
    if bits.ndim != 2 or bits.shape[1] != num_nodes:
        raise ValueError(f"samples must have shape (batch, {num_nodes})")
    if not np.isin(bits, (0, 1)).all():
        raise ValueError("samples must be binary 0/1 states")
    return bits.astype(np.int64, copy=False)


def _bits_to_indices(bits: np.ndarray) -> np.ndarray:
    """Encode binary rows in the same bit order as the exact enumeration."""
    num_nodes = bits.shape[1]
    weights = np.asarray(1 << np.arange(num_nodes - 1, -1, -1), dtype=np.int64)
    return bits @ weights


def effective_beta(
    energies: np.ndarray, target_energy: float, *, max_beta: float = MAX_BETA
) -> float:
    """Find beta whose exact Boltzmann mean energy matches the observed mean.

    ``beta = 1`` is the target temperature.  A value above one indicates that
    the empirical pool is colder (more concentrated on low-energy states)
    than the target distribution.  The search is clipped to
    ``[0, max_beta]`` so a deterministic ground-state pool stays a finite,
    serializable diagnostic.
    """
    energies = np.asarray(energies, dtype=np.float64)
    shift = float(energies.min())

    def mean_at(beta: float) -> float:
        weights = np.exp(-beta * (energies - shift))
        weights /= weights.sum()
        return float(weights @ energies)

    if target_energy >= mean_at(0.0):
        return 0.0
    if target_energy <= mean_at(max_beta):
        return float(max_beta)
    low, high = 0.0, float(max_beta)
    for _ in range(80):
        middle = 0.5 * (low + high)
        if mean_at(middle) > target_energy:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def distribution_metrics(
    samples: np.ndarray,
    energies: np.ndarray,
    probabilities: np.ndarray,
    *,
    smoothing: float = KL_SMOOTHING,
) -> dict[str, float]:
    """Compare empirical bit samples with an exact distribution.

    Metrics:

    * ``coverage``: exact probability mass of states seen at least once.
    * ``tv``: total-variation distance ``0.5 * sum(abs(p - q))``.
    * ``kl_p_q_smoothed``: ``KL(p || q)`` after adding ``smoothing`` to every
      state count; the additive floor is reported explicitly because raw
      empirical ``q`` is zero on unseen states.
    * ``energy_bias``: absolute difference between sampled and exact mean
      energy; ``mean_energy`` keeps its sign.
    * ``beta_eff``: exact-energy-matched inverse temperature (target 1.0).

    Every returned solver output is treated as one sample.  Duplicate rows are
    retained: they carry real probability mass and must not be deduplicated.
    """
    samples = np.asarray(samples)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    energies = np.asarray(energies, dtype=np.float64)
    if probabilities.ndim != 1 or energies.shape != probabilities.shape or samples.ndim != 2:
        raise ValueError("incompatible sample, energy, or probability shape")
    num_states = len(probabilities)
    num_nodes = samples.shape[1]
    if num_states != (1 << num_nodes):
        raise ValueError("sample width does not match the exact state space")
    if samples.shape[0] == 0:
        raise ValueError("at least one sample is required")
    indices = _bits_to_indices(_binary_rows(samples, num_nodes))
    counts = np.bincount(indices, minlength=num_states).astype(np.float64)
    n = int(counts.sum())
    q = counts / n
    covered = counts > 0
    smoothed = (counts + smoothing) / (n + smoothing * num_states)
    positive_p = probabilities > 0
    kl_p_q = float(
        np.sum(
            probabilities[positive_p]
            * np.log(probabilities[positive_p] / smoothed[positive_p])
        )
    )
    mean_energy = float(q @ energies)
    exact_mean_energy = float(probabilities @ energies)
    return {
        "n": float(n),
        "coverage": float(min(1.0, probabilities[covered].sum())),
        "tv": float(0.5 * np.abs(probabilities - q).sum()),
        "kl_p_q_smoothed": kl_p_q,
        "mean_energy": mean_energy,
        "energy_bias": abs(mean_energy - exact_mean_energy),
        "beta_eff": effective_beta(energies, mean_energy),
        "unique": float(np.count_nonzero(covered)),
    }


def _check_seed_blocks(name: str, seeds: Sequence[int], block_size: int) -> None:
    if block_size <= 0:
        raise ValueError("solves must be positive")
    starts = sorted(int(seed) for seed in seeds)
    for left, right in zip(starts, starts[1:]):
        if right < left + block_size:
            raise ValueError(f"{name} seed blocks overlap ({right} repeated)")


def aggregate_runs(runs: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Summarize per-seed metrics as mean and population standard deviation."""
    if not runs:
        raise ValueError("at least one run is required")
    return {
        key: {
            "mean": float(fmean(run[key] for run in runs)),
            "std": float(pstdev(run[key] for run in runs)),
        }
        for key in _AGGREGATED_KEYS
    }


def draw_sa_samples(
    model: BoltzmannMachine, *, seed: int, solves: int, size_limit: int
) -> np.ndarray:
    """Call ``model.sample`` once per SA solve and return all binary rows."""
    if solves <= 0:
        raise ValueError("solves must be positive")
    blocks = []
    for offset in range(int(solves)):
        sampler = make_sa_sampler(size_limit=size_limit, seed=int(seed) + offset)
        samples = model.sample(sampler)
        blocks.append(_binary_rows(samples.detach().cpu().numpy(), model.num_nodes))
    return np.concatenate(blocks, axis=0)


def gibbs_reference(
    model: BoltzmannMachine, *, seed: int, num_samples: int, num_steps: int
) -> np.ndarray:
    """Draw KPP's built-in Gibbs chains with an isolated CPU RNG seed."""
    if num_samples <= 0 or num_steps <= 0:
        raise ValueError("num_samples and num_steps must be positive")
    state = torch.random.get_rng_state()
    try:
        # Re-seed the CPU generator alone. torch.manual_seed also resets
        # accelerator generators even when this model runs on CPU.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        torch.random.set_rng_state(generator.get_state())
        samples = model.gibbs_sample(num_steps=int(num_steps), num_sample=int(num_samples))
    finally:
        torch.random.set_rng_state(state)
    return _binary_rows(samples.detach().cpu().numpy(), model.num_nodes)


def _evaluate_sa_scales(
    scales: Sequence[float],
    seeds: Sequence[int],
    *,
    model_seed: int,
    solves: int,
    size_limit: int,
    energies: np.ndarray,
    probabilities: np.ndarray,
) -> dict[float, dict]:
    records: dict[float, dict] = {}
    for scale in scales:
        key = float(scale)
        if key in records:
            continue
        model = build_toy_model(seed=model_seed, energy_scale=key)
        per_seed = []
        for seed in seeds:
            samples = draw_sa_samples(
                model, seed=int(seed), solves=solves, size_limit=size_limit
            )
            per_seed.append(
                {
                    "seed": int(seed),
                    **distribution_metrics(samples, energies, probabilities),
                }
            )
        records[key] = {
            "energy_scale": key,
            "per_seed": per_seed,
            "aggregate": aggregate_runs(per_seed),
        }
    return records


def run_diagnostics(
    *,
    energy_scales: Sequence[float] = DEFAULT_ENERGY_SCALES,
    calibration_seeds: Sequence[int] = DEFAULT_CALIBRATION_SEEDS,
    validation_seeds: Sequence[int] = DEFAULT_VALIDATION_SEEDS,
    solves: int = 64,
    size_limit: int = 16,
    gibbs_samples: int = 4096,
    gibbs_steps: int = 200,
    model_seed: int = 42,
    include_gibbs: bool = True,
) -> dict:
    """Run calibration, held-out validation, and the Gibbs reference."""
    energy_scales = tuple(float(scale) for scale in energy_scales)
    calibration_seeds = tuple(int(seed) for seed in calibration_seeds)
    validation_seeds = tuple(int(seed) for seed in validation_seeds)
    if not energy_scales or any(not math.isfinite(scale) or scale <= 0 for scale in energy_scales):
        raise ValueError("energy_scales must contain positive and finite values")
    if not calibration_seeds or not validation_seeds:
        raise ValueError("calibration and validation seeds must be non-empty")
    # Keep repeated starting seeds so the same block in both splits is rejected.
    _check_seed_blocks("calibration and validation", calibration_seeds + validation_seeds, solves)

    base_model = build_toy_model(seed=model_seed, energy_scale=1.0)
    states, energies, probabilities = enumerate_exact(base_model)
    exact = {
        "num_states": int(len(states)),
        "ground_energy": float(energies.min()),
        "mean_energy": float(probabilities @ energies),
        "entropy": float(-np.sum(probabilities * np.log(probabilities))),
        "top_16_mass": float(np.sort(probabilities)[::-1][:16].sum()),
    }

    calibration = _evaluate_sa_scales(
        energy_scales,
        calibration_seeds,
        model_seed=model_seed,
        solves=solves,
        size_limit=size_limit,
        energies=energies,
        probabilities=probabilities,
    )
    # Select only on calibration seeds.  TV is used instead of the old
    # smoothed-KL criterion because TV is defined without an additive floor.
    best_record = min(
        calibration.values(),
        key=lambda record: (
            record["aggregate"]["tv"]["mean"],
            record["aggregate"]["energy_bias"]["mean"],
            record["energy_scale"],
        ),
    )
    best_scale = float(best_record["energy_scale"])

    evaluated = _evaluate_sa_scales(
        (1.0, best_scale),
        validation_seeds,
        model_seed=model_seed,
        solves=solves,
        size_limit=size_limit,
        energies=energies,
        probabilities=probabilities,
    )
    validation = {
        "unscaled_sa": evaluated[1.0],
        "calibrated_sa": evaluated[best_scale],
    }

    gibbs = None
    if include_gibbs:
        gibbs_runs = []
        for seed in validation_seeds:
            samples = gibbs_reference(
                base_model,
                seed=seed,
                num_samples=gibbs_samples,
                num_steps=gibbs_steps,
            )
            gibbs_runs.append(
                {
                    "seed": seed,
                    **distribution_metrics(samples, energies, probabilities),
                }
            )
        gibbs = {
            "num_steps": int(gibbs_steps),
            "per_seed": gibbs_runs,
            "aggregate": aggregate_runs(gibbs_runs),
        }

    return {
        "model": {
            "num_nodes": NUM_NODES,
            "model_seed": int(model_seed),
            "exact": exact,
        },
        "sa": {
            "initial_temperature": SA_INITIAL_TEMPERATURE,
            "alpha": SA_ALPHA,
            "cutoff_temperature": SA_CUTOFF_TEMPERATURE,
            "iterations_per_t": SA_ITERATIONS_PER_T,
            "solves_per_seed": int(solves),
            "size_limit": int(size_limit),
            "optimizer_returns_duplicates": True,
        },
        "metric_settings": {
            "kl_smoothing": KL_SMOOTHING,
            "max_beta": MAX_BETA,
        },
        "calibration_seeds": list(calibration_seeds),
        "validation_seeds": list(validation_seeds),
        "calibration": list(calibration.values()),
        "selected_energy_scale": best_scale,
        "validation": validation,
        "gibbs_reference": gibbs,
    }


def _mean_std(record: dict, key: str) -> float:
    return float(record["aggregate"][key]["mean"])


def _stdlib(record: dict, key: str) -> float:
    return float(record["aggregate"][key]["std"])


def _print_summary(report: dict) -> None:
    exact = report["model"]["exact"]
    print(
        f"Exact {report['model']['num_nodes']}-spin distribution: "
        f"mean energy={exact['mean_energy']:+.4f}, "
        f"entropy={exact['entropy']:.4f}, "
        f"top-16 mass={exact['top_16_mass']:.4f}"
    )
    print("\nCalibration (mean over seeds; scale is inverse temperature):")
    print("  scale   coverage            TV                  energy_bias         beta_eff")
    for record in report["calibration"]:
        print(
            f"  {record['energy_scale']:5.2f}   "
            f"{_mean_std(record, 'coverage'):.4f} +/- {_stdlib(record, 'coverage'):.4f}   "
            f"{_mean_std(record, 'tv'):.4f} +/- {_stdlib(record, 'tv'):.4f}   "
            f"{_mean_std(record, 'energy_bias'):.4f} +/- {_stdlib(record, 'energy_bias'):.4f}   "
            f"{_mean_std(record, 'beta_eff'):.3f} +/- {_stdlib(record, 'beta_eff'):.3f}"
        )
    print(
        "\nSelected energy scale (minimum mean calibration TV): "
        f"{report['selected_energy_scale']:.2f}"
    )
    labels = {"unscaled_sa": "Unscaled SA", "calibrated_sa": "Scaled SA  "}
    print("\nHeld-out validation (different solver seeds):")
    print("  sampler       coverage    TV       energy_bias  beta_eff")
    for key in ("unscaled_sa", "calibrated_sa"):
        record = report["validation"][key]
        print(
            f"  {labels[key]}  {_mean_std(record, 'coverage'):.4f}     "
            f"{_mean_std(record, 'tv'):.4f}   {_mean_std(record, 'energy_bias'):.4f}     "
            f"{_mean_std(record, 'beta_eff'):.3f}"
        )
    if report.get("gibbs_reference"):
        record = report["gibbs_reference"]["aggregate"]
        print(
            f"  KPP Gibbs    {record['coverage']['mean']:.4f}     "
            f"{record['tv']['mean']:.4f}   {record['energy_bias']['mean']:.4f}     "
            f"{record['beta_eff']['mean']:.3f}"
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solves", type=int, default=64, help="SA solves per seed")
    parser.add_argument(
        "--size-limit", type=int, default=16, help="solutions returned per SA solve"
    )
    parser.add_argument(
        "--energy-scales", type=float, nargs="+", default=list(DEFAULT_ENERGY_SCALES)
    )
    parser.add_argument(
        "--calibration-seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_CALIBRATION_SEEDS),
    )
    parser.add_argument(
        "--validation-seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_VALIDATION_SEEDS),
    )
    parser.add_argument("--gibbs-samples", type=int, default=4096)
    parser.add_argument("--gibbs-steps", type=int, default=200)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument(
        "--no-gibbs", action="store_true", help="skip the built-in Gibbs reference"
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the example CLI and optionally save the JSON report."""
    args = _build_parser().parse_args(argv)
    # Follow the other solver examples: only the CLI path asks for a license.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    # ``example/`` is added to sys.path above only for this local helper.
    from license_activate import (  # pylint: disable=import-outside-toplevel,import-error
        ensure_license,
    )

    ensure_license()
    report = run_diagnostics(
        energy_scales=args.energy_scales,
        calibration_seeds=args.calibration_seeds,
        validation_seeds=args.validation_seeds,
        solves=args.solves,
        size_limit=args.size_limit,
        gibbs_samples=args.gibbs_samples,
        gibbs_steps=args.gibbs_steps,
        model_seed=args.model_seed,
        include_gibbs=not args.no_gibbs,
    )
    _print_summary(report)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / "diagnostics.json"
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Forecast distribution construction and basic evaluation.

Samples are decoded from visible Gray bits to physical demand and converted to
per-horizon empirical PMFs, merging any states that clamp to the same physical
value. The default backend is conditional block Gibbs. Passing an explicit
KPP-compatible sampler uses the condition-folded KPP RBM and KPP's Ising and
auxiliary-spin decoding contract; it is not invoked automatically.
"""

from __future__ import annotations

import numpy as np
import torch

from . import sampling
from .config import HORIZONS, STATES_PER_HORIZON, SamplingConfig
from .encoding import gray_bits_to_codes, physical_to_gray_table
from .metrics import (
    aggregate_duplicate_atoms,
    empirical_pmf,
    pmf_metrics,
    summarize_metrics,
)


class ForecastError(RuntimeError):
    """Invalid forecast input, condition or sample shape."""


def decode_bits_to_demand(bits, codec, anchor: float) -> dict:
    """Decode ``[N,28]`` visible Gray bits to physical demand samples ``[N,4]``."""
    array = bits.detach().cpu().numpy() if torch.is_tensor(bits) else np.asarray(bits)
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 28:
        raise ForecastError(f"bits shape must be [N,28], got {array.shape}")
    codes = gray_bits_to_codes(array)
    values = codec.decode_demand(codes, float(anchor))
    return {"bits": array, "codes": codes, "values": values}


def samples_to_pmfs(values) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build per-horizon empirical PMFs, merging duplicate physical atoms."""
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != HORIZONS:
        raise ForecastError(f"values shape must be [N,{HORIZONS}], got {samples.shape}")
    return [empirical_pmf(samples[:, horizon]) for horizon in range(HORIZONS)]


def exact_marginal_pmfs(model, condition, codec, anchor: float):
    """Return exact per-horizon physical PMFs (diagnostic, not default backend)."""
    gray = model.exact_marginal_gray(condition)
    if tuple(gray.shape) != (1, HORIZONS, STATES_PER_HORIZON):
        raise ForecastError(
            f"exact marginal must have shape [1,{HORIZONS},{STATES_PER_HORIZON}] for one origin"
        )
    gray_array = gray.detach().cpu().numpy()[0]
    atoms = codec.physical_atoms(float(anchor))
    output = []
    for horizon in range(HORIZONS):
        # Physical code k corresponds to Gray integer g = k ^ (k >> 1).
        mass_by_physical = gray_array[horizon][physical_to_gray_table()]
        output.append(
            aggregate_duplicate_atoms(mass_by_physical, atoms[horizon])
        )
    return output


def predict_origin(
    model,
    condition,
    *,
    codec,
    anchor: float,
    sampling_config: SamplingConfig | None = None,
    sampler=None,
    generator: torch.Generator | None = None,
) -> dict:
    """Generate one origin's probabilistic forecast.

    With ``sampler=None`` (default) conditional block Gibbs draws samples.
    With an explicit sampler, KPP's ``conditioned_rbm().sample(sampler)``
    handles the Ising solve and decoding. The returned ``pmfs`` are lists of
    ``(atoms, pmf)`` pairs for horizons H1..H4.
    """
    cfg = sampling_config or SamplingConfig()
    if sampler is None:
        if generator is None:
            generator = sampling.make_generator(
                cfg.seed, device=model.linear_bias.device
            )
        chain_samples = sampling.sample_gibbs(
            model,
            condition,
            n_chains=cfg.n_chains,
            n_samples=cfg.samples_per_chain,
            burn_in=cfg.burn_in,
            thinning=cfg.thinning,
            generator=generator,
        )
        bits = chain_samples.reshape(-1, model.num_visible)
        backend = "gibbs"
        meta = {
            "backend": backend,
            "n_chains": int(cfg.n_chains),
            "samples_per_chain": int(cfg.samples_per_chain),
            "n_samples": int(bits.shape[0]),
            "burn_in": int(cfg.burn_in),
            "thinning": int(cfg.thinning),
        }
    else:
        states = sampling.sample_with_kpp_sampler(model, condition, sampler)
        bits = states[:, : model.num_visible]
        backend = "kpp_sampler"
        meta = {
            "backend": backend,
            "n_samples": int(bits.shape[0]),
            "note": (
                "states follow the supplied KPP sampler's solve contract; "
                "they are not claimed to be verified strict Boltzmann samples"
            ),
        }
    decoded = decode_bits_to_demand(bits, codec, anchor)
    pmfs = samples_to_pmfs(decoded["values"])
    return {
        "bits": decoded["bits"],
        "codes": decoded["codes"],
        "values": decoded["values"],
        "pmfs": pmfs,
        "meta": {**meta, "anchor": float(anchor)},
    }


def predict_bundle(
    model,
    bundle,
    codec,
    sampling_config: SamplingConfig | None = None,
    *,
    sampler=None,
    seed: int | None = None,
) -> list[dict]:
    """Forecast every Origin in an :class:`OriginBundle`."""
    cfg = sampling_config or SamplingConfig()
    if bundle.conditions.ndim != 2 or bundle.conditions.shape[1] != model.condition_dim:
        raise ForecastError(
            "bundle condition dimension does not match the conditional model"
        )
    generator = None
    if sampler is None:
        generator = sampling.make_generator(
            cfg.seed if seed is None else seed,
            device=model.linear_bias.device,
        )
    predictions = []
    for index, origin in enumerate(bundle.origins):
        result = predict_origin(
            model,
            bundle.conditions[index],
            codec=codec,
            anchor=float(bundle.anchors[index]),
            sampling_config=cfg,
            sampler=sampler,
            generator=generator,
        )
        result["origin"] = int(origin)
        predictions.append(result)
    return predictions


def score_forecasts(predictions: list[dict], targets) -> dict:
    """Compute basic per-horizon and overall probabilistic scores."""
    truth = np.asarray(targets, dtype=np.float64)
    if truth.ndim != 2 or truth.shape != (len(predictions), HORIZONS):
        raise ForecastError(
            f"targets shape must be [{len(predictions)},{HORIZONS}], got {truth.shape}"
        )
    all_rows = []
    per_horizon: list[list[dict]] = [[] for _ in range(HORIZONS)]
    for index, prediction in enumerate(predictions):
        if len(prediction["pmfs"]) != HORIZONS:
            raise ForecastError("prediction must contain four horizon PMFs")
        for horizon in range(HORIZONS):
            atoms, pmf = prediction["pmfs"][horizon]
            row = pmf_metrics(pmf, atoms, float(truth[index, horizon]))
            all_rows.append(row)
            per_horizon[horizon].append(row)
    return {
        "overall": summarize_metrics(all_rows),
        "per_horizon": [summarize_metrics(rows) for rows in per_horizon],
    }

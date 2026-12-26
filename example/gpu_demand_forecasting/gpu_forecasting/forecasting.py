"""Forecast distribution construction and basic evaluation.

Prediction is organized per origin (:func:`predict_origin`) and over a batch
of origins (:func:`predict_bundle`). For one origin, the configured backend
draws visible bit samples with either conditional block Gibbs or Kaiwu SDK SA
(through KPP's condition-folded RBM and ``sample(sampler)`` contract). Each
28-bit visible sample is split into four seven-bit reflected-Gray words,
decoded to physical state codes 0..127 and residual centres, and mapped to
physical demand ``max(0, anchor + centre)``. The four horizon columns are then
converted independently into marginal empirical PMFs; equal physical atoms
created by clamping or repeated draws are merged by adding probability mass.
Duplicate samples are retained upstream (no sample screening), and PMF atom
merging is a physical-decoding step, not sample deduplication.
"""

from __future__ import annotations

import numpy as np
import torch

from . import sampling
from .config import HORIZONS, STATES_PER_HORIZON, SamplingConfig
from .metrics import pmf_metrics, summarize_metrics
from .utils import (
    aggregate_duplicate_atoms,
    empirical_pmf,
    gray_bits_to_codes,
    physical_to_gray_table,
)


class ForecastError(RuntimeError):
    """Invalid forecast input, condition, configuration, sample, or score shape."""


def decode_bits_to_demand(bits, codec, anchor: float) -> dict:
    """Decode ``[N,28]`` visible Gray bits to physical demand samples.

    The 28 columns are four horizons x seven little-endian Gray bits. Decoding
    maps each horizon word to a physical state code 0..127 via the inverse
    reflected-Gray table, looks up the corresponding residual centre from the
    codec, and returns ``max(0, anchor + centre)`` for each horizon. The output
    preserves all ``N`` sample rows in input order (duplicates included).

    Args:
        bits (torch.Tensor | array-like): Visible Gray-bit samples with shape
            ``[N,28]``; tensor inputs are moved to CPU before conversion.
        codec (DDAHCodec): Residual codec mapping physical codes to centres
            with shape ``[4,128]``.
        anchor (float): Raw origin-hour demand ``Y[origin,gpu]`` in GCU; sets
            the demand offset for all rows and horizons.

    Returns:
        dict: ``bits`` float64 ``[N,28]``, ``codes`` int64 ``[N,4]``, and
        ``values`` float64 ``[N,4]`` demand samples in GCU (>= 0).

    Raises:
        ForecastError: If bit shape is not ``[N,28]`` or Gray/decoding fails.
    """
    array = bits.detach().cpu().numpy() if torch.is_tensor(bits) else np.asarray(bits)
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 28:
        raise ForecastError(f"bits shape must be [N,28], got {array.shape}")
    # 28 bits -> [N,4] physical codes -> [N,4] centres -> clamped physical GCU.
    codes = gray_bits_to_codes(array)
    values = codec.decode_demand(codes, float(anchor))
    return {"bits": array, "codes": codes, "values": values}


def samples_to_pmfs(values) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build per-horizon empirical PMFs, merging duplicate physical atoms.

    Each horizon column is aggregated independently into ascending unique
    demand atoms (GCU) and normalized masses; this produces four marginal PMFs
    and does not model cross-horizon dependence. Clamping at zero and repeated
    samples can yield duplicate physical values, which are combined by the
    PMF helper without dropping the underlying sample rows.

    Args:
        values (array-like): Physical demand samples with shape ``[N,4]``, in
            GCU.

    Returns:
        list[tuple[np.ndarray, np.ndarray]]: Four ``(atoms, pmf)`` pairs for
        horizons H1..H4; each ``pmf`` sums to 1 over its ascending ``atoms``.

    Raises:
        ForecastError: If values shape is not ``[N,4]``.
    """
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != HORIZONS:
        raise ForecastError(
            f"values shape must be [N,{HORIZONS}], got {samples.shape}"
        )
    return [empirical_pmf(samples[:, horizon]) for horizon in range(HORIZONS)]


def exact_marginal_pmfs(model, condition, codec, anchor: float):
    """Return exact per-horizon physical PMFs as a diagnostic reference.

    Enumerates all hidden states (256 for eight hidden units) and reorders the
    model's Gray-index marginals onto physical state codes before mapping to
    clamped physical demand atoms. Useful for small-model validation, not for
    large hidden layers or as the default sampling backend.

    Args:
        model (ConditionalRBM): Conditional RBM.
        condition (torch.Tensor | array-like): One condition row ``[C]`` or
            ``[1,C]``.
        codec (DDAHCodec): Residual codec.
        anchor (float): Raw origin-hour demand in GCU.

    Returns:
        list[tuple[np.ndarray, np.ndarray]]: Four exact ``(atoms, pmf)`` pairs
        for horizons H1..H4.

    Raises:
        ForecastError: If the exact marginal shape is unexpected.
    """
    gray = model.exact_marginal_gray(condition)
    if tuple(gray.shape) != (1, HORIZONS, STATES_PER_HORIZON):
        raise ForecastError(
            f"exact marginal must have shape [1,{HORIZONS},{STATES_PER_HORIZON}] "
            "for one origin"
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


def _frozen_boolean(value) -> bool:
    """Convert a boolean-like flag to plain ``bool`` for JSON metadata."""
    return bool(value)


def _predict_origin_gibbs(
    model,
    condition,
    *,
    cfg: SamplingConfig,
    gpu: str | None,
    training_seed: int | None,
    origin: int | None,
) -> dict:
    """Draw Gibbs samples for one origin and return bits and metadata.

    When GPU, training seed, and origin are supplied, derives the per-origin
    chain seed with :func:`sampling.gibbs_seed`; otherwise falls back to the
    configured base seed and labels the seed basis accordingly. Samples have
    shape ``[n_chains, samples_per_chain, V]`` and are flattened in
    chain-major order to ``[N, V]`` visible bits with all duplicates retained.

    Args:
        model (ConditionalRBM): Model supplying the device and dtype.
        condition (torch.Tensor | array-like): One condition vector.
        cfg (SamplingConfig): Prediction config (Gibbs budget and backend).
        gpu (str | None): Canonical GPU name for seed derivation.
        training_seed (int | None): Training seed for seed derivation.
        origin (int | None): Origin hour for seed derivation.

    Returns:
        dict: ``bits`` tensor ``[n_chains * samples_per_chain, V]`` and
        ``meta`` with backend, counts, seed, seed basis, duplicate-retention
        flag, and protocol mode.
    """
    seed = int(cfg.seed)
    seed_basis = "EXTERNAL_BASE_SEED_NOT_FROZEN"
    if gpu is not None and training_seed is not None and origin is not None:
        # Origin-derived seed gives reproducible independent chains per origin.
        seed = sampling.gibbs_seed(
            gpu, int(training_seed), int(cfg.seed), int(origin)
        )
        seed_basis = "C5DD_FROZEN_GIBBS_SEED"
    generator = sampling.make_generator(seed, device=model.linear_bias.device)
    chain_samples = sampling.sample_gibbs(
        model,
        condition,
        n_chains=cfg.gibbs.n_chains,
        n_samples=cfg.gibbs.samples_per_chain,
        burn_in=cfg.gibbs.burn_in,
        thinning=cfg.gibbs.thinning,
        generator=generator,
    )
    # Flatten [n_chains, samples_per_chain, V] to [N, V] in chain-major order;
    # all draws including duplicates are retained.
    bits = chain_samples.reshape(-1, model.num_visible)
    return {
        "bits": bits,
        "meta": {
            "backend": "gibbs",
            "n_chains": int(cfg.gibbs.n_chains),
            "samples_per_chain": int(cfg.gibbs.samples_per_chain),
            "n_samples": int(bits.shape[0]),
            "burn_in": int(cfg.gibbs.burn_in),
            "thinning": int(cfg.gibbs.thinning),
            "seed": int(seed),
            "seed_basis": seed_basis,
            "retain_duplicates": True,
            "protocol_frozen_default": _frozen_boolean(cfg.gibbs.is_default_protocol),
            "protocol_mode": (
                "frozen_default"
                if cfg.gibbs.is_default_protocol
                else "custom_or_reduced"
            ),
        },
    }


def _predict_origin_sa(
    model,
    condition,
    *,
    cfg: SamplingConfig,
    gpu: str | None,
    training_seed: int | None,
    origin: int | None,
) -> dict:
    """Draw SA samples for one origin via KPP Ising conversion/decoding.

    Generates one per-call seed for each of ``cfg.sa.calls_per_origin`` calls
    (using :func:`sampling.sdk_seed` when full context is present, otherwise a
    deterministic fallback), runs each call through KPP's condition-folded
    ``sample(sampler)`` path, and concatenates all returned visible rows in
    call order. Each call contributes ``samples_per_call=32`` rows; duplicates
    are kept. Metadata records actual call/sample/failure counts, all call
    seeds, seed basis, SDK environment, solver classification, and protocol
    mode.

    Args:
        model (ConditionalRBM): Conditional RBM.
        condition (torch.Tensor | array-like): One condition vector.
        cfg (SamplingConfig): Prediction config (SA backend and call budget).
        gpu (str | None): Canonical GPU name for seed derivation.
        training_seed (int | None): Training seed for seed derivation.
        origin (int | None): Origin hour for seed derivation.

    Returns:
        dict: ``bits`` tensor ``[calls_per_origin * samples_per_call, V]`` and
        ``meta`` describing backend, seed, counts, and solver environment.

    Raises:
        ForecastError: If any SA call fails or the returned sample count does
            not match the configured budget.
    """
    if gpu is not None and training_seed is not None and origin is not None:
        call_seeds = [
            sampling.sdk_seed(
                gpu,
                int(training_seed),
                int(cfg.seed),
                int(origin),
                int(call_index),
            )
            for call_index in range(int(cfg.sa.calls_per_origin))
        ]
        seed_basis = "C5DD_FROZEN_SDK_SEED"
    else:
        # Without full context, derive arithmetic fallback seeds per call and
        # mark them as external (not origin-derived) in metadata.
        call_seeds = [
            sampling.fallback_sa_call_seed(int(cfg.seed), int(call_index))
            for call_index in range(int(cfg.sa.calls_per_origin))
        ]
        seed_basis = "EXTERNAL_BASE_SEED_NOT_FROZEN"
    bit_chunks = []
    total_calls = 0
    total_samples = 0
    total_failures = 0
    environment = None
    # Calls are independent; concatenate visible rows in call order so sample
    # ordering is deterministic and duplicate rows are preserved.
    for call_index, call_seed in enumerate(call_seeds):
        try:
            states, meta = sampling.sample_sa_once(
                model,
                condition,
                sa_config=cfg.sa,
                seed=int(call_seed),
                call_index=int(call_index),
            )
        except sampling.SamplingError as exc:
            raise ForecastError(
                f"SA prediction backend failed at call {call_index}: {exc}"
            ) from exc
        total_calls += int(meta["calls"])
        total_samples += int(meta["samples"])
        total_failures += int(meta["failures"])
        environment = meta.get("sdk_environment")
        # KPP sample() returns decoded [32, V+H] binary states; retain all
        # visible rows including duplicate states.
        bit_chunks.append(states[:, : model.num_visible].detach())
    if not bit_chunks:
        raise ForecastError("SA prediction produced no calls")
    bits = torch.cat(bit_chunks, dim=0)
    expected = int(cfg.sa.samples_per_origin)
    if int(bits.shape[0]) != expected:
        raise ForecastError(
            f"SA prediction produced {bits.shape[0]} samples, expected {expected}"
        )
    sampler_module = None
    if isinstance(environment, dict):
        sampler_module = environment.get("sampler_module")
    # Classify solver provenance for reporting without guessing: only a
    # sampler module under kaiwu.* is labelled as the real Kaiwu SDK.
    classification = (
        "REAL_KAIWU_SDK"
        if isinstance(sampler_module, str) and sampler_module.startswith("kaiwu.")
        else "CUSTOM_OR_MOCK_SAMPLER"
    )
    return {
        "bits": bits,
        "meta": {
            "backend": "sa",
            "sampler_class": None if not isinstance(environment, dict) else environment.get("sampler_class"),
            "sampler_module": sampler_module,
            "sdk_version": None if not isinstance(environment, dict) else environment.get("sdk_version"),
            "solver_classification": classification,
            "samples_per_call": int(cfg.sa.samples_per_call),
            "calls_per_origin": int(cfg.sa.calls_per_origin),
            "n_calls": int(total_calls),
            "n_samples": int(bits.shape[0]),
            "returned_samples": int(total_samples),
            "failures": int(total_failures),
            "call_seeds": [int(x) for x in call_seeds],
            "seed_basis": seed_basis,
            "retain_duplicates": True,
            "protocol_frozen_default": _frozen_boolean(cfg.sa.is_default_budget),
            "protocol_mode": (
                "frozen_default" if cfg.sa.is_default_budget else "custom_or_reduced"
            ),
            "sdk_environment": environment,
        },
    }


def predict_origin(
    model,
    condition,
    *,
    codec,
    anchor: float,
    sampling_config: SamplingConfig | None = None,
    gpu: str | None = None,
    training_seed: int | None = None,
    origin: int | None = None,
) -> dict:
    """Generate one origin's probabilistic forecast using the configured backend.

    Selects the Gibbs or SA branch, collects visible bit samples ``[N,28]``,
    decodes them to physical demand ``[N,4]`` (GCU), and builds four marginal
    ``(atoms, pmf)`` pairs. No future target information is used; only the
    condition vector and raw anchor are required.

    Args:
        model (ConditionalRBM): Trained conditional RBM.
        condition (torch.Tensor | array-like): One condition vector ``[C]`` or
            ``[1,C]``.
        codec (DDAHCodec): Residual codec mapping 128 states per horizon.
        anchor (float): Raw origin-hour demand ``Y[origin,gpu]`` in GCU.
        sampling_config (SamplingConfig, optional): Prediction backend and
            sampler settings; defaults to reference protocol defaults.
        gpu (str, optional): Canonical GPU name for origin-derived seeds.
        training_seed (int, optional): Training seed for seed derivation.
        origin (int, optional): Origin hour index for seed derivation.

    Returns:
        dict: Keys ``bits`` ``[N,28]``, ``codes`` ``[N,4]``, ``values``
        ``[N,4]`` (GCU, >= 0), ``pmfs`` (four ``(atoms, pmf)`` pairs), and
        ``meta`` (sampler metadata plus ``anchor``).

    Raises:
        ForecastError: If backend selection, SDK calls, shapes, or decoding
            fail.
    """
    cfg = sampling_config or SamplingConfig()
    # Backend dispatch; Gibbs samples chains/trajectories, SA calls the SDK
    # through KPP. Both return visible bits [N,28] for the shared decoder below.
    try:
        if cfg.backend == "gibbs":
            sampled = _predict_origin_gibbs(
                model,
                condition,
                cfg=cfg,
                gpu=gpu,
                training_seed=training_seed,
                origin=origin,
            )
        elif cfg.backend == "sa":
            sampled = _predict_origin_sa(
                model,
                condition,
                cfg=cfg,
                gpu=gpu,
                training_seed=training_seed,
                origin=origin,
            )
        else:  # pragma: no cover - SamplingConfig validates this
            raise ForecastError(f"Unknown prediction backend: {cfg.backend!r}")
    except sampling.SamplingError as exc:
        raise ForecastError(f"Prediction sampling failed: {exc}") from exc
    decoded = decode_bits_to_demand(sampled["bits"], codec, float(anchor))
    pmfs = samples_to_pmfs(decoded["values"])
    return {
        "bits": decoded["bits"],
        "codes": decoded["codes"],
        "values": decoded["values"],
        "pmfs": pmfs,
        "meta": {**sampled["meta"], "anchor": float(anchor)},
    }


def predict_bundle(
    model,
    bundle,
    codec,
    sampling_config: SamplingConfig | None = None,
    *,
    gpu: str | None = None,
    training_seed: int | None = None,
) -> list[dict]:
    """Forecast every Origin in an :class:`OriginBundle`.

    Iterates through ``bundle.origins`` one row at a time, pairing
    ``bundle.conditions[index]`` with ``bundle.anchors[index]`` and passing the
    origin hour for seed derivation. Returns one prediction dictionary per
    origin in bundle order, each extended with an ``origin`` integer field.

    Args:
        model (ConditionalRBM): Trained conditional RBM.
        bundle (OriginBundle): Conditions ``[M,C]``, origins ``[M]``, and raw
            anchors ``[M]`` for one GPU stream.
        codec (DDAHCodec): Residual codec.
        sampling_config (SamplingConfig, optional): Prediction backend config.
        gpu (str, optional): Canonical GPU name for seed derivation; defaults
            to ``bundle.gpu``.
        training_seed (int, optional): Training seed for seed derivation.

    Returns:
        list[dict]: ``M`` prediction dictionaries with an added ``origin``
        field.

    Raises:
        ForecastError: If bundle condition dimension does not match the model.
    """
    cfg = sampling_config or SamplingConfig()
    if bundle.conditions.ndim != 2 or bundle.conditions.shape[1] != model.condition_dim:
        raise ForecastError(
            "bundle condition dimension does not match the conditional model"
        )
    resolved_gpu = bundle.gpu if gpu is None else gpu
    predictions = []
    # One independent prediction per origin (origin ordering preserved).
    for index, origin in enumerate(bundle.origins):
        result = predict_origin(
            model,
            bundle.conditions[index],
            codec=codec,
            anchor=float(bundle.anchors[index]),
            sampling_config=cfg,
            gpu=resolved_gpu,
            training_seed=training_seed,
            origin=int(origin),
        )
        result["origin"] = int(origin)
        predictions.append(result)
    return predictions


def score_forecasts(predictions: list[dict], targets) -> dict:
    """Compute basic per-horizon and overall probabilistic scores.

    For every origin and horizon, scores the predicted marginal PMF against the
    observed demand in GCU, then averages uniformly over origins separately per
    horizon and across all horizon entries for the overall summary.

    Args:
        predictions (list[dict]): ``N`` prediction dictionaries each with four
            per-horizon ``(atoms, pmf)`` pairs.
        targets (array-like): True demands with shape ``[N,4]`` in GCU.

    Returns:
        dict: ``overall`` metric dictionary and ``per_horizon`` list of four
        dictionaries containing CRPS, MAE, PICP80, IS80, Width80, and related
        keys (RMSE included via ``summarize_metrics``).

    Raises:
        ForecastError: If target shape or prediction horizon count is invalid.
    """
    truth = np.asarray(targets, dtype=np.float64)
    if truth.ndim != 2 or truth.shape != (len(predictions), HORIZONS):
        raise ForecastError(
            f"targets shape must be [{len(predictions)},{HORIZONS}], got {truth.shape}"
        )
    all_rows = []
    per_horizon: list[list[dict]] = [[] for _ in range(HORIZONS)]
    # Evaluate each origin/horizon marginal PMF; reduction happens afterwards.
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

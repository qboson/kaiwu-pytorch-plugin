"""Probabilistic forecasting: real Gibbs/SA samples, exact marginals and empirical PMFs.

The three backends share the same DDA-H/Gray decoding and physical clamping:

* Gibbs: multi-chain full-block Gibbs, 2048 samples by default;
* SA: external Kaiwu solver, 64 calls x 32 samples = 2048 samples;
* Exact: enumeration of all 256 hidden states to obtain the model's own marginal
  distribution (the Exact-IID joint reference uses a shared hidden state); it does
  not replace real sampling.

A joint path is formed from samples across the 4 horizons; independent marginals
are not automatically a joint distribution. QAC calibrates marginals only and does
not produce a joint distribution. Copula is a separate optional module.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .crbm import CRBM
from .encoding import codes_to_gray_bits, gray_bits_to_codes
from .metrics import empirical_pmf
from .samplers.exact import exact_iid_joint_samples, exact_joint_marginal_check, exact_marginal_physical
from .samplers.gibbs import GibbsInferenceConfig, run_frozen_torch_inference, run_inference
from .samplers.kaiwu_sa import SAConfig
from .seeds import exact_iid_seed, gibbs_seed


class ForecastError(RuntimeError):
    """Forecast configuration or sample shape error."""


@dataclass
class PredictionConfig:
    backend: str = "gibbs"  # gibbs | sa | exact
    n_samples: int = 2048
    seed: int = 42
    gibbs: GibbsInferenceConfig = field(default_factory=GibbsInferenceConfig)
    sa: SAConfig = field(default_factory=SAConfig)

    def validate(self) -> None:
        if self.backend not in ("gibbs", "sa", "exact"):
            raise ForecastError(f"Unknown forecast backend {self.backend}")
        if self.backend != "exact" and self.n_samples != 2048:
            raise ForecastError("Frozen Gibbs/SA joint budget is 2048 samples per Origin-Seed")
        self.gibbs.validate()
        if self.backend == "gibbs" and self.gibbs.n_chains * self.gibbs.n_samples != self.n_samples:
            raise ForecastError(
                "Gibbs n_chains * n_samples must equal configured n_samples")
        self.sa.validate()


def predict_origin_gibbs(
    model: CRBM,
    condition: np.ndarray,
    *,
    codec,
    anchor: float,
    config: PredictionConfig | None = None,
    gpu: str | None = None,
    training_seed: int | None = None,
    origin: int | None = None,
    frozen_torch_float32: bool = False,
) -> dict:
    """Single-Origin Gibbs forecast; returns physical samples, bits and metadata.

    ``frozen_torch_float32=True`` uses the frozen torch float32 chain order;
    otherwise the NumPy float64 implementation is used. The metadata must clearly
    distinguish the two; float64 results must not be labeled as a frozen float32
    reproduction.
    """
    cfg = config or PredictionConfig(backend="gibbs")
    seed = int(cfg.gibbs.seed)
    seed_basis = "EXTERNAL_BASE_SEED_NOT_FROZEN"
    if gpu is not None and training_seed is not None and origin is not None:
        seed = gibbs_seed(gpu, int(training_seed), int(cfg.seed), int(origin))
        seed_basis = "C5DD_FROZEN_GIBBS_SEED"
    if frozen_torch_float32:
        out = run_frozen_torch_inference(
            model, condition, codec=codec, anchor=float(anchor), config=cfg.gibbs, seed=seed
        )
    else:
        gibbs_cfg = replace(cfg.gibbs, seed=seed)
        out = run_inference(model, condition, codec=codec, anchor=float(anchor), config=gibbs_cfg)
    out["meta"]["backend"] = "gibbs"
    out["meta"]["seed_basis"] = seed_basis
    out["meta"]["anchor"] = float(anchor)
    return out


def predict_origin_sa(
    model: CRBM,
    condition: np.ndarray,
    *,
    codec,
    anchor: float,
    solver,
    config: PredictionConfig | None = None,
    gpu: str | None = None,
    training_seed: int | None = None,
    origin: int | None = None,
) -> dict:
    """Single-Origin SA forecast; requires an explicitly supplied external solver.

    The solver returns joint samples with 36 visible+hidden bits; forecasting uses
    only the first 28 visible bits. The 36-dimensional joint samples must be
    exposed through the ``visible_bits`` field, while the visible samples used
    here must have shape ``[n_samples, 28]``.
    """
    cfg = config or PredictionConfig(backend="sa")
    sample_kwargs = {}
    if gpu is not None and training_seed is not None and origin is not None:
        sample_kwargs = {
            "gpu": gpu,
            "training_seed": int(training_seed),
            "inference_seed": int(cfg.seed),
            "origin": int(origin),
        }
    out = solver.sample_condition(model, condition, seed=int(cfg.seed), **sample_kwargs)
    bits = np.asarray(out.get("visible_bits", out["bits"]), dtype=np.float64)
    if bits.ndim != 2 or bits.shape != (cfg.n_samples, 28):
        raise ForecastError(
            f"SA visible sample shape {bits.shape}, expected [{cfg.n_samples},28]; "
            "for 36-dimensional joint samples use the visible_bits field"
        )
    codes = gray_bits_to_codes(bits)
    values = codec.decode_demand(codes, float(anchor))
    meta = {**out["meta"], "backend": "sa", "anchor": float(anchor)}
    if "hidden_bits" in out:
        meta["joint_bits_shape"] = list(np.asarray(out["joint_bits"]).shape)
    return {
        "values": values,
        "bits": bits,
        "codes": codes,
        "meta": meta,
    }


def predict_origin_exact(
    model: CRBM,
    condition: np.ndarray,
    *,
    codec,
    anchor: float,
    n_samples: int = 2048,
    seed: int = 42,
    gpu: str | None = None,
    training_seed: int | None = None,
    origin: int | None = None,
    repeat: int = 0,
) -> dict:
    """Single-Origin exact marginal plus Exact-IID shared-hidden-state joint reference samples."""
    pmf = exact_marginal_physical(model, condition, codec=codec, anchor=float(anchor))
    if gpu is not None and training_seed is not None and origin is not None:
        rng_seed = exact_iid_seed(gpu, int(training_seed), int(origin), int(repeat))
        seed_basis = "C5DD_FROZEN_EXACT_IID_SEED"
    else:
        rng_seed = int(seed)
        seed_basis = "EXTERNAL_BASE_SEED_NOT_FROZEN"
    rng = np.random.default_rng(int(rng_seed))
    values, codes, sample_meta = exact_iid_joint_samples(
        model,
        condition,
        codec=codec,
        anchor=float(anchor),
        n_samples=int(n_samples),
        rng=rng,
    )
    joint_check = exact_joint_marginal_check(model, condition)
    return {
        "values": values,
        "codes": codes,
        "bits": codes_to_gray_bits(codes),
        "pmf_by_horizon": pmf,
        "meta": {
            "backend": "exact",
            "n_samples": int(n_samples),
            "seed": int(rng_seed),
            "seed_basis": seed_basis,
            "anchor": float(anchor),
            "joint_semantics": sample_meta["joint_semantics"],
            "shared_hidden_states": sample_meta["shared_hidden_states"],
            "n_hidden_states_used": sample_meta["n_hidden_states_used"],
            "rng_order": sample_meta["rng_order"],
            "joint_marginal_check": joint_check,
            "model_pmf_sha256": None,
        },
    }


def bits_to_pmf_by_horizon(
    bits: np.ndarray,
    *,
    codec,
    anchor: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert samples of 28 visible bits into physical atoms and empirical mass per horizon.

    The decoder requires complete ``[N,4]`` state codes, so all horizons are decoded
    at once and the empirical PMF is then computed separately for each horizon's
    physical samples; each horizon uses its own physical support, without
    fabricating cross-horizon support.
    """
    b = np.asarray(bits, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 28:
        raise ForecastError("bits shape must be [N,28]")
    codes = gray_bits_to_codes(b)
    values = np.asarray(codec.decode_demand(codes, float(anchor)), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ForecastError("decoded physical-state shape must be [N,4]")
    return [empirical_pmf(values[:, h]) for h in range(4)]


def values_to_pmf_by_horizon(
    values: np.ndarray,
    *,
    codec,
    anchor: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert physical samples to per-horizon empirical PMFs (duplicate physical values are merged)."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 4:
        raise ForecastError("values shape must be [N,4]")
    return [empirical_pmf(v[:, h]) for h in range(4)]


def predict_origin(
    model: CRBM,
    condition: np.ndarray,
    *,
    codec,
    anchor: float,
    config: PredictionConfig,
    solver=None,
    gpu: str | None = None,
    training_seed: int | None = None,
    origin: int | None = None,
) -> dict:
    """Single-Origin forecast entry point selecting the backend from config."""
    cfg = config
    cfg.validate()
    if cfg.backend == "gibbs":
        return predict_origin_gibbs(
            model, condition, codec=codec, anchor=anchor, config=cfg,
            gpu=gpu, training_seed=training_seed, origin=origin,
        )
    if cfg.backend == "sa":
        if solver is None:
            raise ForecastError("SA backend requires an explicitly supplied solver; it never calls an SDK by default")
        return predict_origin_sa(
            model, condition, codec=codec, anchor=anchor, solver=solver, config=cfg,
            gpu=gpu, training_seed=training_seed, origin=origin,
        )
    return predict_origin_exact(
        model, condition, codec=codec, anchor=anchor, n_samples=cfg.n_samples, seed=cfg.seed,
        gpu=gpu, training_seed=training_seed, origin=origin,
    )


def sample_paths_to_npz_fields(result: dict) -> dict:
    """Convert a single-Origin result into storable array fields."""
    out = {
        "values": np.asarray(result["values"], dtype=np.float64),
        "bits": np.asarray(result["bits"], dtype=np.int8),
        "codes": np.asarray(result["codes"], dtype=np.int16),
    }
    return out

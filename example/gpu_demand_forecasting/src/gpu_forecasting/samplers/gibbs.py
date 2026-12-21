"""Gibbs sampling: CD-k training chains and frozen multi-chain prediction inference.

A training chain starts from a data visible state and performs k full-block Gibbs
transitions (each step samples ``h | v, c`` then ``v | h, c`` from the exact
conditional Bernoulli distributions). Prediction chains use 32 independent chains,
200 burn-in steps and one retained state every 10 steps, giving 64 samples per
chain and 2048 samples in total. Each chain is initialized with uniform random 0/1
visible states and does not use future target information. Duplicate samples are
retained without deduplication or energy filtering.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..crbm import CRBM
from ..encoding import gray_bits_to_codes
from ..io import sha256_array
from ..seeds import gibbs_seed


class GibbsError(RuntimeError):
    """Gibbs chain shape or configuration error."""


@dataclass
class GibbsInferenceConfig:
    n_chains: int = 32
    n_samples: int = 64
    burn_in: int = 200
    thinning: int = 10
    seed: int = 42

    def validate(self) -> None:
        if self.n_chains < 1 or self.n_samples < 1:
            raise GibbsError("Number of chains and samples per chain must be positive")
        if self.burn_in < 0 or self.thinning < 1:
            raise GibbsError("burn_in must be non-negative and thinning must be positive")


def gibbs_chain(
    model: CRBM,
    visible: np.ndarray,
    condition: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Run k full-block Gibbs transitions from the given visible state and return the final visible state."""
    if int(k) < 1:
        raise GibbsError("CD-k requires k>=1")
    v = np.asarray(visible, dtype=np.float64)
    for _ in range(int(k)):
        v, _ = model.gibbs_step(v, condition, rng)
    return v


def run_frozen_torch_inference(
    model: CRBM,
    condition: np.ndarray,
    *,
    codec,
    anchor: float,
    config: GibbsInferenceConfig | None = None,
    seed: int | None = None,
) -> dict:
    """PyTorch float32 Gibbs reproduction of the frozen semantics.

    The differences from the NumPy float64 path are not cosmetic:

    * parameters and condition are float32;
    * the 32 chains are initialized and advanced **one at a time**, each using
      ``torch.rand(1,Dv) < 0.5``;
    * each Bernoulli draw is ``prob > torch.rand_like(prob)``;
    * the random stream comes from a single ``torch.Generator`` consumed in
      chain order.

    These details determine sample-by-sample alignment with frozen predictions
    and cannot be replaced by a vectorized NumPy RNG. Call this only when torch
    is available; the default CLI still uses the NumPy path and labels its
    numerical convention.
    """
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise GibbsError("Frozen float32 Gibbs reproduction requires torch") from exc
    cfg = config or GibbsInferenceConfig()
    cfg.validate()
    c = np.asarray(condition, dtype=np.float64)
    if c.ndim == 1:
        c = c[None, :]
    if c.shape != (1, model.condition_dim):
        raise GibbsError(f"Single-Origin condition shape must be [1,{model.condition_dim}]")
    seed_value = int(cfg.seed if seed is None else seed)
    W = torch.as_tensor(model.quadratic_coef, dtype=torch.float32)
    a = torch.as_tensor(model.visible_bias, dtype=torch.float32)
    b = torch.as_tensor(model.hidden_bias, dtype=torch.float32)
    U = torch.as_tensor(model.visible_condition_coef, dtype=torch.float32)
    V = torch.as_tensor(model.hidden_condition_coef, dtype=torch.float32)
    cond = torch.as_tensor(c, dtype=torch.float32)
    a_eff = a[None, :] + cond @ U.t()
    b_eff = b[None, :] + cond @ V.t()
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed_value)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_value)
        nv = model.num_visible
        out = torch.zeros((cfg.n_chains, cfg.n_samples, nv), dtype=torch.float32)
        total_steps = cfg.burn_in + cfg.n_samples * cfg.thinning
        with torch.no_grad():
            for chain in range(cfg.n_chains):
                v = (torch.rand(1, nv, generator=rng) < 0.5).float()
                sample_idx = 0
                for step in range(total_steps):
                    p_h = torch.sigmoid(v @ W + b_eff)
                    h = (p_h > torch.rand_like(p_h)).float()
                    p_v = torch.sigmoid(h @ W.t() + a_eff)
                    v = (p_v > torch.rand_like(p_v)).float()
                    if step >= cfg.burn_in and (step - cfg.burn_in) % cfg.thinning == 0:
                        out[chain, sample_idx] = v.squeeze(0)
                        sample_idx += 1
    samples = out.numpy().astype(np.float64)
    flat_bits = samples.reshape(-1, model.num_visible)
    codes = gray_bits_to_codes(flat_bits)
    values = codec.decode_demand(codes, float(anchor))
    return {
        "values": values,
        "bits": flat_bits,
        "codes": codes,
        "samples_by_chain": samples,
        "meta": {
            "algorithm": "GIBBS_FULL_BLOCK_FROZEN_TORCH_FLOAT32",
            "numerics": "TORCH_FLOAT32_M2A_SEQUENCE",
            "n_chains": cfg.n_chains,
            "n_samples_per_chain": cfg.n_samples,
            "n_total_samples": int(flat_bits.shape[0]),
            "burn_in": cfg.burn_in,
            "thinning": cfg.thinning,
            "seed": seed_value,
            "retain_duplicates": True,
            "visible_sha256": sha256_array(flat_bits),
            "condition_sha256": sha256_array(c),
            "anchor": float(anchor),
        },
    }


def run_inference(
    model: CRBM,
    condition: np.ndarray,
    *,
    codec,
    anchor: float,
    config: GibbsInferenceConfig | None = None,
) -> dict:
    """Multi-chain fixed-condition Gibbs inference; returns physical demand samples and visible bits."""
    cfg = config or GibbsInferenceConfig()
    cfg.validate()
    c = np.asarray(condition, dtype=np.float64)
    if c.ndim == 1:
        c = c[None, :]
    if c.shape != (1, model.condition_dim):
        raise GibbsError(f"Single-Origin condition shape must be [1,{model.condition_dim}]")
    rng = np.random.default_rng(int(cfg.seed))
    chains = (rng.random((cfg.n_chains, model.num_visible)) < 0.5).astype(np.float64)
    total_steps = cfg.burn_in + cfg.n_samples * cfg.thinning
    samples = np.empty((cfg.n_chains, cfg.n_samples, model.num_visible), dtype=np.float64)
    for step in range(total_steps):
        chains, _ = model.gibbs_step(chains, c, rng)
        if step >= cfg.burn_in and (step - cfg.burn_in) % cfg.thinning == 0:
            samples[:, (step - cfg.burn_in) // cfg.thinning, :] = chains
    flat_bits = samples.reshape(-1, model.num_visible)
    codes = gray_bits_to_codes(flat_bits)
    values = codec.decode_demand(codes, float(anchor))
    return {
        "values": values,
        "bits": flat_bits,
        "codes": codes,
        "samples_by_chain": samples,
        "meta": {
            "algorithm": "GIBBS_FULL_BLOCK",
            "n_chains": cfg.n_chains,
            "n_samples_per_chain": cfg.n_samples,
            "n_total_samples": int(flat_bits.shape[0]),
            "burn_in": cfg.burn_in,
            "thinning": cfg.thinning,
            "seed": cfg.seed,
            "retain_duplicates": True,
            "visible_sha256": sha256_array(flat_bits),
            "condition_sha256": sha256_array(c),
            "anchor": float(anchor),
        },
    }

"""CRBM training: CD-5, exact negative-phase reference, and SA Visible-RB negative phase.

Frozen SGD semantics: plain SGD, learning rate 0.01, batch 32, 10 epochs, no
weight decay, no gradient clipping. The parameter update is
``theta <- theta + lr * (positive_stats - negative_stats)``, equivalent to
minimizing mean negative log-likelihood. The positive phase uses the
data-visible state and hidden conditional expectation; the Gibbs negative
phase uses the final visible state of CD-5; the SA negative phase uses
Visible-RB statistics of 32 SA visible samples per condition. The three
backends share the same energy and conditional-probability definitions but
preserve their actual sampling semantics.

This module never starts training automatically; callers must explicitly
provide data and confirm the compute budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .crbm import CRBM, _sigmoid
from .encoding import gray_bits_to_codes
from .samplers.gibbs import gibbs_chain
from .samplers.ising import IsingProblem, decode_spins
from .seeds import sa_training_seed


class TrainingError(RuntimeError):
    """Training configuration, data, or numerical error."""


@dataclass
class TrainingConfig:
    backend: str = "gibbs"  # gibbs | exact | sa
    k: int = 5
    lr: float = 0.01
    batch_size: int = 32
    epochs: int = 10
    seed: int = 42
    weight_decay: float = 0.0
    clip_grad_norm: float | None = None
    sa_samples_per_condition: int = 32
    sa_calls_per_condition: int = 1
    sa_strategy: str = "SA256_N32_VISIBLE_RB"
    gpu: str = "A100-P00"

    def validate(self) -> None:
        if self.backend not in ("gibbs", "exact", "sa"):
            raise TrainingError(f"Unknown training backend {self.backend}")
        if self.k < 1:
            raise TrainingError("CD-k requires k >= 1")
        if self.batch_size < 1 or self.epochs < 1:
            raise TrainingError("batch_size and epochs must be positive")
        if self.lr <= 0.0:
            raise TrainingError("Learning rate must be positive")
        if self.backend == "sa":
            if self.sa_samples_per_condition != 32:
                raise TrainingError("Frozen SA training requires 32 samples per condition")
            if self.sa_calls_per_condition != 1:
                raise TrainingError("Frozen SA training requires 1 call per condition")
            if not self.sa_strategy:
                raise TrainingError("SA training requires a frozen strategy name")


def positive_stats(model: CRBM, visible: np.ndarray, condition: np.ndarray) -> dict:
    """Data positive-phase statistics: visible state, hidden conditional expectation, cross moments."""
    v = np.asarray(visible, dtype=np.float64)
    c = np.asarray(condition, dtype=np.float64)
    r = model.hidden_prob(v, c)
    n = v.shape[0]
    return {
        "v_mean": v.mean(axis=0),
        "r_mean": r.mean(axis=0),
        "M_vh": v.T @ r / n,
        "U_stat": v.T @ c / n,
        "V_stat": r.T @ c / n,
    }


def negative_stats_from_visible(model: CRBM, visible: np.ndarray, condition: np.ndarray) -> dict:
    """Visible-RB negative-phase statistics for a single visible state/condition."""
    v = np.asarray(visible, dtype=np.float64)
    c = np.asarray(condition, dtype=np.float64)
    r = model.hidden_prob(v, c)
    n = v.shape[0]
    return {
        "mu_v": v.mean(axis=0),
        "mu_h": r.mean(axis=0),
        "M_vh": v.T @ r / n,
        "U_stat": v.T @ c / n,
        "V_stat": r.T @ c / n,
    }


def negative_stats_from_samples(model: CRBM, samples: np.ndarray, condition: np.ndarray) -> dict:
    """Visible-RB negative-phase statistics from ``[B,S,Dv]`` SA samples; averaged within each condition first.

    The frozen formula is ``r = sigmoid(s @ W + B(c))``, where
    ``B(c) = b + c @ V.T`` is one ``[Dh]`` vector per condition. The hidden
    conditional field must first be expanded to ``[B,1,Dh]`` before adding it
    to ``[B,S,Dh]``; adding ``[B,Dh]`` directly to ``[B,S,Dh]`` would wrongly
    broadcast along the sample dimension.
    """
    s = np.asarray(samples, dtype=np.float64)
    c = np.asarray(condition, dtype=np.float64)
    if s.ndim != 3 or s.shape[2] != model.num_visible or s.shape[0] != c.shape[0]:
        raise TrainingError("SA samples shape must be [B,S,Dv] with B matching conditions")
    if c.ndim != 2 or c.shape[1] != model.condition_dim:
        raise TrainingError("condition shape does not match the model")
    hidden_field = model.hidden_bias[None, :] + c @ model.hidden_condition_coef.T  # [B,Dh]
    r = _sigmoid(s @ model.quadratic_coef + hidden_field[:, None, :])             # [B,S,Dh]
    mu_v = s.mean(axis=1)
    mu_h = r.mean(axis=1)
    m_vh = np.einsum("bsi,bsj->bij", s, r) / float(s.shape[1])
    return {
        "mu_v": mu_v.mean(axis=0),
        "mu_h": mu_h.mean(axis=0),
        "M_vh": m_vh.mean(axis=0),
        "U_stat": mu_v.T @ c / float(c.shape[0]),
        "V_stat": mu_h.T @ c / float(c.shape[0]),
    }


def assemble_grads(pos: dict, neg: dict) -> dict:
    """Return the maximum-likelihood update direction ``positive - negative``."""
    return {
        "quadratic_coef": pos["M_vh"] - neg["M_vh"],
        "visible_bias": pos["v_mean"] - neg["mu_v"],
        "hidden_bias": pos["r_mean"] - neg["mu_h"],
        "visible_condition_coef": pos["U_stat"] - neg["U_stat"],
        "hidden_condition_coef": pos["V_stat"] - neg["V_stat"],
    }


def apply_update(model: CRBM, grads: dict, lr: float, weight_decay: float = 0.0) -> float:
    """In-place SGD update; returns the update norm."""
    total = 0.0
    for key in ("quadratic_coef", "visible_bias", "hidden_bias",
                "visible_condition_coef", "hidden_condition_coef"):
        g = np.asarray(grads[key], dtype=np.float64)
        if not np.all(np.isfinite(g)):
            raise TrainingError(f"{key} gradient contains non-finite values")
        if weight_decay:
            g = g - float(weight_decay) * getattr(model, key)
        setattr(model, key, getattr(model, key) + float(lr) * g)
        total += float(np.sum(g * g))
    return float(np.sqrt(total))


def _sa_negative_stats(
    model: CRBM,
    solver,
    visible: np.ndarray,
    condition: np.ndarray,
    *,
    gpu: str,
    strategy: str,
    training_seed: int,
    step: int,
    samples_per_condition: int = 32,
) -> dict:
    """Call the external SA solver once per condition to obtain 32 visible samples.

    Each call seed is derived from the frozen namespace and
    ``gpu/strategy/training_seed/step/condition_index``; a custom linear
    derivation must not be used, or alignment with frozen SA results will be
    lost.
    """
    v = np.asarray(visible, dtype=np.float64)
    c = np.asarray(condition, dtype=np.float64)
    samples = np.empty((v.shape[0], int(samples_per_condition), model.num_visible), dtype=np.float64)
    for i in range(v.shape[0]):
        problem = IsingProblem.from_model(model, c[i], seed=0)
        seed = sa_training_seed(gpu, strategy, training_seed, step, i)
        spins = solver.solve(problem.J, seed=seed, call_index=i)
        vis, _hid, aux = decode_spins(spins)
        if not np.all(aux == 1):
            raise TrainingError("SA auxiliary spin is not fixed at +1")
        if vis.shape[0] != int(samples_per_condition):
            raise TrainingError("SA training sample count is not 32")
        samples[i] = vis
    return negative_stats_from_samples(model, samples, c)


def exact_negative_stats(model: CRBM, condition: np.ndarray) -> dict:
    """Exact negative-phase statistics (enumeration of 256 hidden states)."""
    stats = model.exact_negative_stats(condition)
    return {
        "mu_v": stats["mu_v"],
        "mu_h": stats["mu_h"],
        "M_vh": stats["M_vh"],
        "U_stat": stats["U_stat"],
        "V_stat": stats["V_stat"],
    }


def train(
    model: CRBM,
    bits: np.ndarray,
    conditions: np.ndarray,
    *,
    config: TrainingConfig | None = None,
    sa_solver=None,
    monitor_conditions: np.ndarray | None = None,
    monitor_bits: np.ndarray | None = None,
    orders: np.ndarray | None = None,
) -> tuple[CRBM, dict]:
    """Run training; executed only on explicit call, never retrains automatically.

    ``orders`` is an optional frozen per-epoch batch order of shape
    ``[epochs,N]``. The frozen research implementation uses a pre-registered
    ``orders.npz`` rather than on-the-fly RNG shuffling; when provided, every
    epoch uses the same order to align with frozen checkpoints.
    """
    cfg = config or TrainingConfig()
    cfg.validate()
    x = np.asarray(bits, dtype=np.float64)
    c = np.asarray(conditions, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 28:
        raise TrainingError("bits shape must be [N,28]")
    if c.ndim != 2 or c.shape[0] != x.shape[0] or c.shape[1] != model.condition_dim:
        raise TrainingError("conditions shape does not match the model")
    if cfg.backend == "sa" and sa_solver is None:
        raise TrainingError("SA backend requires an explicitly provided solver plugin")
    rng = np.random.default_rng(int(cfg.seed))
    history = []
    n = x.shape[0]
    steps_per_epoch = n // cfg.batch_size
    frozen_orders = None
    if orders is not None:
        frozen_orders = np.asarray(orders, dtype=np.int64)
        if frozen_orders.shape != (cfg.epochs, n):
            raise TrainingError(
                f"Frozen orders shape must be [{cfg.epochs},{n}], got {frozen_orders.shape}"
            )
        for e in range(cfg.epochs):
            if not np.array_equal(np.sort(frozen_orders[e]), np.arange(n)):
                raise TrainingError(f"Frozen orders epoch {e} is not a complete permutation")
    for epoch in range(1, cfg.epochs + 1):
        order = frozen_orders[epoch - 1] if frozen_orders is not None else rng.permutation(n)
        epoch_losses = []
        epoch_grads = []
        for step in range(steps_per_epoch):
            # The frozen training loop's step is a 1-based global update index;
            # the SA seed uses this value directly. Starting from 0 would
            # misalign all training call seeds with the frozen records.
            global_step = (epoch - 1) * steps_per_epoch + step + 1
            idx = order[step * cfg.batch_size:(step + 1) * cfg.batch_size]
            v = x[idx]
            cc = c[idx]
            pos = positive_stats(model, v, cc)
            if cfg.backend == "gibbs":
                v_neg = gibbs_chain(model, v, cc, cfg.k, rng)
                neg = negative_stats_from_visible(model, v_neg, cc)
                loss = float(np.mean(model.free_energy(v, cc)) - np.mean(model.free_energy(v_neg, cc)))
            elif cfg.backend == "exact":
                neg = exact_negative_stats(model, cc)
                loss = float(np.mean(model.exact_nll(v, cc)))
            else:
                neg = _sa_negative_stats(
                    model, sa_solver, v, cc,
                    gpu=cfg.gpu, strategy=cfg.sa_strategy,
                    training_seed=int(cfg.seed), step=int(global_step),
                    samples_per_condition=cfg.sa_samples_per_condition,
                )
                loss = float(np.mean(model.free_energy(v, cc)))
            grads = assemble_grads(pos, neg)
            if cfg.clip_grad_norm is not None:
                norm = float(np.sqrt(sum(float(np.sum(np.asarray(g, dtype=np.float64) ** 2))
                                        for g in grads.values())))
                if norm > float(cfg.clip_grad_norm):
                    scale = float(cfg.clip_grad_norm) / norm
                    grads = {k: np.asarray(v, dtype=np.float64) * scale for k, v in grads.items()}
            update_norm = apply_update(model, grads, cfg.lr, cfg.weight_decay)
            epoch_losses.append(loss)
            epoch_grads.append(update_norm)
        monitor_nll = None
        if monitor_conditions is not None and monitor_bits is not None:
            monitor_nll = float(np.mean(model.exact_nll(monitor_bits, monitor_conditions)))
        history.append({
            "epoch": epoch,
            "steps": steps_per_epoch,
            "loss_mean": float(np.mean(epoch_losses)),
            "update_norm_mean": float(np.mean(epoch_grads)),
            "monitor_exact_nll": monitor_nll,
            "parameters_sha256": model.parameter_sha256(),
        })
    return model, {
        "backend": cfg.backend,
        "config": cfg.__dict__,
        "history": history,
        "n_train": int(n),
        "n_steps": int(cfg.epochs * steps_per_epoch),
        "orders_source": "FROZEN_REGISTERED_ORDERS" if frozen_orders is not None else "LOCAL_RNG",
        "final_parameters_sha256": model.parameter_sha256(),
        "sa_calls": int(getattr(sa_solver, "calls", 0)) if sa_solver is not None else 0,
    }


def encode_targets(codec, targets: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Targets -> 28 Gray bits for training-data assembly."""
    t = np.asarray(targets, dtype=np.float64)
    a = np.asarray(anchors, dtype=np.float64).reshape(-1)
    if t.ndim != 2 or t.shape[0] != a.size:
        raise TrainingError("targets/anchors shape mismatch")
    return codec.encode_residuals(t - a[:, None])["bits"]

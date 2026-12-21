"""Conditional Restricted Boltzmann Machine (CRBM): unified energy, conditional probabilities and exact marginals.

The mathematical convention is:

    E(v, h | c) = -A(c)^T v - B(c)^T h - v^T W h
    A(c) = a + U c,   B(c) = b + V c
    p(h_j = 1 | v, c) = sigmoid(B(c) + W^T v)
    p(v_i = 1 | h, c) = sigmoid(A(c) + W h)
    F(v, c) = -log sum_h exp(-E(v, h | c))
            = -A(c)^T v - sum_j softplus(B_j(c) + (W^T v)_j)

The visible layer has 28 reflected Gray bits (4 horizons x 7 bits) and the hidden
layer has 8 binary units. The condition dimension is determined by data preprocessing
(443 for A10-P01/GPU2-P01 and 227 for A100-P00/A800-P00/GPU1-P00/H800-P00 in the
frozen configuration). Exact marginals sum over all 256 hidden states rather than using
Monte Carlo; they are used for mathematical diagnostics, training reference and
sampling-fidelity checks, and do not replace real Gibbs/SA sampling.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .encoding import HORIZONS, STATES_PER_HORIZON

VISIBLE_DIM = HORIZONS * 7
HIDDEN_DIM = 8
N_HIDDEN_STATES = 1 << HIDDEN_DIM


class CRBMError(RuntimeError):
    """Invalid CRBM dimension, parameter or condition input."""


def _as_2d(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2:
        raise CRBMError(f"{name} must be 1D or 2D")
    return a


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _align_rows(x: np.ndarray, condition: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Allow a single condition row to broadcast across the whole batch."""
    if x.shape[0] == condition.shape[0]:
        return x, condition
    if condition.shape[0] == 1:
        return x, np.repeat(condition, x.shape[0], axis=0)
    if x.shape[0] == 1:
        return np.repeat(x, condition.shape[0], axis=0), condition
    raise CRBMError(f"{name} and condition batch sizes do not match")


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _hidden_table() -> np.ndarray:
    bits = np.arange(N_HIDDEN_STATES, dtype=np.int64)[:, None]
    shifts = np.arange(HIDDEN_DIM, dtype=np.int64)[None, :]
    return ((bits >> shifts) & 1).astype(np.float64)


@dataclass
class CRBM:
    """Complete parameters and probability operations for one conditional CRBM."""

    quadratic_coef: np.ndarray  # W, [Dv, Dh]
    visible_bias: np.ndarray  # a, [Dv]
    hidden_bias: np.ndarray  # b, [Dh]
    visible_condition_coef: np.ndarray  # U, [Dv, Dl]
    hidden_condition_coef: np.ndarray  # V, [Dh, Dl]
    name: str = "CRBM"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.quadratic_coef = np.asarray(self.quadratic_coef, dtype=np.float64)
        self.visible_bias = np.asarray(self.visible_bias, dtype=np.float64).reshape(-1)
        self.hidden_bias = np.asarray(self.hidden_bias, dtype=np.float64).reshape(-1)
        self.visible_condition_coef = np.asarray(self.visible_condition_coef, dtype=np.float64)
        self.hidden_condition_coef = np.asarray(self.hidden_condition_coef, dtype=np.float64)
        dv, dh = self.visible_bias.size, self.hidden_bias.size
        if dv != VISIBLE_DIM or dh != HIDDEN_DIM:
            raise CRBMError(f"Visible/hidden dimensions must be {VISIBLE_DIM}/{HIDDEN_DIM}, got {dv}/{dh}")
        if self.quadratic_coef.shape != (dv, dh):
            raise CRBMError(f"W shape must be [{dv},{dh}]")
        if self.visible_condition_coef.shape[0] != dv:
            raise CRBMError("U row count does not match the visible dimension")
        if self.hidden_condition_coef.shape[0] != dh:
            raise CRBMError("V row count does not match the hidden dimension")
        if self.visible_condition_coef.shape[1] != self.hidden_condition_coef.shape[1]:
            raise CRBMError("U and V condition dimensions differ")
        for arr, name in (
            (self.quadratic_coef, "W"),
            (self.visible_bias, "a"),
            (self.hidden_bias, "b"),
            (self.visible_condition_coef, "U"),
            (self.hidden_condition_coef, "V"),
        ):
            if not np.all(np.isfinite(arr)):
                raise CRBMError(f"{name} contains non-finite values")

    @property
    def condition_dim(self) -> int:
        return int(self.visible_condition_coef.shape[1])

    @property
    def num_visible(self) -> int:
        return int(self.visible_bias.size)

    @property
    def num_hidden(self) -> int:
        return int(self.hidden_bias.size)

    def effective_fields(self, condition) -> tuple[np.ndarray, np.ndarray]:
        """Return A(c)=a+Uc and B(c)=b+Vc with shapes [B,Dv]/[B,Dh]."""
        c = _as_2d(condition, "condition")
        if c.shape[1] != self.condition_dim:
            raise CRBMError(f"Condition dimension must be {self.condition_dim}, got {c.shape[1]}")
        return self.visible_bias + c @ self.visible_condition_coef.T, self.hidden_bias + c @ self.hidden_condition_coef.T

    def hidden_prob(self, visible, condition) -> np.ndarray:
        """Conditional hidden-unit probabilities p(h=1 | v,c)."""
        v = _as_2d(visible, "visible")
        v, c = _align_rows(v, _as_2d(condition, "condition"), "visible")
        a_eff, b_eff = self.effective_fields(c)
        return _sigmoid(b_eff + v @ self.quadratic_coef)

    def visible_prob(self, hidden, condition) -> np.ndarray:
        """Conditional visible-unit probabilities p(v=1 | h,c)."""
        h = _as_2d(hidden, "hidden")
        h, c = _align_rows(h, _as_2d(condition, "condition"), "hidden")
        a_eff, _ = self.effective_fields(c)
        return _sigmoid(a_eff + h @ self.quadratic_coef.T)

    def free_energy(self, visible, condition) -> np.ndarray:
        """Per-sample free energy F(v,c) = -log sum_h exp(-E(v,h|c)), shape [B]."""
        v = _as_2d(visible, "visible")
        v, c = _align_rows(v, _as_2d(condition, "condition"), "visible")
        a_eff, b_eff = self.effective_fields(c)
        return -(v * a_eff).sum(axis=1) - _softplus(b_eff + v @ self.quadratic_coef).sum(axis=1)

    def gibbs_step(self, visible, condition, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """One full-block Gibbs transition: sample hidden units, then visible units."""
        v = _as_2d(visible, "visible")
        r = self.hidden_prob(v, condition)
        h = (rng.random(r.shape) < r).astype(np.float64)
        p = self.visible_prob(h, condition)
        v_new = (rng.random(p.shape) < p).astype(np.float64)
        return v_new, h

    def exact_hidden_log_weights(self, condition) -> tuple[np.ndarray, np.ndarray]:
        """Enumerate all 256 hidden states and return unnormalized log weights [B,256] and visible logits [B,Dv,256]."""
        c = _as_2d(condition, "condition")
        a_eff, b_eff = self.effective_fields(c)
        hidden = _hidden_table()
        vis_logits = a_eff[:, :, None] + (self.quadratic_coef @ hidden.T)[None, :, :]
        logw = b_eff @ hidden.T + _softplus(vis_logits).sum(axis=1)
        return logw, vis_logits

    def exact_marginal_gray(self, condition, n_horizons: int = HORIZONS) -> np.ndarray:
        """Exact 128-state marginal PMF indexed by Gray integer, shape [B,n_horizons,128].

        Given a hidden state, the 7 bits of each horizon are conditionally
        independent; this method mixes exactly over all 256 hidden states.
        """
        c = _as_2d(condition, "condition")
        logw, vis_logits = self.exact_hidden_log_weights(c)
        n_batch = c.shape[0]
        words = np.arange(STATES_PER_HORIZON, dtype=np.int64)[:, None]
        shifts = np.arange(7, dtype=np.int64)[None, :]
        bits = ((words >> shifts) & 1).astype(np.float64)  # [128,7]
        out = np.empty((n_batch, n_horizons, STATES_PER_HORIZON), dtype=np.float64)
        for h in range(n_horizons):
            logits = vis_logits[:, h * 7:(h + 1) * 7, :]  # [B,7,256]
            log1 = -_softplus(-logits)
            log0 = -_softplus(logits)
            # term[..., g, hstate] = sum_j bit[g,j] log1 + (1-bit) log0
            term1 = np.einsum("gj,bjh->bgh", bits, log1)
            term0 = np.einsum("gj,bjh->bgh", 1.0 - bits, log0)
            logq = term1 + term0 + logw[:, None, :]
            # First sum over the 256 hidden states to obtain unnormalized word mass,
            # then normalize over the 128 Gray integers. Do not divide each word by
            # its hidden-state sum, or every word would end up with mass 1.
            log_marg = np.logaddexp.reduce(logq, axis=2)  # [B,128]
            shifted = log_marg - np.max(log_marg, axis=1, keepdims=True)
            mass = np.exp(shifted)
            out[:, h, :] = mass / mass.sum(axis=1, keepdims=True)
        return out

    def exact_joint_gray(self, condition, n_horizons: int = HORIZONS) -> tuple[np.ndarray, np.ndarray]:
        """Exact joint reference with a shared hidden state.

        Returns ``(w, q_gray)``:

        * ``w``: ``[B,256]``, conditional weights of hidden state ``z``;
        * ``q_gray``: ``[B,4,128,256]``, ``q_gray[b,h,g,z] = p(g_h | z,c)``.

        The frozen Exact-IID semantics are
        ``p(v1..v4|c) = sum_z p(z|c) prod_h p(v_h|z,c)``. The four horizons are
        therefore dependent only through the shared hidden state ``z``; do not
        sample the four horizons independently from separate marginals.
        ``q_gray`` is normalized over the 128 Gray integers for each fixed ``z``.
        """
        c = _as_2d(condition, "condition")
        logw, vis_logits = self.exact_hidden_log_weights(c)
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        w = w / w.sum(axis=1, keepdims=True)
        n_batch = c.shape[0]
        words = np.arange(STATES_PER_HORIZON, dtype=np.int64)[:, None]
        shifts = np.arange(7, dtype=np.int64)[None, :]
        bits = ((words >> shifts) & 1).astype(np.float64)  # [128,7]
        q = np.empty((n_batch, n_horizons, STATES_PER_HORIZON, N_HIDDEN_STATES),
                     dtype=np.float64)
        for h in range(n_horizons):
            logits = vis_logits[:, h * 7:(h + 1) * 7, :]  # [B,7,256]
            log1 = -_softplus(-logits)
            log0 = -_softplus(logits)
            logq = (np.einsum("gj,bjh->bgh", bits, log1)
                    + np.einsum("gj,bjh->bgh", 1.0 - bits, log0))  # [B,128,256]
            qh = np.exp(logq - logq.max(axis=1, keepdims=True))
            qh = qh / qh.sum(axis=1, keepdims=True)
            q[:, h, :, :] = qh
        return w, q

    def exact_negative_stats(self, condition) -> dict:
        """Exact negative-phase sufficient statistics (exact summation over all 256 hidden states).

        Averages over the batch: ``mu_v``, ``mu_h``, ``M_vh``,
        ``U_stat = mu_v.T @ c / n``, ``V_stat = mu_h.T @ c / n``, plus the
        per-condition tensors and hidden-state weights. These are exact model
        expectations and serve as a reference for sampled negative phases, not
        as a sampler. CD-k samples both visible and hidden states with k Gibbs
        steps; Visible-RB samples only visible states and replaces hidden
        samples with their conditional expectation
        ``r = sigmoid(B(c) + W^T v)`` when averaging ``mu_h`` and ``M_vh``.
        """
        c = _as_2d(condition, "condition")
        logw, vis_logits = self.exact_hidden_log_weights(c)
        hidden = _hidden_table()
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        w = w / w.sum(axis=1, keepdims=True)
        r = _sigmoid(vis_logits)  # [B,Dv,256]
        mu_v = np.einsum("bih,bh->bi", r, w)
        mu_h = w @ hidden
        m_vh = np.einsum("bih,bh,hj->bij", r, w, hidden)
        n = c.shape[0]
        return {
            "mu_v": mu_v.mean(axis=0),
            "mu_h": mu_h.mean(axis=0),
            "M_vh": m_vh.mean(axis=0),
            "U_stat": mu_v.T @ c / n,
            "V_stat": mu_h.T @ c / n,
            "mu_v_cond": mu_v,
            "mu_h_cond": mu_h,
            "M_vh_cond": m_vh,
            "hidden_weights": w,
        }

    def exact_nll(self, visible, condition) -> np.ndarray:
        """Exact conditional negative log-likelihood ``-log p(v|c)``."""
        v = _as_2d(visible, "visible")
        c = _as_2d(condition, "condition")
        if v.shape[0] != c.shape[0]:
            raise CRBMError("visible and condition batch sizes do not match")
        a_eff, b_eff = self.effective_fields(c)
        logw, _ = self.exact_hidden_log_weights(c)
        log_z = np.logaddexp.reduce(logw, axis=1)
        log_pv = (v * a_eff).sum(axis=1) + _softplus(v @ self.quadratic_coef + b_eff).sum(axis=1) - log_z
        return -log_pv

    def parameter_sha256(self) -> str:
        h = hashlib.sha256()
        for key in sorted(
            (
                "hidden_bias",
                "hidden_condition_coef",
                "quadratic_coef",
                "visible_bias",
                "visible_condition_coef",
            )
        ):
            arr = np.ascontiguousarray(getattr(self, key), dtype=np.float64)
            h.update(key.encode("utf-8"))
            h.update(arr.tobytes(order="C"))
        return h.hexdigest()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "metadata": self.metadata,
            "params_sha256": self.parameter_sha256(),
            "arrays": {
                "quadratic_coef": self.quadratic_coef,
                "visible_bias": self.visible_bias,
                "hidden_bias": self.hidden_bias,
                "visible_condition_coef": self.visible_condition_coef,
                "hidden_condition_coef": self.hidden_condition_coef,
            },
        }

    def save(self, path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            quadratic_coef=self.quadratic_coef,
            visible_bias=self.visible_bias,
            hidden_bias=self.hidden_bias,
            visible_condition_coef=self.visible_condition_coef,
            hidden_condition_coef=self.hidden_condition_coef,
            params_sha256=np.asarray(self.parameter_sha256()),
            name=np.asarray(self.name),
        )
        return self.parameter_sha256()

    @classmethod
    def load(cls, path) -> "CRBM":
        p = Path(path)
        if p.suffix == ".pt":
            return cls.from_frozen_checkpoint(p)
        with np.load(path, allow_pickle=False) as z:
            return cls(
                quadratic_coef=z["quadratic_coef"],
                visible_bias=z["visible_bias"],
                hidden_bias=z["hidden_bias"],
                visible_condition_coef=z["visible_condition_coef"],
                hidden_condition_coef=z["hidden_condition_coef"],
                name=str(np.asarray(z["name"])) if "name" in z.files else "CRBM",
            )

    @classmethod
    def from_frozen_checkpoint(cls, path, *, gpu: str | None = None, strategy: str | None = None) -> "CRBM":
        """Read a frozen ``FINAL.pt`` checkpoint (``linear_bias`` stores a||b).

        The frozen checkpoint's ``model_state`` has four keys: ``quadratic_coef``,
        ``linear_bias`` (the first 28 entries are the visible bias and the next
        8 are the hidden bias), ``visible_condition_coef`` and
        ``hidden_condition_coef``. Loading must not require the caller to
        pre-convert the checkpoint; this method loads it read-only and preserves
        the original float32 parameter identity so it can be verified
        byte-for-byte against the frozen ``param_sha256``.
        """
        try:
            import torch
        except Exception as exc:  # noqa: BLE001 - give a clear message when torch is missing
            raise CRBMError(
                "Reading a frozen .pt checkpoint requires torch; convert it to NPZ first or install CPU torch"
            ) from exc
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        model_state = payload.get("model_state", payload)
        required = ("quadratic_coef", "linear_bias",
                    "visible_condition_coef", "hidden_condition_coef")
        missing = [k for k in required if k not in model_state]
        if missing:
            raise CRBMError(f"Frozen checkpoint is missing fields {missing}")
        w = np.asarray(model_state["quadratic_coef"].detach().cpu().numpy(), dtype=np.float64)
        lin = np.asarray(model_state["linear_bias"].detach().cpu().numpy(), dtype=np.float64).reshape(-1)
        u = np.asarray(model_state["visible_condition_coef"].detach().cpu().numpy(), dtype=np.float64)
        v = np.asarray(model_state["hidden_condition_coef"].detach().cpu().numpy(), dtype=np.float64)
        if lin.size != w.shape[0] + w.shape[1]:
            raise CRBMError(f"linear_bias length {lin.size} does not equal {w.shape[0]}+{w.shape[1]}")
        stored_sha = payload.get("param_sha256") or payload.get("params_sha256")
        meta = {
            "source": "FROZEN_PT_CHECKPOINT",
            "path": str(path),
            "gpu": gpu if gpu is not None else (payload.get("gpu") or payload.get("model_id")),
            "strategy": strategy if strategy is not None else (payload.get("strategy") or payload.get("arm")),
            "seed": payload.get("seed"),
            "step": payload.get("step") or payload.get("global_step"),
            "checkpoint_param_sha256": stored_sha,
            "frozen_float32_param_sha256": frozen_param_sha256_f32(
                model_state, torch=torch
            ),
        }
        model = cls(
            quadratic_coef=w,
            visible_bias=lin[: w.shape[0]],
            hidden_bias=lin[w.shape[0]:],
            visible_condition_coef=u,
            hidden_condition_coef=v,
            name=str(payload.get("run_id", "FROZEN_CRBM")),
            metadata=meta,
        )
        return model


def frozen_param_sha256_f32(model_state: dict, *, torch=None) -> str:
    """Reproduce the float32 byte hash of the frozen ``model.param_sha256``.

    The frozen implementation iterates over ``sorted(state_dict.keys())`` and
    hashes each key name followed by the contiguous float32 bytes of its
    parameter. This implementation uses float64 by default, so this function is
    provided separately to verify that loaded parameters match the frozen
    checkpoint byte-for-byte.
    """
    h = hashlib.sha256()
    for key in sorted(model_state.keys()):
        value = model_state[key]
        if hasattr(value, "detach"):
            arr = value.detach().cpu().numpy()
        else:
            arr = np.asarray(value)
        h.update(str(key).encode("utf-8"))
        h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes(order="C"))
    return h.hexdigest()


def initialise_crbm(condition_dim: int, *, seed: int = 42, scale: float = 0.01) -> CRBM:
    """Small random parameter initialization; for offline demos and tests only, not a frozen model.

    Real frozen models must be loaded from the parameter files registered in
    ``assets/registry.json``; this function is not used to generate any formal
    research result.
    """
    rng = np.random.default_rng(int(seed))
    dv, dh = VISIBLE_DIM, HIDDEN_DIM
    return CRBM(
        quadratic_coef=rng.normal(0.0, scale, size=(dv, dh)),
        visible_bias=np.zeros(dv),
        hidden_bias=np.zeros(dh),
        visible_condition_coef=rng.normal(0.0, scale, size=(dv, int(condition_dim))),
        hidden_condition_coef=rng.normal(0.0, scale, size=(dh, int(condition_dim))),
    )

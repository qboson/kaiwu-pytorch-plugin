"""Classical probabilistic forecast baselines: Persistence, ETS and Residual LSTM.

The model scope follows the customer delivery boundary:

* Persistence: frozen empirical residual probability baseline;
* ETS: frozen log1p-normal statistical probability baseline, X=(exp(Z)-1)_+;
* Residual LSTM: residual probability model with 2 layers x 64 hidden units,
  18-dimensional condition sequence, 11-dimensional tail and 4x128 logits.

LightGBM, Residual-LightGBM and the earlier direct-demand LSTM are not part of
the customer software or the main ranking; their internal research provenance is
recorded only in ``docs/SOURCE_TRACEABILITY.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

from .metrics import aggregate_duplicate_atoms


class BaselineError(RuntimeError):
    """Baseline input or parameter error."""


def lstm_view(conditions: np.ndarray, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Flat condition vector -> frozen LSTM ``[N,W,18]`` sequence + 11-dimensional tail.

    Frozen storage order is blocked as ``[Sg(W*6), Sc(W*6), Y(W*6), active(6), calendar(5)]``.
    Reshaping the whole ``18W`` segment directly to ``[W,18]`` would scramble
    feature identity; the three history blocks must be reshaped separately and
    concatenated along the feature axis. This view is a lossless rearrangement.
    """
    c = np.asarray(conditions, dtype=np.float32)
    if c.ndim != 2 or c.shape[1] != 18 * int(W) + 11:
        raise BaselineError(f"Condition shape {c.shape} is not [N,{18 * int(W) + 11}]")
    n = c.shape[0]
    bw = 6 * int(W)
    sg = c[:, :bw].reshape(n, int(W), 6)
    sc = c[:, bw:2 * bw].reshape(n, int(W), 6)
    y = c[:, 2 * bw:3 * bw].reshape(n, int(W), 6)
    seq = np.concatenate([sg, sc, y], axis=-1)
    tail = c[:, 3 * bw:3 * bw + 11]
    return seq, tail


def load_persistence_residuals(path) -> tuple["PersistenceLaw", dict]:
    """Load the frozen Persistence residual library (``residual_h1..h4``, ``residuals`` or ``train_residuals``).

    Returns the empirical joint residual law and source identity; it does not
    fit, interpolate or resample training data.
    """
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        raise BaselineError(f"Persistence residual library does not exist: {p}")
    with np.load(p, allow_pickle=False) as z:
        files = list(z.files)
        if all(f"residual_h{h}" in files for h in range(1, 5)):
            residuals = np.stack(
                [np.asarray(z[f"residual_h{h}"], dtype=np.float64)
                 for h in range(1, 5)], axis=1,
            )
            key = "residual_h1..h4"
        elif "residuals" in files:
            residuals = np.asarray(z["residuals"], dtype=np.float64)
            key = "residuals"
        elif "train_residuals" in files:
            residuals = np.asarray(z["train_residuals"], dtype=np.float64)
            key = "train_residuals"
        else:
            raise BaselineError(f"No frozen residual array found in {p}")
        train_origins = np.asarray(z["train_origins"], dtype=np.int64) \
            if "train_origins" in files else None
        identity = {
            "path": str(p),
            "array_key": key,
            "n_rows": int(residuals.shape[0]),
            "train_origins": (
                [int(train_origins[0]), int(train_origins[-1])]
                if train_origins is not None and train_origins.size else None
            ),
        }
    return PersistenceLaw(residuals=residuals), identity


def load_ets_fit(path) -> dict:
    """Load frozen ETS(A,N,N) Train-only fit parameters.

    Only a frozen JSON that has converged and declares ``train_only`` is
    accepted; parameters are not re-fitted.
    """
    import json
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        raise BaselineError(f"ETS fit parameters do not exist: {p}")
    fit = json.loads(p.read_text(encoding="utf-8"))
    for key in ("alpha", "sigma2", "level_fit_end", "fit_end"):
        if key not in fit:
            raise BaselineError(f"ETS fit parameters are missing {key}")
    if not bool(fit.get("converged", False)):
        raise BaselineError("Frozen ETS fit did not converge")
    if not bool(fit.get("train_only", False)):
        raise BaselineError("Frozen ETS fit does not declare train_only")
    if not 0.0 < float(fit["alpha"]) < 1.0 or float(fit["sigma2"]) <= 0.0:
        raise BaselineError("Invalid ETS alpha/sigma2")
    return fit


@dataclass
class PersistenceLaw:
    """Origin-anchored empirical residual law: atoms are max(0, anchor + Train residual).

    The caller supplies the anchor. The frozen Train path uses the last-frame
    float32 standardized demand inverse transform; Validation/Fit/Assessment/Test
    use raw ``Y[origin, gpu]``.
    """

    residuals: np.ndarray
    name: str = "Persistence"

    def __post_init__(self) -> None:
        r = np.asarray(self.residuals, dtype=np.float64)
        if r.ndim != 2 or r.shape[1] != 4 or r.shape[0] < 1:
            raise BaselineError("Persistence residuals shape must be [n,4]")
        if not np.all(np.isfinite(r)):
            raise BaselineError("Persistence residuals contain non-finite values")
        self.residuals = r

    def pmf(self, anchor: float, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """Return physical atoms and empirical mass; duplicate atoms are merged."""
        atoms = np.maximum(0.0, float(anchor) + self.residuals[:, int(horizon)])
        return aggregate_duplicate_atoms(np.full(atoms.size, 1.0 / atoms.size), atoms)

    def sample(self, anchor: float, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Draw paths from empirical joint residual rows; within-row dependence across horizons is preserved."""
        idx = rng.integers(0, self.residuals.shape[0], size=int(n_samples))
        return np.maximum(0.0, float(anchor) + self.residuals[idx])

    def joint_pmf_matrix(self, anchor: float) -> tuple[np.ndarray, np.ndarray]:
        """Return 4 x n_rows residual atoms and empirical mass (used by the historical Copula module)."""
        atoms = np.maximum(0.0, float(anchor) + self.residuals.T)
        p = np.full(atoms.shape, 1.0 / self.residuals.shape[0], dtype=np.float64)
        return atoms, p


def ets_filtered_levels(
    y_series,
    *,
    fit_end: int,
    level_fit_end: float,
    alpha: float,
    origins,
) -> dict[int, float]:
    """Filter observed hours one by one to the requested Origins using frozen parameters.

    Starting from the Train-end level ``level_fit_end``, the frozen ETS level at
    an Origin is obtained by reading observed ``Y`` from ``fit_end+1`` through
    ``origin`` and updating
    ``level <- level + alpha * (log1p(max(Y,0)) - level)``. Parameters are not
    re-estimated, and Validation observations do not enter the fit.
    """
    y = np.asarray(y_series, dtype=np.float64).reshape(-1)
    o = np.asarray(origins, dtype=np.int64).reshape(-1)
    fe = int(fit_end)
    if y.size <= fe or o.size == 0:
        raise BaselineError("ETS filtering input is empty or the series is too short")
    if int(o.min()) <= fe or int(o.max()) >= y.size:
        raise BaselineError("ETS Origin must be in (fit_end, len(y_series))")
    if not np.isfinite(float(level_fit_end)) or not 0.0 < float(alpha) < 1.0:
        raise BaselineError("Invalid frozen ETS level or alpha")
    z = np.log1p(np.maximum(y, 0.0))
    level = float(level_fit_end)
    want = set(int(v) for v in o)
    out: dict[int, float] = {}
    for t in range(fe + 1, int(o.max()) + 1):
        level = level + float(alpha) * (float(z[t]) - level)
        if t in want:
            out[t] = float(level)
    missing = sorted(want - set(out))
    if missing:
        raise BaselineError(f"ETS filtering did not cover Origins: {missing[:3]}")
    return out


def ets_horizon_laws(fit: dict, level: float, horizons: int = 4) -> list["ETSLaw"]:
    """Build the four-horizon forecast laws from the frozen fit and the Origin level.

    ``sigma_h^2 = sigma2 * (1 + (h-1) * alpha^2)``, matching ``sigma_h`` in the
    frozen ``dev_final_pmf.npz``.
    """
    a = float(fit["alpha"])
    s2 = float(fit["sigma2"])
    laws = []
    for h in range(1, int(horizons) + 1):
        sig = float(np.sqrt(s2 * (1.0 + (h - 1) * a * a)))
        laws.append(ETSLaw(level=float(level), sigma=sig))
    return laws


@dataclass
class ETSLaw:
    """Frozen ETS continuous law: ``X = max(0, expm1(Z)), Z~Normal(level, sigma^2)``."""

    level: float
    sigma: float
    name: str = "ETS"

    def __post_init__(self) -> None:
        if not np.isfinite(self.level) or not np.isfinite(self.sigma) or self.sigma < 0.0:
            raise BaselineError("Invalid ETS level/sigma")

    @property
    def support_lo(self) -> float:
        return 0.0

    @property
    def support_hi(self) -> float:
        return float("inf")

    def atom_at_zero(self) -> float:
        if self.sigma <= 0.0:
            return 1.0 if self.level <= 0.0 else 0.0
        return float(ndtr(-self.level / self.sigma))

    def cdf(self, x) -> np.ndarray:
        xx = np.asarray(x, dtype=np.float64)
        scalar = xx.ndim == 0
        xx = np.atleast_1d(xx)
        out = np.zeros_like(xx)
        if self.sigma <= 0.0:
            atom = float(max(0.0, np.expm1(self.level)))
            out[:] = (xx >= atom).astype(np.float64)
        else:
            mask = xx >= 0.0
            out[mask] = ndtr((np.log1p(xx[mask]) - self.level) / self.sigma)
        return float(out[0]) if scalar else out

    def cdf_lt(self, x) -> np.ndarray:
        xx = np.asarray(x, dtype=np.float64)
        scalar = xx.ndim == 0
        xx = np.atleast_1d(xx)
        out = np.zeros_like(xx)
        if self.sigma <= 0.0:
            atom = float(max(0.0, np.expm1(self.level)))
            out[:] = (xx > atom).astype(np.float64)
        else:
            mask = xx > 0.0
            out[mask] = ndtr((np.log1p(xx[mask]) - self.level) / self.sigma)
        return float(out[0]) if scalar else out

    def quantile(self, tau: float) -> float:
        tau = float(tau)
        if not 0.0 <= tau <= 1.0:
            raise BaselineError("tau out of range [0,1]")
        if tau <= 0.0:
            return 0.0
        if tau >= 1.0:
            return float(max(0.0, np.expm1(self.level + 10.0 * max(self.sigma, 1e-12))))
        if self.sigma <= 0.0:
            return float(max(0.0, np.expm1(self.level)))
        return float(max(0.0, np.expm1(self.level + self.sigma * float(ndtri(tau)))))

    def mean(self) -> float:
        if self.sigma <= 0.0:
            return float(max(0.0, np.expm1(self.level)))
        mu, sig = float(self.level), float(self.sigma)
        return float(np.exp(mu + 0.5 * sig * sig) * ndtr((mu + sig * sig) / sig) - ndtr(mu / sig))

    def pit_mid(self, y: float) -> float:
        lo = float(self.cdf_lt(float(y)))
        hi = float(self.cdf(float(y)))
        return float(lo + 0.5 * (hi - lo))

    def grid_pmf(self, edges) -> np.ndarray:
        """Frozen common-grid projection: ``F(e1), F(e2)-F(e1), ..., 1-F(e_{n-1})``."""
        e = np.asarray(edges, dtype=np.float64).reshape(-1)
        if e.size < 2 or np.any(~np.isfinite(e[1:-1])) or np.any(np.diff(e) <= 0.0):
            raise BaselineError("Invalid ETS grid edges")
        f = np.asarray(self.cdf(e), dtype=np.float64)
        p = np.empty(e.size - 1, dtype=np.float64)
        p[0] = f[1]
        p[1:-1] = f[2:-1] - f[1:-2]
        p[-1] = 1.0 - f[-2]
        return np.maximum(p, 0.0)

    def crps(self, y: float) -> float:
        """Frozen CRPS evaluated with bounded numerical quadrature; no infinite integration."""
        yy = float(y)
        if yy < 0.0:
            raise BaselineError("ETS CRPS requires y>=0")
        if self.sigma <= 0.0:
            return abs(max(0.0, np.expm1(self.level)) - yy)
        mu, sig = float(self.level), float(self.sigma)
        upper = max(1.0, yy + 1.0, float(np.exp(min(mu + 8.0 * sig, 700.0))))
        for _ in range(7):
            tail = float(ndtr(-(np.log1p(upper) - mu) / sig))
            if tail <= 1e-12 or upper > 1e300:
                break
            upper = float(min(upper * 2.0 + 1.0, 1e300))
        f = lambda t: float(self.cdf(t))
        total = 0.0
        if yy > 0.0:
            total += float(quad(lambda t: f(t) ** 2, 0.0, yy, epsabs=1e-11, epsrel=1e-11, limit=200)[0])
        total += float(quad(lambda t: (1.0 - f(t)) ** 2, max(yy, 0.0), upper,
                            epsabs=1e-11, epsrel=1e-11, limit=200)[0])
        if not np.isfinite(total):
            raise BaselineError(f"ETS CRPS is non-finite: y={yy}")
        return float(total)


class CRPSLSTM:
    """2x64 residual LSTM; torch is imported only when actually instantiated."""

    def __init__(self, W: int = 24, hidden: int = 64, layers: int = 2, dropout: float = 0.0):
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.W = int(W)
                self.lstm = nn.LSTM(
                    input_size=18, hidden_size=int(hidden), num_layers=int(layers),
                    dropout=float(dropout), batch_first=True,
                )
                self.head = nn.Linear(int(hidden) + 11, 4 * 128)

            def forward(self, seq, tail):
                out, _ = self.lstm(seq)
                z = __import__("torch").cat([out[:, -1, :], tail], dim=-1)
                logits = self.head(z).reshape(-1, 4, 128)
                return __import__("torch").softmax(logits, dim=-1)

        self.net = _Net()

    def load_state_dict(self, state: dict) -> None:
        self.net.load_state_dict(state, strict=True)

    @classmethod
    def from_checkpoint(cls, path, W: int) -> "CRPSLSTM":
        """Build the model from a frozen ``E*.pt`` raw state-dict (CPU, read-only)."""
        import torch

        model = cls(W)
        state = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        if not isinstance(state, dict):
            raise BaselineError(f"{path} is not an LSTM state-dict")
        model.load_state_dict(state)
        return model

    def predict_pmf(self, seq, tail) -> np.ndarray:
        import torch

        sq = torch.as_tensor(np.asarray(seq), dtype=torch.float32)
        tl = torch.as_tensor(np.asarray(tail), dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            p = self.net(sq, tl).detach().cpu().numpy()
        return p.astype(np.float64)


def residual_lstm_crps_torch(probs, support, y):
    """Differentiable discrete CRPS, mathematically consistent with the evaluator (training only)."""
    import torch

    c = support.reshape(1, 1, -1) if support.dim() == 1 else (
        support.reshape(1, support.shape[0], support.shape[1]) if support.dim() == 2 else support
    )
    if c.shape[-1] != probs.shape[-1]:
        raise BaselineError("support and PMF trailing dimensions do not match")
    yy = y.unsqueeze(-1)
    f = torch.cumsum(probs, dim=-1)
    s = torch.cumsum(probs * c, dim=-1)
    s_prev = torch.cat([torch.zeros_like(s[..., :1]), s[..., :-1], ], dim=-1)
    term = c * (2.0 * f - probs - 1.0) + s[..., -1:] - s - s_prev
    first = torch.sum(probs * torch.abs(c - yy), dim=-1)
    second = 0.5 * torch.sum(probs * term, dim=-1)
    return torch.mean(first - second)


def train_residual_lstm(
    model: CRPSLSTM,
    seq_train,
    tail_train,
    y_train,
    support,
    *,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict:
    """Frozen Residual LSTM training recipe; runs only when explicitly called."""
    import torch

    torch.manual_seed(int(seed))
    device = "cpu"
    model.net.to(device)
    opt = torch.optim.Adam(model.net.parameters(), lr=float(lr))
    seq = torch.as_tensor(np.asarray(seq_train), dtype=torch.float32)
    tail = torch.as_tensor(np.asarray(tail_train), dtype=torch.float32)
    yy = torch.as_tensor(np.asarray(y_train), dtype=torch.float32)
    sup = torch.as_tensor(np.asarray(support), dtype=torch.float32)
    n = seq.shape[0]
    history = []
    for epoch in range(1, int(epochs) + 1):
        order = torch.randperm(n)
        losses = []
        for start in range(0, n, int(batch_size)):
            idx = order[start:start + int(batch_size)]
            opt.zero_grad()
            probs = model.net(seq[idx], tail[idx])
            loss = residual_lstm_crps_torch(probs, sup, yy[idx])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": epoch, "loss_mean": float(np.mean(losses))})
    return {"history": history, "epochs": int(epochs), "batch_size": int(batch_size), "lr": float(lr)}

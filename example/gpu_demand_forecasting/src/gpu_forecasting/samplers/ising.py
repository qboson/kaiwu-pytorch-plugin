"""Ising energy embedding and spin decoding.

The frozen map embeds the 28 visible bits and 8 hidden bits as 36 Ising spins
``s = 2x - 1`` (bit 0 -> -1, bit 1 -> +1) and appends one auxiliary spin fixed
to +1, giving a 37 x 37 symmetric matrix ``J``. The energy is
``H(s) = -s^T J s`` and satisfies ``H(s) - E(v,h) = C`` with the additive
constant ``C = 0.5*sum(a) + 0.5*sum(b) + 0.25*sum(W)``. Because the difference
is only an additive constant, SA samples the same joint distribution at the
effective target temperature 1.0.

Energy scaling convention: ``J`` uses fixed 1/8 and 1/4 scaling; this is frozen
Kaiwu embedding semantics and must not be recalibrated on the customer side.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VISIBLE_DIM = 28
HIDDEN_DIM = 8
N_SPINS = VISIBLE_DIM + HIDDEN_DIM + 1
ENERGY_CONSTANT = 0.5  # only for verification; the actual constant is computed from the parameters


class IsingError(RuntimeError):
    """Ising embedding or spin decoding error."""


def build_ising(a: np.ndarray, b: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Construct the 37x37 symmetric Ising matrix from effective fields and the coupling matrix.

    The 28 visible bits and 8 hidden bits map to spins ``s = 2x - 1``, and one
    auxiliary spin is fixed to +1. Off-diagonal blocks use ``W/8`` and linear terms
    use ``a/4``, ``b/4`` plus row-sum corrections so that ``H = E + C`` exactly.
    """
    a, b, w = (np.asarray(x, dtype=np.float64) for x in (a, b, W))
    dv, dh = a.size, b.size
    if w.shape != (dv, dh):
        raise IsingError(f"W shape must be [{dv},{dh}]")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(w))):
        raise IsingError("Ising parameters contain non-finite values")
    n = dv + dh
    J = np.zeros((n + 1, n + 1), dtype=np.float64)
    J[:dv, dv:-1] = w / 8.0
    J[dv:-1, :dv] = w.T / 8.0
    cs = np.zeros(n, dtype=np.float64)
    cs[:dv] = w.sum(axis=1) / 8.0
    cs[dv:] = w.sum(axis=0) / 8.0
    ib = np.concatenate([a, b]) / 4.0 + cs
    J[:n, -1] = ib
    J[-1, :n] = ib
    return J


def ising_energy(spins: np.ndarray, J: np.ndarray) -> np.ndarray:
    """``H(s) = -s^T J s``, returned per batch."""
    s = np.asarray(spins, dtype=np.float64)
    return -np.einsum("bi,ij,bj->b", s, J, s)


def crbm_energy_bits(bits: np.ndarray, a: np.ndarray, b: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Original CRBM energy ``E(v,h)`` in bit representation."""
    x = np.asarray(bits, dtype=np.float64)
    dv = a.size
    v, h = x[:, :dv], x[:, dv:]
    return -(v @ a + h @ b + np.sum((v @ W) * h, axis=1))


def spin_constant(a: np.ndarray, b: np.ndarray, W: np.ndarray) -> float:
    """Fixed additive constant between CRBM energy and Ising energy, ``H = E + C``."""
    return float(0.5 * np.sum(a) + 0.5 * np.sum(b) + 0.25 * np.sum(W))


def verify_energy_mapping(
    a: np.ndarray,
    b: np.ndarray,
    W: np.ndarray,
    *,
    n_states: int = 4096,
    seed: int = 20261211,
) -> dict:
    """Check ``H - E - C = 0`` on random bit states."""
    a, b, w = (np.asarray(x, dtype=np.float64) for x in (a, b, W))
    dv, dh = a.size, b.size
    J = build_ising(a, b, w)
    rng = np.random.default_rng(int(seed) + dv + dh)
    x = rng.integers(0, 2, size=(int(n_states), dv + dh)).astype(np.float64)
    e = crbm_energy_bits(x, a, b, w)
    s = np.column_stack([2.0 * x - 1.0, np.ones(len(x))])
    h = ising_energy(s, J)
    c = spin_constant(a, b, w)
    err = float(np.max(np.abs(h - e - c)))
    return {
        "max_abs_H_minus_E_minus_C": err,
        "constant_C": c,
        "n_states_checked": int(len(x)),
        "n_spins": int(N_SPINS),
        "passed": bool(err <= 1e-10),
    }


def decode_spins(spins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spin matrix -> visible bits, hidden bits and auxiliary spin.

    The frozen protocol requires the auxiliary spin to be fixed at +1. If it were
    returned as -1, the constant term of the Ising embedding would flip sign and
    the sampling distribution would no longer match the CRBM joint distribution;
    this must be rejected explicitly rather than silently accepting it and
    flipping visible states through ``(x*aux+1)//2``.
    """
    s = np.asarray(spins)
    if s.ndim != 2 or s.shape[1] != N_SPINS:
        raise IsingError(f"Spin matrix shape must be [N,{N_SPINS}]")
    if not np.all(np.isin(s, [-1, 1])):
        raise IsingError("Spin values must be -1 or +1")
    aux = s[:, -1].astype(np.int8)
    if not np.all(aux == 1):
        raise IsingError("Auxiliary spin must be fixed at +1")
    bits = ((s[:, :VISIBLE_DIM + HIDDEN_DIM] + 1) // 2).astype(np.int8)
    if not np.all(np.isin(bits, [0, 1])):
        raise IsingError("Spin decoding failed")
    return bits[:, :VISIBLE_DIM], bits[:, VISIBLE_DIM:], aux


@dataclass
class IsingProblem:
    """Ising solve object for a single conditioned Origin."""

    a: np.ndarray
    b: np.ndarray
    W: np.ndarray
    J: np.ndarray
    seed: int = 0

    @classmethod
    def from_model(cls, model, condition, *, seed: int = 0) -> "IsingProblem":
        c = np.asarray(condition, dtype=np.float64).reshape(1, -1)
        a_eff, b_eff = model.effective_fields(c)
        w = model.quadratic_coef
        return cls(a=a_eff[0], b=b_eff[0], W=w, J=build_ising(a_eff[0], b_eff[0], w), seed=int(seed))

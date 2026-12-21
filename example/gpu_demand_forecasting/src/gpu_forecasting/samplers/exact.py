"""Exact CRBM marginals and Exact-IID joint reference.

Exact marginals are the model's own conditional distribution computed exactly;
they are suitable for:

* mathematical Oracle, energy mapping and sampling-fidelity diagnostics;
* Exact negative-phase reference during training;
* the ``CRBM exact probability reference`` used in math and training/inference
  isolation diagnostics.

They are not a replacement for real Gibbs or SA and do not participate in the
final main ranking.

The frozen Exact-IID semantics are joint sampling with a **shared hidden state**:

    p(v1..v4 | c) = sum_z p(z | c) prod_h p(v_h | z, c)

First draw hidden state ``z``, then invert ``q(v_h | z,c)`` at each horizon. The
four horizons are not independent marginals; sampling each horizon separately
from its marginal would discard the cross-horizon dependence induced by the
shared hidden state.
"""
from __future__ import annotations

import numpy as np

from ..crbm import CRBM
from ..encoding import physical_to_gray_table, STATES_PER_HORIZON
from ..metrics import aggregate_duplicate_atoms, empirical_pmf


class ExactError(RuntimeError):
    """Exact marginal input or dimension error."""


def exact_marginal_gray(model: CRBM, condition) -> np.ndarray:
    """Return the exact PMF indexed by Gray integer, shape ``[B,4,128]``."""
    return model.exact_marginal_gray(condition)


def exact_marginal_physical(
    model: CRBM,
    condition,
    *,
    codec,
    anchor: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return physical atoms and exact mass for each horizon (duplicate atoms merged)."""
    gray = model.exact_marginal_gray(condition)
    if gray.shape[0] != 1:
        raise ExactError("Single-Origin exact marginal requires batch=1")
    out = []
    for h in range(gray.shape[1]):
        # The mass of physical code k is the mass of Gray integer gray(k).
        p_phys = gray[0, h][physical_to_gray_table()]
        atoms = np.maximum(0.0, float(anchor) + codec.centres[h].astype(np.float64))
        atoms_u, mass = aggregate_duplicate_atoms(p_phys, atoms)
        out.append((atoms_u, mass))
    return out


def exact_joint_gray(model: CRBM, condition) -> tuple[np.ndarray, np.ndarray]:
    """Single-condition shared-hidden-state exact joint structure ``(w, q_gray)``."""
    w, q = model.exact_joint_gray(condition)
    if w.shape[0] != 1:
        raise ExactError("Exact-IID single Origin requires batch=1")
    return w[0], q[0]


def exact_iid_joint_codes(
    model: CRBM,
    condition,
    *,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Draw physical state codes for the four horizons following the frozen ``sample_codes`` rule.

    Returns ``(codes, meta)`` where ``codes`` has shape ``[n,4]``, in the same
    physical-code order as ``DDAHCodec.decode_demand``. The RNG consumption order
    must match the frozen implementation: first draw the shared hidden state with
    ``choice``, then draw ``[n,4]`` uniforms at once.
    """
    if int(n_samples) < 1:
        raise ExactError("Exact-IID sample count must be positive")
    w, q_gray = exact_joint_gray(model, condition)
    # Reorder Gray-indexed probabilities to physical-code order, as in frozen joint.physical.
    q_phys = np.take(q_gray, physical_to_gray_table(), axis=1)   # [4,128,256]
    # The frozen joint.mixture stores q with layout [256,4,128] (hidden state first):
    # indexing q[z] yields [n,4,128], then accumulate along the state axis. Indexing
    # z on a [4,128,256] array would wrongly apply the hidden-state index to the
    # horizon axis.
    q_z_first = np.transpose(q_phys, (2, 0, 1))                 # [256,4,128]
    z = rng.choice(w.size, size=int(n_samples), p=w)
    u = rng.random((int(n_samples), q_z_first.shape[1]))
    c = np.cumsum(q_z_first[z], axis=-1)
    c[..., -1] = 1.0
    ix = np.sum(c <= u[..., None], axis=-1).astype(np.int64)
    if ix.shape != (int(n_samples), q_z_first.shape[1]):
        raise ExactError("Exact-IID state code shape error")
    if np.any(ix < 0) or np.any(ix >= STATES_PER_HORIZON):
        raise ExactError("Exact-IID state codes out of range")
    meta = {
        "algorithm": "EXACT_SHARED_HIDDEN_IID",
        "joint_semantics": "p(v1..v4|c)=sum_z p(z|c)prod_h p(v_h|z,c)",
        "shared_hidden_states": int(w.size),
        "n_hidden_states_used": int(np.unique(z).size),
        "rng_order": "choice_z_then_random_n4",
        "n_samples": int(n_samples),
    }
    return ix, meta


def exact_iid_joint_samples(
    model: CRBM,
    condition,
    *,
    codec,
    anchor: float,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return physical demand paths ``[n,4]``, physical state codes ``[n,4]`` and metadata."""
    codes, meta = exact_iid_joint_codes(
        model, condition, n_samples=int(n_samples), rng=rng
    )
    values = codec.decode_demand(codes, float(anchor))
    meta["anchor"] = float(anchor)
    return values, codes, meta


def exact_negative_stats(model: CRBM, condition) -> dict:
    """Exact negative-phase statistics; for Exact training reference and diagnostics."""
    return model.exact_negative_stats(condition)


def exact_nll(model: CRBM, visible_bits, condition) -> np.ndarray:
    """Exact conditional NLL."""
    return model.exact_nll(visible_bits, condition)


def exact_joint_marginal_check(model: CRBM, condition) -> dict:
    """Check that marginalizing the shared-hidden-state joint matches the per-horizon exact marginal."""
    w, q = model.exact_joint_gray(condition)
    w1, q1 = w[0], q[0]
    joint_marg = np.einsum("z,hgz->hg", w1, q1)  # Gray index
    direct = model.exact_marginal_gray(condition)[0]
    return {
        "max_abs_joint_marginal_minus_direct": float(np.max(np.abs(joint_marg - direct))),
        "hidden_weight_sum_error": float(abs(w1.sum() - 1.0)),
        "q_normalization_error": float(np.max(np.abs(q1.sum(axis=1) - 1.0))),
    }

"""Equal-sample gradient diagnostics for Gibbs CD-k versus SA Visible-RB.

The diagnostic compares negative-phase estimator variance on identical
parameter snapshots.  It does not train a model, draw new SA solver samples
or call any external SDK: historical diagnostic snapshots already contain the
batch indices, data-initialised visible states, positive statistics, Exact
negative-phase reference and the stored strategy gradient.  Gibbs variants
are generated deterministically on CPU from the same snapshot parameters.

Tensor conventions
------------------
``W`` is ``[Dv, Dh]`` (28 visible x 8 hidden binary units);
``a`` is ``[Dv]``; ``b`` is ``[Dh]``; ``U`` is ``[Dv, Dc]``;
``V`` is ``[Dh, Dc]``; ``c`` is the condition batch ``[B, Dc]``;
``v_data`` is the data-initialised visible batch ``[B, Dv]``.
``gibbs_samples`` returns visible samples ``[B, S, Dv]`` and raw hidden
samples ``[B, S, Dh]``.  Visible-RB replaces the sampled hidden state by its
conditional expectation ``r = sigmoid(v W + B(c))`` with
``B(c) = b + c V^T`` broadcast per condition, which analytically averages
the hidden layer given each visible sample.

Frozen gradient keys
--------------------
``quadratic_coef`` is ``M_vh^neg - M_vh^pos``;
``linear_bias`` concatenates visible/hidden mean differences;
``visible_condition_coef`` and ``hidden_condition_coef`` are the condition
cross-moment differences.  The sign convention here matches the historical
EXP-03 diagnostic records; it is not the SGD update direction used by
``training.assemble_grads``.
"""
from __future__ import annotations

import hashlib

import numpy as np

PARAMS = (
    "quadratic_coef",
    "linear_bias",
    "visible_condition_coef",
    "hidden_condition_coef",
)
BLOCKS = ("W", "a", "b", "U", "V")
VISIBLE_DIM = 28
HIDDEN_DIM = 8
DEFAULT_K = 5
DEFAULT_SAMPLES = 32


class GradientDiagnosticError(RuntimeError):
    """Invalid snapshot geometry, parameters or estimator configuration."""


def _torch():
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise GradientDiagnosticError(
            "Gradient diagnostics require torch>=2.0; install the optional LSTM/CPU dependency."
        ) from exc
    return torch


def derive_seed(key: str) -> int:
    """Derive a deterministic 31-bit RNG seed from a snapshot metadata key."""
    digest = hashlib.sha256(str(key).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % (2 ** 31 - 1)


def unpack_theta(theta) -> tuple:
    """Unpack a flat parameter vector into ``(W, a, b, U, V)`` float32 tensors.

    The vector length must satisfy ``len(theta) = 260 + 36 * Dc`` with
    ``Dv=28`` and ``Dh=8``.  ``W`` occupies the first ``Dv*Dh`` entries,
    followed by ``a`` (``Dv``), ``b`` (``Dh``), ``U`` (``Dv*Dc``) and
    ``V`` (``Dh*Dc``).
    """
    torch = _torch()
    t = np.asarray(theta, dtype=np.float64).reshape(-1)
    # 36 * Dc condition coefficients follow the fixed 224 W + 36 bias block.
    if t.size < 296 or (t.size - 260) % 36 != 0:
        raise GradientDiagnosticError(f"flat theta length {t.size} is not compatible with 28x8 CRBM")
    dc = (t.size - 260) // 36
    if dc < 1:
        raise GradientDiagnosticError("condition dimension must be positive")
    W = torch.tensor(t[:224].reshape(VISIBLE_DIM, HIDDEN_DIM), dtype=torch.float32)
    lin = torch.tensor(t[224:260], dtype=torch.float32)
    a = lin[:VISIBLE_DIM].clone()
    b = lin[VISIBLE_DIM:].clone()
    U = torch.tensor(t[260:260 + VISIBLE_DIM * dc].reshape(VISIBLE_DIM, dc), dtype=torch.float32)
    V = torch.tensor(t[260 + VISIBLE_DIM * dc:].reshape(HIDDEN_DIM, dc), dtype=torch.float32)
    return W, a, b, U, V


def gibbs_samples(W, a, b, U, V, c, v_data, *, K: int = DEFAULT_K,
                  S: int = DEFAULT_SAMPLES, seed: int = 42,
                  mode: str = "independent"):
    """Run full-block Gibbs CD-k and return retained samples.

    Parameters
    ----------
    W, a, b, U, V : torch tensors
        CRBM parameters with shapes ``[Dv,Dh]``, ``[Dv]``, ``[Dh]``,
        ``[Dv,Dc]`` and ``[Dh,Dc]``.
    c : torch tensor
        Condition batch ``[B, Dc]``.
    v_data : torch tensor
        Data-initialised visible states ``[B, Dv]``.
    K : int
        Number of full visible/hidden Gibbs sweeps (CD-k).
    S : int
        Retained samples per condition.
    seed : int
        Explicit torch.Generator seed.
    mode : {"independent", "sequential_chain"}
        ``independent`` clones each data-initialised state ``S`` times and
        runs ``K`` sweeps per chain (32 independent chains for the primary
        diagnostic).  ``sequential_chain`` runs one chain for ``K`` burn-in
        sweeps and then retains ``S`` consecutive Gibbs states.  A final
        hidden conditional draw is paired with every retained visible state
        for the raw-joint estimator ablation.

    Returns
    -------
    (visible, hidden) : tuple of torch tensors
        ``visible`` has shape ``[B, S, Dv]``; ``hidden`` has shape
        ``[B, S, Dh]``.  Duplicates are retained.
    """
    torch = _torch()
    if K < 1 or S < 1:
        raise GradientDiagnosticError("K and S must be positive integers")
    B = int(c.shape[0])
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    if mode == "independent":
        c_rep = c.repeat_interleave(S, dim=0)
        v = v_data.repeat_interleave(S, dim=0).clone()
        Be = b.unsqueeze(0) + c_rep @ V.t()
        Ae = a.unsqueeze(0) + c_rep @ U.t()
        for _ in range(int(K)):
            ph = torch.sigmoid(v @ W + Be)
            h = (ph > torch.rand(ph.shape, generator=gen)).float()
            pv = torch.sigmoid(h @ W.t() + Ae)
            v = (pv > torch.rand(pv.shape, generator=gen)).float()
        ph = torch.sigmoid(v @ W + Be)
        h_final = (ph > torch.rand(ph.shape, generator=gen)).float()
        return v.reshape(B, S, VISIBLE_DIM), h_final.reshape(B, S, HIDDEN_DIM)
    if mode == "sequential_chain":
        v = v_data.clone()
        Be = b.unsqueeze(0) + c @ V.t()
        Ae = a.unsqueeze(0) + c @ U.t()
        for _ in range(int(K)):
            ph = torch.sigmoid(v @ W + Be)
            h = (ph > torch.rand(ph.shape, generator=gen)).float()
            pv = torch.sigmoid(h @ W.t() + Ae)
            v = (pv > torch.rand(pv.shape, generator=gen)).float()
        vs, hs = [], []
        for _ in range(int(S)):
            ph = torch.sigmoid(v @ W + Be)
            h = (ph > torch.rand(ph.shape, generator=gen)).float()
            pv = torch.sigmoid(h @ W.t() + Ae)
            v = (pv > torch.rand(pv.shape, generator=gen)).float()
            vs.append(v.clone())
            ph2 = torch.sigmoid(v @ W + Be)
            h2 = (ph2 > torch.rand(ph2.shape, generator=gen)).float()
            hs.append(h2)
        return torch.stack(vs, dim=1), torch.stack(hs, dim=1)
    raise GradientDiagnosticError(f"unknown Gibbs diagnostic mode: {mode}")


def stats_from_samples(W, a, b, U, V, c, v_samples, hidden=None, *, use_rb: bool = True) -> dict:
    """Compute negative-phase sufficient statistics from ``[B,S,Dv]`` samples.

    With ``use_rb=True`` the hidden statistics use the conditional
    expectation ``r = sigmoid(s W + B(c))`` with ``B(c)`` broadcast over the
    sample axis.  With ``use_rb=False`` the supplied raw hidden samples are
    used instead (estimator ablation).  Conditional averages are formed
    first, then averaged over the batch ``B``.
    """
    torch = _torch()
    S = int(v_samples.shape[1])
    B = int(v_samples.shape[0])
    Be = b.unsqueeze(0) + c @ V.t()  # [B,Dh]
    if use_rb:
        r = torch.sigmoid(v_samples @ W + Be.unsqueeze(1))
    else:
        if hidden is None:
            raise GradientDiagnosticError("hidden samples are required when use_rb=False")
        r = hidden.float()
    mvc = v_samples.mean(1)
    mhc = r.mean(1)
    Mc = torch.einsum("bsi,bsj->bij", v_samples, r) / float(S)
    return {
        "mu_v": mvc.mean(0),
        "mu_h": mhc.mean(0),
        "M_vh": Mc.mean(0),
        "U_stat": mvc.t() @ c / float(B),
        "V_stat": mhc.t() @ c / float(B),
    }


def stats1_from_visible(W, a, b, U, V, c, v) -> dict:
    """Visible-RB statistics for one retained visible state per condition."""
    torch = _torch()
    Be = b.unsqueeze(0) + c @ V.t()
    r = torch.sigmoid(v @ W + Be)
    B = int(v.shape[0])
    return {
        "mu_v": v.mean(0),
        "mu_h": r.mean(0),
        "M_vh": v.t() @ r / B,
        "U_stat": v.t() @ c / B,
        "V_stat": r.t() @ c / B,
    }


def grad_from_stats(pos: dict, neg: dict) -> dict:
    """Return parameter-block gradients from positive/negative statistics."""
    torch = _torch()
    n = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in neg.items()}
    return {
        "quadratic_coef": n["M_vh"] - pos["M_vh"],
        "linear_bias": torch.cat([
            n["mu_v"] - pos["v_mean"],
            n["mu_h"] - pos["r_mean"],
        ]),
        "visible_condition_coef": n["U_stat"] - pos["U_stat"],
        "hidden_condition_coef": n["V_stat"] - pos["V_stat"],
    }


def grad_metrics(g: dict, ref: dict) -> dict:
    """Relative RMSE and cosine similarity against an Exact reference gradient."""
    gs = np.concatenate([np.asarray(g[n], dtype=np.float64).ravel() for n in PARAMS])
    gr = np.concatenate([np.asarray(ref[n], dtype=np.float64).ravel() for n in PARAMS])
    diff = gs - gr
    rms_ref = float(np.sqrt(np.mean(gr * gr)))
    denom = float(np.linalg.norm(gs) * np.linalg.norm(gr))
    return {
        "relative_rmse": (float(np.sqrt(np.mean(diff * diff)) / rms_ref)
                          if rms_ref > 0 else None),
        "cosine": (float(np.dot(gs, gr) / denom) if denom > 0 else None),
    }


def stats_metrics(neg: dict, ref: dict) -> dict:
    """Per-block relative RMSE and max absolute error of negative statistics."""
    mapping = {"W": "M_vh", "a": "mu_v", "b": "mu_h", "U": "U_stat", "V": "V_stat"}
    out = {}
    for block, key in mapping.items():
        a = np.asarray(neg[key], dtype=np.float64).ravel()
        b = np.asarray(ref[key], dtype=np.float64).ravel()
        rms = float(np.sqrt(np.mean(b * b)))
        out[block] = {
            "relative_rmse": (float(np.sqrt(np.mean((a - b) ** 2)) / rms)
                              if rms > 0 else None),
            "max_abs": float(np.max(np.abs(a - b))) if a.size else 0.0,
        }
    return out


def run_snapshot_variants(snapshot: dict, conditions: np.ndarray, *,
                          strategy: str, metadata_key: str,
                          K: int = DEFAULT_K,
                          S: int = DEFAULT_SAMPLES) -> dict:
    """Evaluate the equal-sample diagnostic variants for one frozen snapshot.

    ``snapshot`` must contain the fields stored in the frozen EXP-03
    diagnostic NPZ files: ``theta_before``, ``indices``, ``v_data``,
    ``pos_*``, ``neg_exact_*``, ``grad_exact_*`` and ``grad_strategy_*`` /
    ``neg_strategy_*``.  ``conditions`` is the full training condition array
    for the snapshot's GPU (indexed by ``snapshot["indices"]``).  Returns a
    dictionary with ``variants`` (list of per-variant metric rows),
    ``stats_rows`` and ``snapshot`` metadata; no files are written.
    """
    torch = _torch()
    theta = np.asarray(snapshot["theta_before"], dtype=np.float64).reshape(-1)
    dc = (theta.size - 260) // 36
    if theta.size != 260 + 36 * dc or dc < 1:
        raise GradientDiagnosticError("invalid theta_before length")
    c = torch.tensor(np.asarray(conditions)[np.asarray(snapshot["indices"], dtype=np.int64)],
                     dtype=torch.float32)
    if c.shape[1] != dc:
        raise GradientDiagnosticError(f"condition dim {c.shape[1]} != theta condition dim {dc}")
    v_data = torch.tensor(np.asarray(snapshot["v_data"], dtype=np.float32))
    if v_data.shape != (c.shape[0], VISIBLE_DIM):
        raise GradientDiagnosticError("v_data shape mismatch")
    W, a, b, U, V = unpack_theta(theta)
    pos = {k: torch.tensor(np.asarray(snapshot["pos_" + k]), dtype=torch.float64)
           for k in ("v_mean", "r_mean", "M_vh", "U_stat", "V_stat")}
    ref_neg = {k: np.asarray(snapshot["neg_exact_" + k], dtype=np.float64)
               for k in ("mu_v", "mu_h", "M_vh", "U_stat", "V_stat")}
    ref_grad = {n: np.asarray(snapshot["grad_exact_" + n], dtype=np.float64) for n in PARAMS}
    row = {k: snapshot.get(k) for k in ("step", "strategy", "source_gate", "gpu") if k in snapshot}
    row.update({"metadata_key": metadata_key, "trajectory_strategy": strategy})
    variants, stats_rows = [], []

    def add(name, stats, grad, seed_used, basis):
        gm = grad_metrics(grad, ref_grad)
        variants.append({**row, "variant": name, "relative_rmse": gm["relative_rmse"],
                         "cosine": gm["cosine"], "rng_seed": seed_used, "basis": basis})
        sm = stats_metrics(stats, ref_neg)
        for block in BLOCKS:
            stats_rows.append({
                **row, "variant": name, "block": block,
                "relative_rmse": sm[block]["relative_rmse"],
                "max_abs": sm[block]["max_abs"],
            })

    if strategy == "GIBBS_CD5":
        saved_g = {n: torch.tensor(np.asarray(snapshot["grad_strategy_" + n]), dtype=torch.float64)
                   for n in PARAMS}
        saved_neg = {k: np.asarray(snapshot["neg_strategy_" + k], dtype=np.float64)
                     for k in ("mu_v", "mu_h", "M_vh", "U_stat", "V_stat")}
        add("A_GIBBS_CD5_1_SAMPLE_VISIBLE_RB", saved_neg, saved_g, None,
            "STORED_HISTORICAL_REFERENCE")
    else:
        seed_a = derive_seed(metadata_key + "|A_GIBBS_1")
        v1, _ = gibbs_samples(W, a, b, U, V, c, v_data, K=K, S=1,
                              seed=seed_a, mode="independent")
        n1 = stats1_from_visible(W, a, b, U, V, c, v1[:, 0, :])
        g1 = grad_from_stats(pos, {k: t.to(torch.float64) for k, t in n1.items()})
        add("A_GIBBS_CD5_1_SAMPLE_VISIBLE_RB", n1, g1, seed_a, "SAME_SNAPSHOT_1_CHAIN")

    seed_b = derive_seed(metadata_key + "|B_GIBBS_32_RB")
    v32, h32 = gibbs_samples(W, a, b, U, V, c, v_data, K=K, S=S,
                             seed=seed_b, mode="independent")
    n32 = stats_from_samples(W, a, b, U, V, c, v32, use_rb=True)
    g32 = grad_from_stats(pos, {k: t.to(torch.float64) for k, t in n32.items()})
    add("B_GIBBS_CD5_32_SAMPLE_VISIBLE_RB", n32, g32, seed_b,
        "32_INDEPENDENT_DATA_INIT_CHAINS_K5")

    n32_raw = stats_from_samples(W, a, b, U, V, c, v32, hidden=h32, use_rb=False)
    g32_raw = grad_from_stats(pos, {k: t.to(torch.float64) for k, t in n32_raw.items()})
    add("C_GIBBS_CD5_32_SAMPLE_RAW_JOINT", n32_raw, g32_raw, seed_b,
        "SAME_32_SAMPLES_SAMPLED_HIDDEN")

    seed_seq = derive_seed(metadata_key + "|Bseq_32_RB")
    vseq, _ = gibbs_samples(W, a, b, U, V, c, v_data, K=K, S=S,
                            seed=seed_seq, mode="sequential_chain")
    nseq = stats_from_samples(W, a, b, U, V, c, vseq, use_rb=True)
    gseq = grad_from_stats(pos, {k: t.to(torch.float64) for k, t in nseq.items()})
    add("BSEQ_GIBBS_CD5_32_SAMPLE_SEQUENTIAL_RB", nseq, gseq, seed_seq,
        "ONE_CHAIN_K5_THEN_32_RETAINED")

    if strategy == "SA256_N32_RB":
        saved_g = {n: torch.tensor(np.asarray(snapshot["grad_strategy_" + n]), dtype=torch.float64)
                   for n in PARAMS}
        saved_neg = {k: np.asarray(snapshot["neg_strategy_" + k], dtype=np.float64)
                     for k in ("mu_v", "mu_h", "M_vh", "U_stat", "V_stat")}
        add("D_SA256_32_SAMPLE_VISIBLE_RB", saved_neg, saved_g, None,
            "STORED_FROZEN_SA_SAMPLES")
    return {"variants": variants, "stats_rows": stats_rows}

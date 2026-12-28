# -*- coding: utf-8 -*-
"""CPU experiment suite for the 课题77 hybrid SPQC + coupled-MCMC study.

Parts
-----
small    : exact small dense BM/RBM: finite-sweep Gibbs bias, warm start
           (LSB proposal) bias, UCD unbiasedness/meeting-time/cost.
rbm      : CD-1 training trajectory of an RBM -> PTT ladder vs Gibbs.
scaling  : sparse bipartite Ising glasses N=64 ... 10000: meeting time,
           correction cost, LSB warm start, effective temperature.
hardware : analyse real SPQC samples collected by ``run_hardware.py``.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.bm.hybrid_sampling import (
    DenseBitGibbsKernel,
    RBMBitGibbsKernel,
    SparseBipartiteGibbsKernel,
    as_gibbs_kernel,
    coupled_unbiased_estimate,
    gibbs_sample,
)
from kaiwu.torch_plugin.bm.sampling_baselines import (
    LangevinSimulatedBifurcation,
    TrajectoryTempering,
    estimate_effective_temperature,
)
from common import (
    build_bimodal,
    build_bipartite_glass,
    build_dense_glass,
    build_ferro,
    energy_matched_beta,
    exact_enumeration,
    exact_tv,
    save_json,
    sparse_edges_for_dense,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def bits_from_codes(codes, n):
    codes = np.asarray(codes, dtype=np.int64)
    weights = 1 << np.arange(n, dtype=np.int64)
    return ((codes[:, None] & weights[None, :]) != 0).astype(np.float32)


def energy_stats(kernel, states):
    e = kernel.energy(states.to(torch.float32)).to(torch.float64).numpy()
    return {"mean": float(e.mean()), "std": float(e.std()),
            "min": float(e.min()), "max": float(e.max())}


def visible_tv(enum, samples, nv):
    """TV distance on the visible marginal (2^nv categories)."""
    probs = enum["probs"]
    # reconstruct visible code distribution from enumeration index order
    n = int(round(np.log2(len(probs))))
    idx = np.arange(len(probs), dtype=np.int64)
    weights = 1 << np.arange(nv, dtype=np.int64)
    vis_code = np.zeros(len(probs), dtype=np.int64)
    for j in range(nv):
        vis_code += ((idx >> j) & 1) << j
    pv = np.bincount(vis_code, weights=probs, minlength=1 << nv)
    x = samples.to(torch.int64).cpu().numpy()[:, :nv]
    codes = np.zeros(x.shape[0], dtype=np.int64)
    for j in range(nv):
        codes += x[:, j] << j
    counts = np.bincount(codes, minlength=1 << nv).astype(np.float64)
    emp = counts / counts.sum()
    return float(0.5 * np.abs(emp - pv).sum())


def tuned_lsb_proposal(model, kernel, enum, num_samples=2048, seed=123,
                       sigmas=(0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0)):
    """Choose LSB sigma by CEM effective-temperature / TV proxy and return samples.

    We scan sigma and select the one whose samples are closest in TV to the
    exact distribution (oracle calibration for small exact models), and also
    record the CEM temperature estimate at the chosen sigma.
    """
    gen_seed = int(seed)
    best = None
    scan = []
    for sigma in sigmas:
        lsb = LangevinSimulatedBifurcation.from_model(
            model, sigma=float(sigma), step_size=1.0, num_steps=100, seed=gen_seed
        )
        samples = lsb.sample(num_samples)
        tv = exact_tv(kernel, samples, enum=enum)
        beta_hat, beta_se = estimate_effective_temperature(samples, kernel)
        scan.append({"sigma": float(sigma), "tv": tv,
                     "beta_eff_cem": float(beta_hat), "beta_eff_se": float(beta_se)})
        if best is None or tv < best["tv"]:
            best = {"sigma": float(sigma), "tv": tv, "samples": samples}
    best["scan"] = scan
    return best


def ucd_summary(kernel, states_x, states_y, stat_fn, max_sweeps, seed, batch=None):
    t0 = time.perf_counter()
    res = coupled_unbiased_estimate(
        kernel, states_x, states_y, stat_fn,
        max_sweeps=int(max_sweeps), generator=torch.Generator().manual_seed(int(seed)),
    )
    elapsed = time.perf_counter() - t0
    conv = res.converged.numpy()
    tau = res.meeting_times.numpy()
    est = res.estimates.numpy()
    n_conv = int(conv.sum())
    naive_se = float(est[conv].std(ddof=1) / np.sqrt(n_conv)) if n_conv > 1 else None
    # Between-batch standard error: split the converged pairs into contiguous
    # batches (deterministic, fixed seed -> pairs are i.i.d. so chunks are
    # i.i.d. as well).  This is more honest than the within-batch SE when the
    # meeting-time / estimator distribution is heavy-tailed.
    batch_se = naive_se
    n_batches = min(10, max(0, n_conv // 10))
    if n_batches >= 2:
        chunks = np.array_split(est[conv], n_batches)
        bmeans = np.array([float(c.mean()) for c in chunks])
        batch_se = float(bmeans.std(ddof=1) / np.sqrt(n_batches))
    out = {
        "n_pairs": int(len(conv)),
        "converged_fraction": float(conv.mean()),
        "tau_mean": float(tau[conv].mean()) if conv.any() else None,
        "tau_median": float(np.median(tau[conv])) if conv.any() else None,
        "tau_max": int(tau[conv].max()) if conv.any() else None,
        "tau_tail_frac_gt_10": float((tau[conv] > 10).mean()) if conv.any() else None,
        "estimate_mean": float(est[conv].mean()) if conv.any() else None,
        "estimate_se": batch_se,
        "estimate_se_naive": naive_se,
        "estimate_se_batch": batch_se,
        "estimate_std": float(est[conv].std(ddof=1)) if n_conv > 1 else None,
        "sweeps_run": int(res.sweeps_run),
        "wall_seconds": float(elapsed),
        "wall_seconds_per_pair": float(elapsed / len(conv)),
    }
    if n_batches >= 2:
        out["estimate_batch_means"] = [float(b) for b in bmeans]
    return out


def compare_to_exact(summary, exact_value):
    if summary["estimate_mean"] is None or summary["estimate_se"] in (None, 0):
        summary["bias"] = None
        summary["z_score"] = None
    else:
        bias = summary["estimate_mean"] - exact_value
        summary["bias"] = float(bias)
        summary["z_score"] = float(bias / summary["estimate_se"])
    summary["exact"] = float(exact_value)
    return summary


# ---------------------------------------------------------------------------
# Part 1: small exact models
# ---------------------------------------------------------------------------
def run_small(out_path=None):
    rng_seed = 20261227
    results = {}

    # -- trained RBM trajectory (also used in part rbm) ---------------------
    ckpt_data = train_rbm_trajectory()
    rbm_final = ckpt_data["final_model"]
    rbm_kernel = as_gibbs_kernel(rbm_final)

    models = {
        "ferro16": build_ferro(n=16, strength=3.0, bias=1.0),
        "bimodal12": build_bimodal(n=12, strength=6.0),
        "glass12": build_dense_glass(n=12, density=0.45, scale=0.8, field=0.35, seed=5),
        "rbm14": (rbm_final, rbm_kernel),
    }
    sweeps_grid = [0, 1, 2, 5, 10, 20, 50, 100, 200]

    for name, (model, kernel) in models.items():
        t0 = time.perf_counter()
        enum = exact_enumeration(kernel)
        exact_energy = float((enum["energies"] * enum["probs"]).sum())
        exact_sum = float((enum["sum_bits"] * enum["probs"]).sum())
        exact_var_energy = float((((enum["energies"] - exact_energy) ** 2) * enum["probs"]).sum())
        stat = (lambda s: s[:, :6].sum(-1)) if isinstance(kernel, RBMBitGibbsKernel) else (lambda s: s.sum(-1))
        if isinstance(kernel, RBMBitGibbsKernel):
            # observable on visible units only for the RBM
            idx_obs = np.arange(len(enum["probs"]))
            vis_sum = np.zeros(len(idx_obs), dtype=np.float64)
            for j in range(6):
                vis_sum += ((idx_obs >> j) & 1)
            exact_obs = float((vis_sum * enum["probs"]).sum())
        else:
            exact_obs = exact_sum

        entry = {
            "num_nodes": int(kernel.num_nodes),
            "exact_energy_mean": exact_energy,
            "exact_energy_var": exact_var_energy,
            "exact_obs_mean": exact_obs,
            "energy_std": float(np.sqrt(exact_var_energy)),
        }

        # ---- (a) finite-sweep single-chain Gibbs, cold vs LSB warm start --
        gen = torch.Generator().manual_seed(rng_seed + 1)
        n_chains = 2000
        cold_init = torch.bernoulli(torch.full((n_chains, kernel.num_nodes), 0.5), generator=gen)
        warm_best = tuned_lsb_proposal(model, kernel, enum, num_samples=n_chains, seed=rng_seed + 2)
        warm_init = warm_best["samples"]
        entry["proposal_lsb"] = {
            "sigma": warm_best["sigma"],
            "tv": warm_best["tv"],
            "scan": warm_best["scan"],
        }
        gibbs_curves = {"cold": [], "warm_lsb": []}
        for kind, init in (("cold", cold_init), ("warm_lsb", warm_init)):
            states = init.clone()
            cur_sweep = 0
            for S in sweeps_grid:
                if S > cur_sweep:
                    states = gibbs_sample(kernel, states, S - cur_sweep, generator=gen)
                    cur_sweep = S
                e = kernel.energy(states.to(torch.float32)).to(torch.float64).numpy()
                obs = stat(states.to(torch.float32)).to(torch.float64).numpy()
                tv = exact_tv(kernel, states, enum=enum)
                beta_hat, beta_se = estimate_effective_temperature(states, kernel)
                gibbs_curves[kind].append({
                    "sweeps": int(S),
                    "energy_mean": float(e.mean()),
                    "energy_bias": float(e.mean() - exact_energy),
                    "obs_mean": float(obs.mean()),
                    "obs_bias": float(obs.mean() - exact_obs),
                    "tv": tv,
                    "beta_eff_cem": float(beta_hat),
                    "beta_eff_se": float(beta_se),
                })
        entry["gibbs_sweeps"] = gibbs_curves

        # ---- (b) UCD coupled unbiased estimator ---------------------------
        n_pairs = 500
        max_sweeps = 800
        ucd = {}
        for kind, init in (("cold_uniform", None), ("warm_lsb", None)):
            if kind == "cold_uniform":
                g = torch.Generator().manual_seed(rng_seed + 10)
                x0 = torch.bernoulli(torch.full((n_pairs, kernel.num_nodes), 0.5), generator=g)
                y0 = torch.bernoulli(torch.full((n_pairs, kernel.num_nodes), 0.5), generator=g)
            else:
                g = torch.Generator().manual_seed(rng_seed + 11)
                pool = warm_init
                xi = torch.randint(0, pool.shape[0], (n_pairs,), generator=g)
                yi = torch.randint(0, pool.shape[0], (n_pairs,), generator=g)
                x0 = pool[xi].clone()
                y0 = pool[yi].clone()
            summ = ucd_summary(kernel, x0, y0, stat, max_sweeps=max_sweeps, seed=rng_seed + 12)
            ucd[kind] = compare_to_exact(summ, exact_obs)
        entry["ucd"] = ucd

        # ---- (c) bimodal-specific: mode-set warm starts --------------------
        if name == "bimodal12":
            n = int(kernel.num_nodes)
            mode_warm = {}
            for label, q in (("mode_mix_50_50", 0.5), ("mode_mix_80_20", 0.8), ("plus_only", 1.0)):
                g = torch.Generator().manual_seed(rng_seed + 20)
                n_pairs_m = 500
                def draw(qq=q):
                    u = torch.rand(n_pairs_m, 1, generator=g)
                    up = torch.bernoulli(torch.full((n_pairs_m, n), 0.96), generator=g)
                    dn = 1.0 - torch.bernoulli(torch.full((n_pairs_m, n), 0.96), generator=g)
                    return torch.where(u < qq, up, dn)
                x0 = draw()
                y0 = draw()
                summ = ucd_summary(kernel, x0, y0, stat, max_sweeps=max_sweeps, seed=rng_seed + 21)
                mode_warm[label] = compare_to_exact(summ, exact_obs)
            entry["ucd_mode_warm"] = mode_warm

        entry["elapsed_seconds"] = float(time.perf_counter() - t0)
        results[name] = entry
        print(f"[small] {name} done in {entry['elapsed_seconds']:.1f}s; "
              f"exact E={exact_energy:.3f}, obs={exact_obs:.3f}; "
              f"ucd cold tau={ucd['cold_uniform']['tau_mean']}, warm tau={ucd['warm_lsb']['tau_mean']}")

    if out_path:
        save_json(out_path, results)
    return results


# ---------------------------------------------------------------------------
# RBM training trajectory
# ---------------------------------------------------------------------------
def _sigmoid(x):
    return torch.sigmoid(x)


def train_rbm_trajectory(nv=8, nh=6, steps=300, lr=0.08, momentum=0.5,
                         batch=256, seed=77, ckpt_steps=(0, 15, 30, 60, 120, 200, 300)):
    """CD-1 training of a small RBM, returning checkpoint kernels along the path."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)
    protos = torch.tensor([
        [1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1, 1, 0, 0],
    ], dtype=torch.float32)
    n_data = 4096
    idx = torch.randint(0, 4, (n_data,), generator=g)
    data = protos[idx].clone()
    flip = torch.rand(data.shape, generator=g) < 0.08
    data = torch.where(flip, 1.0 - data, data)

    W = 0.05 * torch.randn(nv, nh, generator=g)
    bv = torch.zeros(nv)
    bh = torch.zeros(nh)
    vW = torch.zeros_like(W)
    vbv = torch.zeros_like(bv)
    vbh = torch.zeros_like(bh)

    def make_model(Wc, bvc, bhc):
        bias = torch.cat([bvc, bhc])
        return RestrictedBoltzmannMachine(nv, nh, quadratic_coef=Wc.clone(),
                                          linear_bias=bias.clone(), device="cpu")

    checkpoints = {}
    if 0 in ckpt_steps:
        checkpoints[0] = (W.clone(), bv.clone(), bh.clone())

    for step in range(1, steps + 1):
        bidx = torch.randint(0, n_data, (batch,), generator=g)
        v0 = data[bidx]
        h0_prob = _sigmoid(v0 @ W + bh)
        h0 = torch.bernoulli(h0_prob, generator=g)
        v1_prob = _sigmoid(h0 @ W.t() + bv)
        v1 = torch.bernoulli(v1_prob, generator=g)
        h1_prob = _sigmoid(v1 @ W + bh)
        gW = (v0.t() @ h0_prob - v1.t() @ h1_prob) / batch - 1e-4 * W
        gbv = v0.mean(0) - v1.mean(0)
        gbh = h0_prob.mean(0) - h1_prob.mean(0)
        vW = momentum * vW + lr * gW
        vbv = momentum * vbv + lr * gbv
        vbh = momentum * vbh + lr * gbh
        W = W + vW
        bv = bv + vbv
        bh = bh + vbh
        if step in ckpt_steps:
            checkpoints[step] = (W.clone(), bv.clone(), bh.clone())

    kernels = []
    for step in ckpt_steps:
        Wc, bvc, bhc = checkpoints[step]
        kernels.append(RBMBitGibbsKernel(Wc.clone(), bvc.clone(), bhc.clone(), beta=1.0))
    final_model = make_model(*checkpoints[ckpt_steps[-1]])
    return {
        "kernels": kernels,
        "checkpoint_steps": list(ckpt_steps),
        "final_model": final_model,
        "final_params": checkpoints[ckpt_steps[-1]],
        "data": data,
        "nv": nv,
        "nh": nh,
    }


def build_bimodal_rbm(nv=16, strength=2.0, alpha=0.1, seed=0):
    """Symmetric double-well RBM with an exactly known mode occupancy.

    Two hidden units with opposite weights ``+s w`` and ``-s w`` (``w`` a
    balanced +/-1 pattern) create two visible modes near the pattern ``w``
    (mode A) and its complement (mode B).  A small visible bias ``alpha w``
    tilts the double well so that the target occupation of mode A is a
    non-trivial number (0.771 for the default parameters).  Single-site
    block Gibbs has to cross a barrier of order ``s^2 nv`` between the two
    modes, whereas tempering ladders can swap configurations across the
    barrier.
    """
    w = torch.ones(nv)
    w[: nv // 2] = -1.0
    W = torch.stack([strength * w, -strength * w], dim=1)
    bv = alpha * w
    bh = torch.zeros(2)
    kernel = RBMBitGibbsKernel(W, bv, bh, beta=1.0)
    return kernel, w


def mode_fraction(states, w):
    align = ((states[:, : w.numel()] * 2.0 - 1.0) * w).sum(-1)
    return float((align > 0).float().mean())


def run_rbm(out_path=None):
    """PTT vs Gibbs on a strongly bimodal RBM at matched compute."""
    nv, nh = 16, 2
    kernel, w = build_bimodal_rbm(nv=nv, strength=2.0, alpha=0.1)
    num = 1 << nv
    idx = torch.arange(num, dtype=torch.int64)
    bits = ((idx[:, None] >> torch.arange(nv)) & 1).to(torch.float32)
    logits = bits @ kernel.W + kernel.bh
    logp = (bits * kernel.bv).sum(1) + torch.nn.functional.softplus(logits).sum(1)
    logp = logp - torch.logsumexp(logp, 0)
    p_v = torch.exp(logp)
    align = ((bits * 2.0 - 1.0) * w.unsqueeze(0)).sum(1)
    exact_mode_A = float(p_v[align > 0].sum())
    ph = torch.sigmoid(logits)
    e_vh = (-(bits * kernel.bv).sum(1) - (ph * kernel.bh).sum(1)
            - (ph * logits).sum(1))
    exact_energy = float((p_v * e_vh).sum())
    # visible-marginal TV is measured on the top-512 visible states to avoid
    # the multinomial noise floor of a 2^16-category histogram.
    top = torch.argsort(p_v, descending=True)[:512]
    top_mass = float(p_v[top].sum())

    K = 12
    lambdas = torch.linspace(0.1, 1.0, K)
    kernels = [RBMBitGibbsKernel(l * kernel.W, l * kernel.bv,
                                 l * kernel.bh, beta=1.0) for l in lambdas]
    B = 4096
    sweep_grid = [1, 2, 4, 8, 16, 32, 64]
    out = {
        "model": "bimodal_rbm", "nv": nv, "nh": nh, "strength": 2.0,
        "alpha_visible_bias": 0.1, "num_lambdas": K,
        "lambdas": [float(x) for x in lambdas],
        "exact_mode_A_prob": exact_mode_A,
        "exact_energy": exact_energy,
        "visible_top512_mass": top_mass,
        "gibbs": [], "ptt": [],
    }

    def top_tv(samples):
        x = samples[:, :nv].to(torch.int64).cpu().numpy()
        codes = np.zeros(x.shape[0], dtype=np.int64)
        for j in range(nv):
            codes += x[:, j] << j
        counts = np.bincount(codes, minlength=num).astype(np.float64)
        emp = counts / counts.sum()
        p_np = p_v.numpy()
        return float(0.5 * np.abs(emp[top.numpy()] - p_np[top.numpy()]).sum()
                     + 0.5 * abs((1.0 - emp[top.numpy()].sum()) - (1.0 - p_np[top.numpy()].sum())))

    # Gibbs from a uniform random start, matched to PTT cost K*S
    for S in sweep_grid:
        total = K * S
        g = torch.Generator().manual_seed(9001 + S)
        init = torch.bernoulli(torch.full((B, nv + nh), 0.5), generator=g)
        states = gibbs_sample(kernel, init, total, generator=g)
        e = kernel.energy(states).to(torch.float64).numpy()
        out["gibbs"].append({
            "sweeps": int(total),
            "mode_A_fraction": mode_fraction(states, w),
            "mode_A_error": abs(mode_fraction(states, w) - exact_mode_A),
            "energy_mean": float(e.mean()),
            "energy_bias": float(e.mean() - exact_energy),
            "visible_sum_mean": float(states[:, :nv].sum(-1).mean()),
            "visible_tv_top512": top_tv(states),
        })

    # PTT over the lambda ladder
    for S in sweep_grid:
        tt = TrajectoryTempering(kernels, seed=9100 + S)
        init_rep = torch.bernoulli(torch.full((K, B, nv + nh), 0.5),
                                   generator=torch.Generator().manual_seed(9200 + S))
        states, acc = tt.run(init_rep, num_sweeps=S, swap_every=1)
        target = states[-1]
        e = kernel.energy(target).to(torch.float64).numpy()
        out["ptt"].append({
            "sweeps_per_replica": int(S),
            "total_chain_sweeps": int(K * S),
            "mode_A_fraction": mode_fraction(target, w),
            "mode_A_error": abs(mode_fraction(target, w) - exact_mode_A),
            "energy_mean": float(e.mean()),
            "energy_bias": float(e.mean() - exact_energy),
            "visible_sum_mean": float(target[:, :nv].sum(-1).mean()),
            "visible_tv_top512": top_tv(target),
            "swap_acceptance": [float(x) for x in acc.numpy()],
        })

    # temperature diagnostics: PTT target vs Gibbs at the largest cost
    beta_p, se_p = estimate_effective_temperature(target, kernel)
    out["ptt_effective_temperature"] = {"beta_eff": float(beta_p), "se": float(se_p)}
    g = torch.Generator().manual_seed(9302)
    gibbs_ref = gibbs_sample(kernel, torch.bernoulli(torch.full((B, nv + nh), 0.5), generator=g),
                             K * sweep_grid[-1], generator=g)
    beta_g, se_g = estimate_effective_temperature(gibbs_ref, kernel)
    out["gibbs_late_effective_temperature"] = {"beta_eff": float(beta_g), "se": float(se_g)}
    if out_path:
        save_json(out_path, out)
    print("[rbm] bimodal RBM: exact modeA=%.3f, Gibbs(S=64) %.3f, PTT(S=16) %.3f, PTT(S=32) %.3f"
          % (exact_mode_A, out["gibbs"][4]["mode_A_fraction"],
             out["ptt"][4]["mode_A_fraction"], out["ptt"][5]["mode_A_fraction"]))
    return out


# ---------------------------------------------------------------------------
# Part 3: scaling on sparse bipartite glasses
# ---------------------------------------------------------------------------
def _calibrate_lsb_sparse_sigma(kernel, seed=5, n_probe=64,
                                candidates=(0.8, 0.95, 1.05, 1.15, 1.25, 1.4, 1.6)):
    """Pick the LSB noise scale whose CEM effective temperature is closest to 1."""
    best = None
    scan = []
    for sigma in candidates:
        lsb = LangevinSimulatedBifurcation.from_bipartite_kernel(
            kernel, sigma=float(sigma), step_size=1.0, num_steps=100, seed=seed
        )
        samples = lsb.sample(n_probe)
        beta_hat, beta_se = estimate_effective_temperature(samples, kernel)
        rec = {"sigma": float(sigma), "beta_eff_cem": float(beta_hat),
               "beta_eff_se": float(beta_se), "energy_mean": float(kernel.energy(samples).mean())}
        scan.append(rec)
        if best is None or abs(rec["beta_eff_cem"] - 1.0) < abs(best["beta_eff_cem"] - 1.0):
            best = rec
    return best, scan


def _run_scaling_regime(n_list, coupling, field, seed_offset, budget_s, label):
    """One coupling regime of the sparse bipartite scaling experiment."""
    results = {}
    B = 64
    for n in n_list:
        t0 = time.perf_counter()
        kernel = build_bipartite_glass(n, degree=4, coupling=coupling, field=field,
                                      seed=seed_offset + n)
        g = torch.Generator().manual_seed(7000 + n)
        x0 = torch.bernoulli(torch.full((B, n), 0.5), generator=g)
        y0 = torch.bernoulli(torch.full((B, n), 0.5), generator=g)
        stat = lambda s: s.sum(-1)
        t_s = time.perf_counter()
        kernel.coupled_sweep(x0, y0, torch.Generator().manual_seed(1))
        sweep_s = time.perf_counter() - t_s
        max_sweeps = int(min(1500, max(30, budget_s / max(sweep_s, 1e-6))))
        entry = {"n": int(n), "coupling": float(coupling), "field": float(field),
                 "edges": int(kernel.edge_weight.numel()),
                 "sweep_ms_batch%d" % B: float(sweep_s * 1e3),
                 "max_sweeps": int(max_sweeps)}

        cold = ucd_summary(kernel, x0, y0, stat, max_sweeps=max_sweeps, seed=8000 + n)
        entry["ucd_cold"] = cold

        if n <= 4096:
            t_l = time.perf_counter()
            cal, scan = _calibrate_lsb_sparse_sigma(kernel, seed=6000 + n, n_probe=64)
            n_pool = 256
            lsb = LangevinSimulatedBifurcation.from_bipartite_kernel(
                kernel, sigma=cal["sigma"], step_size=1.0, num_steps=100, seed=6100 + n
            )
            pool = lsb.sample(n_pool)
            lsb_time = time.perf_counter() - t_l
            beta_pool, se_pool = estimate_effective_temperature(pool, kernel)
            g2 = torch.Generator().manual_seed(6200 + n)
            xi = torch.randint(0, n_pool, (B,), generator=g2)
            yi = torch.randint(0, n_pool, (B,), generator=g2)
            warm = ucd_summary(kernel, pool[xi].clone(), pool[yi].clone(), stat,
                               max_sweeps=max_sweeps, seed=8100 + n)
            entry["lsb"] = {
                "calibration": cal,
                "calibration_scan": scan,
                "wall_seconds": float(lsb_time),
                "pool_beta_eff_cem": float(beta_pool),
                "pool_beta_eff_se": float(se_pool),
                "energy_mean": float(kernel.energy(pool).mean()),
                "energy_std": float(kernel.energy(pool).std()),
            }
            entry["ucd_warm_lsb"] = warm
            # single-chain Gibbs reference at moderate cost
            g3 = torch.Generator().manual_seed(6300 + n)
            gib = gibbs_sample(kernel, torch.bernoulli(torch.full((B, n), 0.5), generator=g3),
                               min(max_sweeps, 100), generator=g3)
            entry["gibbs_cold_energy"] = {
                "sweeps": int(min(max_sweeps, 100)),
                "energy_mean": float(kernel.energy(gib).mean()),
            }
        results[str(n)] = entry
        print(f"[scaling:{label}] n={n}: sweep={sweep_s*1e3:.2f}ms max_sw={max_sweeps} "
              f"cold conv={cold['converged_fraction']:.2f} tau={cold['tau_mean']} "
              f"elapsed={time.perf_counter()-t0:.1f}s")
        if label == "weak" and n == n_list[-1]:
            pass
    return results


def run_scaling(out_path=None):
    results = {
        "weak_coupling": _run_scaling_regime(
            n_list=(64, 128, 512, 1024, 4096, 10000),
            coupling=0.55, field=0.12, seed_offset=100, budget_s=20.0, label="weak"),
        "strong_coupling": _run_scaling_regime(
            n_list=(64, 128, 512, 1024), coupling=5.0, field=2.0,
            seed_offset=500, budget_s=25.0, label="strong"),
    }
    if out_path:
        save_json(out_path, results)
    return results


# ---------------------------------------------------------------------------
# Part 4: hardware analysis
# ---------------------------------------------------------------------------
def kernel_from_adjusted_ising(M_adj):
    """Convert a kaiwu-convention Ising matrix into an equivalent dense kernel.

    kaiwu evaluates H(s) = -0.5 * [s, 1]^T M [s, 1] on spins s in {-1,+1}.
    With x = (s + 1) / 2 the equivalent binary energy (up to constants) is
    E(x) = -b^T x - 0.5 x^T W x with W_ij = 8 M_ij (i != j) and
    b_i = 4 M_{i,n} - 0.5 * sum_j W_ij.
    """
    M = np.asarray(M_adj, dtype=np.float64)
    n = M.shape[0] - 1
    W = 8.0 * M[:n, :n].copy()
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    b = 4.0 * M[:n, n] - 0.5 * W.sum(axis=1)
    W_t = torch.tensor(W, dtype=torch.float32)
    b_t = torch.tensor(b, dtype=torch.float32)
    kernel = DenseBitGibbsKernel(W_t, b_t, beta=1.0)
    return kernel, M


def decode_spins_to_bits(sol):
    sol = np.asarray(sol, dtype=np.float64)
    spins = sol[:, :-1]
    gauge = sol[:, [-1]] if sol.shape[1] > 1 else np.ones((sol.shape[0], 1))
    spins = spins * np.where(gauge == 0, 1.0, gauge)
    return ((spins + 1.0) * 0.5).astype(np.float32)


def run_hardware(out_path=None):
    hw_dir = os.path.join(OUT, "hardware")
    names = sorted(f[:-5] for f in os.listdir(hw_dir) if f.endswith(".json"))
    results = {}
    for name in names:
        path = os.path.join(hw_dir, name + ".json")
        rec = json.load(open(path, encoding="utf-8"))
        M_adj = np.asarray(rec["ising_matrix_adjusted"], dtype=np.float64)
        n = M_adj.shape[0] - 1
        bits = decode_spins_to_bits(rec["solutions"])
        kernel, M = kernel_from_adjusted_ising(M_adj)

        # verify equivalence of kaiwu energy and kernel energy on hardware samples
        spins = rec["solutions"]
        s = torch.tensor(np.asarray(spins)[:, :-1], dtype=torch.float64)
        ext = torch.cat([s, torch.ones(s.shape[0], 1, dtype=torch.float64)], dim=1)
        H_kaiwu = -0.5 * torch.einsum("bi,ij,bj->b", ext, torch.tensor(M), ext)
        E_kernel = kernel.energy(torch.tensor(bits)).to(torch.float64)
        affine_err = float((H_kaiwu - 0.5 * E_kernel).std())

        e_hw = kernel.energy(torch.tensor(bits)).to(torch.float64).numpy()
        entry = {
            "n": int(n),
            "num_samples": int(bits.shape[0]),
            "elapsed_seconds": rec.get("elapsed_seconds"),
            "hardware_energy_mean": float(e_hw.mean()),
            "hardware_energy_std": float(e_hw.std()),
            "hardware_energy_min": float(e_hw.min()),
            "hardware_energy_max": float(e_hw.max()),
            "unique_states": int(len(np.unique(bits, axis=0))),
            "energy_affine_check_std": affine_err,
            "beta_eff_cem": None,
        }
        b_hat, b_se = estimate_effective_temperature(torch.tensor(bits), kernel)
        entry["beta_eff_cem"] = float(b_hat)
        entry["beta_eff_cem_se"] = float(b_se)

        # reference long Gibbs chain (thermalised) and LSB samples on same kernel
        g = torch.Generator().manual_seed(555 + n)
        gib = gibbs_sample(kernel, torch.bernoulli(torch.full((256, n), 0.5), generator=g),
                           num_sweeps=2000, generator=g)
        e_gib = kernel.energy(gib).to(torch.float64).numpy()
        entry["gibbs_reference"] = energy_stats(kernel, gib)
        entry["gibbs_beta_eff_cem"] = None
        gb, gse = estimate_effective_temperature(gib, kernel)
        entry["gibbs_beta_eff_cem"] = float(gb)
        entry["gibbs_beta_eff_cem_se"] = float(gse)

        # LSB tuned over (step_size, sigma) to CEM beta_eff closest to 1.
        # The hardware Ising matrices carry 8x scaled couplings, so both the
        # integration step and the noise scale need to be scanned.
        best_lsb = None
        lsb_scan = []
        for delta in (0.25, 0.5, 1.0):
            for sigma in (0.3, 0.5, 0.7, 1.0, 1.5):
                lsb = LangevinSimulatedBifurcation(
                    kernel.W, kernel.b, sigma=sigma, step_size=delta,
                    num_steps=100, seed=444 + int(sigma * 100) + int(delta * 1000),
                )
                samp = lsb.sample(256)
                e_l = kernel.energy(samp).to(torch.float64).numpy()
                lb, lse = estimate_effective_temperature(samp, kernel)
                rc = {"step_size": float(delta), "sigma": float(sigma),
                      "energy_mean": float(e_l.mean()),
                      "energy_std": float(e_l.std()), "beta_eff_cem": float(lb),
                      "beta_eff_cem_se": float(lse)}
                lsb_scan.append(rc)
                if best_lsb is None or abs(rc["beta_eff_cem"] - 1.0) < abs(best_lsb["beta_eff_cem"] - 1.0):
                    best_lsb = rc
        entry["lsb_tuned"] = best_lsb
        entry["lsb_scan"] = lsb_scan

        # ---- exact analysis for n <= 20 -----------------------------------
        if n <= 20:
            enum = exact_enumeration(kernel)
            E = enum["energies"]
            p = enum["probs"]
            exact_E = float((E * p).sum())
            exact_sum = float((enum["sum_bits"] * p).sum())
            # exact CDF of energies for quantile of hardware samples
            order = np.argsort(E)
            E_sorted = E[order]
            cdf_sorted = np.cumsum(p[order])
            entry["exact"] = {
                "energy_mean": exact_E,
                "energy_std": float(np.sqrt((((E - exact_E) ** 2) * p).sum())),
                "sum_bits_mean": exact_sum,
                "min_energy": float(E.min()),
                "ground_state_prob": float(p[E <= E.min() + 1e-9].sum()),
            }
            # quantile (probability mass below each hardware sample energy)
            q = []
            for e0 in e_hw:
                k = np.searchsorted(E_sorted, e0, side="right") - 1
                q.append(float(cdf_sorted[max(k, 0)]))
            entry["hardware_energy_cdf_quantiles"] = [float(x) for x in q]
            entry["hardware_beta_eff_energy_matched"] = energy_matched_beta(
                kernel, float(e_hw.mean()), enum=enum
            )
            # exact Gibbs bias at various sweeps
            sweeps_curve = []
            gcur = torch.Generator().manual_seed(777 + n)
            st = torch.bernoulli(torch.full((2000, n), 0.5), generator=gcur)
            cur = 0
            for S in (0, 1, 2, 5, 10, 20, 50, 100):
                if S > cur:
                    st = gibbs_sample(kernel, st, S - cur, generator=gcur)
                    cur = S
                e = kernel.energy(st).to(torch.float64).numpy()
                tv = exact_tv(kernel, st, enum=enum)
                sweeps_curve.append({"sweeps": S, "energy_mean": float(e.mean()),
                                     "energy_bias": float(e.mean() - exact_E), "tv": tv})
            entry["gibbs_bias_curve"] = sweeps_curve

            # UCD: cold uniform start vs hardware-warm start
            n_pairs = 300
            max_sweeps = 300
            stat_fn = lambda s: s.sum(-1)
            gh = torch.Generator().manual_seed(880 + n)
            cx = torch.bernoulli(torch.full((n_pairs, n), 0.5), generator=gh)
            cy = torch.bernoulli(torch.full((n_pairs, n), 0.5), generator=gh)
            cold = compare_to_exact(
                ucd_summary(kernel, cx, cy, stat_fn, max_sweeps=max_sweeps, seed=881 + n),
                exact_sum,
            )
            gh2 = torch.Generator().manual_seed(882 + n)
            pool = torch.tensor(bits)
            ix = torch.randint(0, pool.shape[0], (n_pairs,), generator=gh2)
            iy = torch.randint(0, pool.shape[0], (n_pairs,), generator=gh2)
            warm = compare_to_exact(
                ucd_summary(kernel, pool[ix].clone(), pool[iy].clone(), stat_fn,
                            max_sweeps=max_sweeps, seed=883 + n),
                exact_sum,
            )
            entry["ucd_cold"] = cold
            entry["ucd_warm_hardware"] = warm
        else:
            # no exact enumeration: compare UCD cold vs warm-from-hardware
            n_pairs = 128
            max_sweeps = 200
            stat_fn = lambda s: s.sum(-1)
            gh = torch.Generator().manual_seed(990 + n)
            cx = torch.bernoulli(torch.full((n_pairs, n), 0.5), generator=gh)
            cy = torch.bernoulli(torch.full((n_pairs, n), 0.5), generator=gh)
            cold = ucd_summary(kernel, cx, cy, stat_fn, max_sweeps=max_sweeps, seed=991 + n)
            gh2 = torch.Generator().manual_seed(992 + n)
            pool = torch.tensor(bits)
            ix = torch.randint(0, pool.shape[0], (n_pairs,), generator=gh2)
            iy = torch.randint(0, pool.shape[0], (n_pairs,), generator=gh2)
            warm = ucd_summary(kernel, pool[ix].clone(), pool[iy].clone(), stat_fn,
                               max_sweeps=max_sweeps, seed=993 + n)
            entry["ucd_cold"] = cold
            entry["ucd_warm_hardware"] = warm
            if cold["estimate_mean"] and warm["estimate_mean"]:
                diff = warm["estimate_mean"] - cold["estimate_mean"]
                se = (warm["estimate_se"] ** 2 + cold["estimate_se"] ** 2) ** 0.5
                entry["ucd_warm_vs_cold"] = {"diff": float(diff), "se": float(se),
                                             "z": float(diff / se) if se > 0 else None}
        results[name] = entry
        print(f"[hardware] {name}: n={n} E_hw={entry['hardware_energy_mean']:.2f} "
              f"beta_cem={entry['beta_eff_cem']:.3f} balanced={entry['gibbs_reference']['mean']:.2f}")
        if out_path:
            save_json(out_path, results)
    if out_path:
        save_json(out_path, results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", default=["small", "rbm", "scaling", "hardware"])
    parser.add_argument("--outdir", default=OUT)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    if "small" in args.parts:
        run_small(os.path.join(args.outdir, "small_exact.json"))
    if "rbm" in args.parts:
        run_rbm(os.path.join(args.outdir, "rbm_ptt.json"))
    if "scaling" in args.parts:
        run_scaling(os.path.join(args.outdir, "scaling.json"))
    if "hardware" in args.parts:
        run_hardware(os.path.join(args.outdir, "hardware_analysis.json"))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Regenerate the report figures from the JSON result files.

Usage: python make_figures.py [--results results] [--outdir results/figures]
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fig_small(res_dir, out_dir):
    d = load(os.path.join(res_dir, "small_exact.json"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    for name, v in d.items():
        sweeps = [g["sweeps"] for g in v["gibbs_sweeps"]["cold"]]
        bias = [abs(g["obs_bias"]) for g in v["gibbs_sweeps"]["cold"]]
        ax.plot(sweeps, bias, marker="o", ms=3, label=name)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("log")
    ax.set_xlabel("Gibbs sweeps")
    ax.set_ylabel("|bias| of observable")
    ax.set_title("(a) finite-sweep single-chain Gibbs bias")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    names = list(d.keys())
    x = np.arange(len(names))
    cold = [d[n]["ucd"]["cold_uniform"]["tau_mean"] for n in names]
    warm = [d[n]["ucd"]["warm_lsb"]["tau_mean"] for n in names]
    ax.bar(x - 0.18, cold, width=0.36, label="cold uniform")
    ax.bar(x + 0.18, warm, width=0.36, label="LSB warm start")
    for i, (c, w) in enumerate(zip(cold, warm)):
        ax.text(i - 0.18, c, f"{c:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + 0.18, w, f"{w:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("mean meeting time tau")
    ax.set_title("(b) UCD meeting time: cold vs warm")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_small_exact.png"), dpi=150)
    plt.close(fig)


def fig_rbm(res_dir, out_dir):
    d = load(os.path.join(res_dir, "rbm_ptt.json"))
    exact = d["exact_mode_A_prob"]
    g = d["gibbs"]
    p = d["ptt"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    ax.plot([r["sweeps"] for r in g], [r["mode_A_fraction"] for r in g],
            marker="o", label="Gibbs")
    ax.plot([r["total_chain_sweeps"] for r in p], [r["mode_A_fraction"] for r in p],
            marker="s", label="PTT (12 replicas)")
    ax.axhline(exact, ls="--", color="k", lw=1, label=f"exact = {exact:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("total chain sweeps (matched compute)")
    ax.set_ylabel("P(mode A)")
    ax.set_title("(a) mode occupancy on bimodal RBM")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot([r["sweeps"] for r in g], [abs(r["energy_bias"]) for r in g],
            marker="o", label="Gibbs")
    ax.plot([r["total_chain_sweeps"] for r in p], [abs(r["energy_bias"]) for r in p],
            marker="s", label="PTT")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total chain sweeps (matched compute)")
    ax.set_ylabel("|energy bias|")
    ax.set_title("(b) energy bias on bimodal RBM")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_rbm_ptt.png"), dpi=150)
    plt.close(fig)


def fig_scaling(res_dir, out_dir):
    d = load(os.path.join(res_dir, "scaling.json"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    for regime, color in (("weak_coupling", "tab:blue"), ("strong_coupling", "tab:red")):
        if regime not in d:
            continue
        ns = sorted(int(k) for k in d[regime])
        cold = [d[regime][str(n)]["ucd_cold"]["tau_mean"] for n in ns]
        ax.plot(ns, cold, marker="o", color=color, label=f"{regime} cold")
        wn, wv = [], []
        for n in ns:
            e = d[regime][str(n)]
            if "ucd_warm_lsb" in e:
                wn.append(n)
                wv.append(e["ucd_warm_lsb"]["tau_mean"])
        if wn:
            ax.plot(wn, wv, marker="s", ls="--", color=color, label=f"{regime} LSB warm")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of spins N")
    ax.set_ylabel("mean meeting time tau")
    ax.set_title("(a) meeting time scaling (64 pairs)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)

    ax = axes[1]
    for regime, color in (("weak_coupling", "tab:blue"), ("strong_coupling", "tab:red")):
        if regime not in d:
            continue
        ns = sorted(int(k) for k in d[regime])
        ms = [d[regime][str(n)]["sweep_ms_batch64"] for n in ns]
        ax.plot(ns, ms, marker="o", color=color, label=regime)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of spins N")
    ax.set_ylabel("coupled sweep latency (ms, batch 64)")
    ax.set_title("(b) per-sweep cost O(|E|)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_scaling.png"), dpi=150)
    plt.close(fig)


def fig_hardware(res_dir, out_dir):
    path = os.path.join(res_dir, "hardware_analysis.json")
    if not os.path.exists(path):
        return
    d = load(path)
    names = sorted(d.keys(), key=lambda x: (d[x]["n"], x))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    x = np.arange(len(names))
    e_hw = [d[n]["hardware_energy_mean"] for n in names]
    e_g = [d[n]["gibbs_reference"]["mean"] for n in names]
    ax.bar(x - 0.18, e_hw, width=0.36, label="SPQC (10 samples)")
    ax.bar(x + 0.18, e_g, width=0.36, label="Gibbs reference")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_glass", "") for n in names], rotation=30, fontsize=7)
    ax.set_ylabel("mean energy")
    ax.set_title("(a) energy: SPQC vs Gibbs")
    ax.legend(fontsize=7)

    ax = axes[1]
    cold = [d[n]["ucd_cold"]["converged_fraction"] for n in names]
    warm = [d[n]["ucd_warm_hardware"]["converged_fraction"] for n in names]
    ax.bar(x - 0.18, cold, width=0.36, label="cold uniform")
    ax.bar(x + 0.18, warm, width=0.36, label="SPQC warm start")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_glass", "") for n in names], rotation=30, fontsize=7)
    ax.set_ylabel("converged fraction (<= max sweeps)")
    ax.set_title("(b) UCD convergence")
    ax.legend(fontsize=7)

    ax = axes[2]
    cold_t = [d[n]["ucd_cold"]["tau_median"] for n in names]
    warm_t = [d[n]["ucd_warm_hardware"]["tau_median"] for n in names]
    ax.bar(x - 0.18, cold_t, width=0.36, label="cold uniform")
    ax.bar(x + 0.18, warm_t, width=0.36, label="SPQC warm start")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_glass", "") for n in names], rotation=30, fontsize=7)
    ax.set_ylabel("median meeting time (converged pairs)")
    ax.set_title("(c) UCD meeting time")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_hardware.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "results", "figures"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    fig_small(args.results, args.outdir)
    fig_rbm(args.results, args.outdir)
    fig_scaling(args.results, args.outdir)
    fig_hardware(args.results, args.outdir)
    print("figures written to", args.outdir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the offline equal-sample Gibbs/SA gradient fairness diagnostic.

The script reads frozen EXP-03 diagnostic snapshots and derived training
condition arrays, then evaluates on identical snapshots:

* A: historical Gibbs CD-5 with 1 visible sample and Visible-RB;
* B: Gibbs CD-5 with 32 independent data-initialised chains and Visible-RB;
* Bseq: Gibbs CD-5 single chain, 5 burn-in sweeps then 32 retained samples;
* C: same 32 Gibbs samples with raw sampled-hidden statistics (no RB);
* D: stored 32-sample SA256 Visible-RB diagnostic (no new SDK call).

No model training, new prediction, new SA solver call or SDK credential is
used.  The command is plan-only unless ``--execute`` is supplied.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpu_forecasting import gradient_diagnostics as G  # noqa: E402
from gpu_forecasting.io import write_json  # noqa: E402

GPU_LABEL = {
    "A10": "A10-P01", "A100": "A100-P00", "A800": "A800-P00",
    "GPU1": "GPU1-P00", "GPU2": "GPU2-P01", "H800": "H800-P00",
}


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _discover(research_root: Path) -> list[dict]:
    rows = []
    c5db = research_root / "c5_d_b" / "results" / "training"
    for f in sorted(c5db.glob("*/*/diagnostics/STEP_*.npz")):
        parts = f.parts
        rows.append({"path": f, "seed": 42, "gpu_label": parts[-3],
                     "strategy": parts[-4], "source_gate": "c5_d_b"})
    c5dc = research_root / "c5_d_c" / "results" / "training"
    for f in sorted(c5dc.glob("*/*/*/diagnostics/STEP_*.npz")):
        parts = f.parts
        rows.append({"path": f, "seed": int(str(parts[-5]).lstrip("S")),
                     "gpu_label": parts[-3], "strategy": parts[-4],
                     "source_gate": "c5_d_c"})
    return rows


def _derived_conditions(research_root: Path) -> dict[str, np.ndarray]:
    base = (research_root / "p2_s0_r1_research_ready_baseline_v1_0" / "assets"
            / "p0_review_extracted"
            / "P2_CLIENT_P0_REAL_DATA_AND_SIX_CURVES_FASTTRACK_20261124"
            / "artifacts" / "derived")
    out = {}
    for gpu in GPU_LABEL.values():
        path = base / gpu / "train_conds.npy"
        if not path.is_file():
            raise FileNotFoundError(f"missing derived condition array: {path}")
        out[gpu] = np.load(path)
    return out


def _historical_medians(historical_csv: Path | None) -> dict:
    if not historical_csv or not historical_csv.is_file():
        return {}
    with open(historical_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    g = [float(r["strategy_gradient_relative_rmse"]) for r in rows if r["strategy"] == "GIBBS_CD5"]
    s = [float(r["strategy_gradient_relative_rmse"]) for r in rows if r["strategy"] == "SA256_N32_RB"]
    if not g or not s:
        return {}
    gc = [float(r["strategy_gradient_cosine"]) for r in rows if r["strategy"] == "GIBBS_CD5"]
    sc = [float(r["strategy_gradient_cosine"]) for r in rows if r["strategy"] == "SA256_N32_RB"]
    return {
        "GIBBS_CD5": float(np.median(g)),
        "SA256_N32_RB": float(np.median(s)),
        "reduction": float(1.0 - np.median(s) / np.median(g)),
        "GIBBS_cosine_median": float(np.median(gc)),
        "SA_cosine_median": float(np.median(sc)),
    }


def run(research_root: Path, out_dir: Path, historical_csv: Path | None) -> dict:
    t0 = time.perf_counter()
    diags = [d for d in _discover(research_root) if d["strategy"] != "EXACT_NEG"]
    if not diags:
        raise FileNotFoundError(f"no frozen diagnostic snapshots under {research_root}")
    conditions = _derived_conditions(research_root)
    grad_rows, stats_rows, snapshot_rows, cost_rows = [], [], [], []
    for d in diags:
        gpu = GPU_LABEL[d["gpu_label"]]
        with np.load(d["path"], allow_pickle=False) as z:
            snapshot = {k: np.asarray(z[k]) for k in z.files}
        step = int(snapshot["step"])
        theta = snapshot["theta_before"]
        metadata_key = (
            f"{d['source_gate']}|S{d['seed']}|{d['gpu_label']}|step{step}|"
            + hashlib.sha256(theta.tobytes()).hexdigest()[:16]
        )
        snapshot_rows.append({
            "source_gate": d["source_gate"], "strategy": d["strategy"],
            "seed": d["seed"], "gpu": gpu, "gpu_label": d["gpu_label"], "step": step,
            "theta_before_sha256": hashlib.sha256(theta.tobytes()).hexdigest(),
            "indices_sha256": hashlib.sha256(snapshot["indices"].tobytes()).hexdigest(),
        })
        t1 = time.perf_counter()
        result = G.run_snapshot_variants(
            snapshot, conditions[gpu], strategy=d["strategy"],
            metadata_key=metadata_key)
        elapsed = time.perf_counter() - t1
        for row in result["variants"]:
            grad_rows.append({
                "source_gate": d["source_gate"],
                "trajectory_strategy": d["strategy"],
                "seed": d["seed"], "gpu": gpu, "gpu_label": d["gpu_label"],
                "step": step, "variant": row["variant"],
                "relative_rmse": row["relative_rmse"], "cosine": row["cosine"],
                "rng_seed": row["rng_seed"], "basis": row["basis"],
            })
        for row in result["stats_rows"]:
            stats_rows.append({
                "source_gate": d["source_gate"],
                "trajectory_strategy": d["strategy"],
                "seed": d["seed"], "gpu": gpu, "step": step,
                "variant": row["variant"], "block": row["block"],
                "relative_rmse": row["relative_rmse"],
                "max_abs": row["max_abs"],
            })
        cost_rows.append({
            "source_gate": d["source_gate"], "trajectory_strategy": d["strategy"],
            "seed": d["seed"], "gpu": gpu, "step": step,
            "elapsed_s_all_variants": elapsed,
            "variants": ["A_GIBBS_CD5_1_SAMPLE_VISIBLE_RB",
                          "B_GIBBS_CD5_32_SAMPLE_VISIBLE_RB",
                          "C_GIBBS_CD5_32_SAMPLE_RAW_JOINT",
                          "BSEQ_GIBBS_CD5_32_SAMPLE_SEQUENTIAL_RB",
                          "D_SA256_32_SAMPLE_VISIBLE_RB"],
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "GRADIENT_FAIRNESS.csv", grad_rows)
    _write_csv(out_dir / "NEGATIVE_STATS_QUALITY.csv", stats_rows)
    _write_csv(out_dir / "COST.csv", cost_rows)
    write_json(out_dir / "SNAPSHOTS.json", snapshot_rows)

    # Summarise in the same structure as the frozen evidence.
    summary = {
        "schema": "EQUAL_SAMPLE_GRADIENT_FAIRNESS_V1",
        "source": "runtime reproduction from frozen diagnostic snapshots",
        "new_sa_sdk_calls": 0,
        "new_training_runs": 0,
        "variants": {},
        "same_snapshot_SA_trajectory": {},
        "gibbs_trajectory": {},
    }
    hist = _historical_medians(historical_csv)
    if hist:
        summary["historical_frozen_medians"] = hist
    for variant in sorted({r["variant"] for r in grad_rows}):
        rows = [r for r in grad_rows if r["variant"] == variant]
        vals = np.asarray([r["relative_rmse"] for r in rows], dtype=float)
        cos = np.asarray([r["cosine"] for r in rows], dtype=float)
        summary["variants"][variant] = {
            "n": int(len(rows)),
            "relative_rmse_min": float(vals.min()),
            "relative_rmse_median": float(np.median(vals)),
            "relative_rmse_max": float(vals.max()),
            "cosine_min": float(cos.min()),
            "cosine_median": float(np.median(cos)),
            "cosine_max": float(cos.max()),
        }
    for traj, key in (("SA256_N32_RB", "same_snapshot_SA_trajectory"),
                      ("GIBBS_CD5", "gibbs_trajectory")):
        sub = [r for r in grad_rows if r["trajectory_strategy"] == traj]
        base = None
        for variant in sorted({r["variant"] for r in sub}):
            vals = np.asarray([r["relative_rmse"] for r in sub
                               if r["variant"] == variant], dtype=float)
            entry = {
                "n": int(len(vals)), "median": float(np.median(vals)),
                "min": float(vals.min()), "max": float(vals.max()),
                "cosine_median": float(np.median(
                    [r["cosine"] for r in sub if r["variant"] == variant])),
            }
            if variant == "A_GIBBS_CD5_1_SAMPLE_VISIBLE_RB":
                base = float(np.median(vals))
            if base and base > 0:
                entry["reduction_vs_A"] = float(1.0 - np.median(vals) / base)
            summary[key][variant] = entry
    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    write_json(out_dir / "GRADIENT_FAIRNESS_SUMMARY.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline equal-sample Gibbs vs SA gradient fairness diagnostic")
    parser.add_argument("--research-root", type=Path,
                        default=os.environ.get("GPU_FORECASTING_RESEARCH_ROOT"))
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results" / "generated" / "fairness_diagnostics")
    parser.add_argument("--historical-csv", type=Path,
                        default=ROOT / "results" / "frozen" / "EXP-03" / "GRADIENT_DIAGNOSTICS.csv")
    parser.add_argument("--execute", action="store_true",
                        help="actually run the deterministic diagnostic; default prints a plan")
    args = parser.parse_args(argv)
    if not args.execute:
        print("[PLAN] Equal-sample gradient fairness diagnostic")
        print("[PLAN] Reads frozen diagnostic snapshots and derived conditions; no training or SA calls.")
        print(f"[PLAN] research_root={args.research_root}")
        print(f"[PLAN] output={args.out}")
        print("[PLAN] Add --execute to run.")
        return 0
    if not args.research_root:
        print("[ERROR] --research-root or GPU_FORECASTING_RESEARCH_ROOT is required")
        return 2
    root = Path(args.research_root)
    if root.is_dir() and (root / "phase2").is_dir():
        root = root / "phase2"
    try:
        summary = run(root, Path(args.out), args.historical_csv)
    except Exception as exc:  # noqa: BLE001 - CLI error boundary
        print(f"[FAIL] gradient fairness diagnostic: {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps({
        "out": str(args.out),
        "same_snapshot_SA_trajectory": summary["same_snapshot_SA_trajectory"],
        "gibbs_trajectory": summary["gibbs_trajectory"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

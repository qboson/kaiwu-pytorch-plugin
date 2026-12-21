"""Re-aggregation of frozen results, bootstrap, and composite-index recomputation.

This module only reads per-origin scores in ``results/frozen`` and aggregates
them according to the frozen definitions; it does not re-score raw predictions,
retrain, or resample. ``verify_frozen_tables`` recomputes the final base tables
from per-origin scores and checks them field by field against the frozen CSV
files.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .io import read_json, write_json
from .metrics import block_indices, composite_index

HORIZONS = 4
TRACKS = ("A", "B")
TRACK_NAME = {"A": "COMMON_GRID_BASIS_C", "B": "NATIVE_DDA_H_ATOM"}
GPUS = ("A10-P01", "A100-P00", "A800-P00", "GPU1-P00", "GPU2-P01", "H800-P00")
PARTITION_INFO = {
    "FULL_VALIDATION_658": {"n": 658, "label": "FULL_VALIDATION_658_EXPOSED_DEV_REFERENCE"},
    "FIT_3091_3417": {"n": 327, "label": "QAC_FIT_IN_SAMPLE_ENGINEERING_DIAGNOSTIC_ONLY"},
    "ASSESSMENT_327": {"n": 327, "label": "ASSESSMENT_327_QAC_OUT_OF_SAMPLE"},
    "REUSED_PRIMARY_200": {"n": 200, "label": "C5DD_PRIMARY_RESERVED_200_REUSED"},
    "HISTORICAL_TEST_660": {"n": 660, "label": "HISTORICAL_TEST_660_EXPOSED_AND_FROZEN"},
}
B_ID = "B_GIBBS_TRAINED_GIBBS"
F_ID = "F_SA_TRAINED_SA256"
BQ_ID = "B_GIBBS_TRAINED_GIBBS_QAC"
FQ_ID = "F_SA_TRAINED_SA256_QAC"
MODEL_LABEL = {
    "Persistence": "Persistence",
    "ETS": "ETS",
    "Residual_LSTM": "Residual LSTM",
    "Residual_LSTM_S42": "Residual LSTM",
    "Residual_LSTM_QAC": "Residual LSTM-QAC",
    B_ID: "CRBM-Gibbs",
    F_ID: "CRBM-SA",
    BQ_ID: "CRBM-Gibbs-QAC",
    FQ_ID: "CRBM-SA-QAC",
    "A_GIBBS_TRAINED_EXACT": "CRBM exact-probability reference (Gibbs-trained)",
    "D_SA_TRAINED_EXACT": "CRBM exact-probability reference (SA-trained)",
    "LightGBM": "LightGBM (internal evidence; not in primary ranking)",
    "Residual_LightGBM": "Residual-LightGBM (internal evidence; not in primary ranking)",
}
CUSTOMER_VALIDATION = ("Persistence", "ETS", "Residual_LSTM", B_ID, F_ID)
CUSTOMER_TEST = ("Persistence", "ETS", "Residual_LSTM_S42", B_ID, F_ID)
TABLE_METRICS = (
    "crps", "j", "ncrps", "mae", "rmse", "nrmse", "picp80", "width80",
    "is80", "coverage99_upper", "pinball90", "pinball95", "pinball99",
)
BOOTSTRAP_BLOCK = 24
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261207


class EvaluationError(RuntimeError):
    """Per-origin asset, partition, or table-field error."""


def load_per_origin(path) -> dict:
    """Read the frozen per-origin score NPZ, indexed by tuple."""
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            parts = key.split("|")
            if len(parts) != 5:
                continue
            partition, gpu, model, track, metric = parts
            out.setdefault((partition, gpu, model, track), {})[metric] = z[key]
    return out


def _aggregate_gpu(per_origin: dict, partition: str, gpu: str, model: str, track: str) -> dict:
    n = PARTITION_INFO[partition]["n"]
    if (partition, gpu, model, track) not in per_origin:
        raise EvaluationError(f"Missing per-origin group {partition}/{gpu}/{model}/{track}")
    a = per_origin[(partition, gpu, model, track)]
    total = lambda key: float(np.sum(a[key]))
    crps = float(np.mean(a["crps"]))
    abs_y = total("abs_y_sum") / (n * HORIZONS)
    mae = total("mae_sum") / (n * HORIZONS)
    rmse = math.sqrt(total("sse_sum") / (n * HORIZONS))
    return {
        "crps": crps,
        "ncrps": (crps / abs_y) if abs_y > 0 else None,
        "mae": mae,
        "rmse": rmse,
        "nrmse": (rmse / abs_y) if abs_y > 0 else None,
        "is80": total("is80_sum") / (n * HORIZONS),
        "pinball90": total("pin90_sum") / (n * HORIZONS),
        "pinball95": total("pin95_sum") / (n * HORIZONS),
        "pinball99": total("pin99_sum") / (n * HORIZONS),
        "picp80": total("picp80_sum") / (n * HORIZONS),
        "width80": total("width80_sum") / (n * HORIZONS),
        "coverage99_upper": total("coverage99_sum") / (n * HORIZONS),
        "n_origins": n,
    }


def six_gpu_metrics(per_origin: dict, partition: str, model: str, track: str) -> dict:
    """Equal-weight average across the six GPUs.

    Per-GPU metrics are computed first, then averaged equally over the six
    GPUs (origins are not pooled across GPUs). J is the equal-weight average
    of per-GPU CRPS ratios (model/Persistence), not a ratio of pooled CRPS.
    """
    n = PARTITION_INFO[partition]["n"]
    if (partition, GPUS[0], model, track) not in per_origin:
        raise EvaluationError(f"Missing model {model}/{track}")
    pvals = []
    for gpu in GPUS:
        p = _aggregate_gpu(per_origin, partition, gpu, "Persistence", track)
        m = _aggregate_gpu(per_origin, partition, gpu, model, track)
        pvals.append({"gpu": gpu, "model": m, "persistence": p})
    out = {
        key: float(np.mean([v["model"][key] for v in pvals]))
        for key in ("crps", "mae", "rmse", "is80", "pinball90", "pinball95",
                    "pinball99", "picp80", "width80", "coverage99_upper")
    }
    for key in ("ncrps", "nrmse"):
        vals = [v["model"][key] for v in pvals]
        out[key] = None if any(x is None for x in vals) else float(np.mean(vals))
    out["j"] = float(np.mean([
        v["model"]["crps"] / v["persistence"]["crps"] for v in pvals
    ]))
    out["n_origins"] = n
    out["per_gpu"] = pvals
    return out


def final_table_rows(per_origin: dict, partition: str, model_ids) -> list[dict]:
    """Generate SIX_GPU_EQUAL rows using the structure of the frozen final base tables."""
    rows = []
    for model in model_ids:
        for track in TRACKS:
            if (partition, GPUS[0], model, track) not in per_origin:
                # Baselines such as Residual LSTM exist only on the common-grid
                # track A; a missing track must not be fabricated as zero or
                # abort recomputation of other models.
                continue
            m = six_gpu_metrics(per_origin, partition, model, track)
            rows.append({
                "partition": partition,
                "partition_label": PARTITION_INFO[partition]["label"],
                "model": model,
                "model_label": MODEL_LABEL.get(model, model),
                "track": track,
                "track_name": TRACK_NAME[track],
                "gpu": "SIX_GPU_EQUAL",
                "n_origins": m["n_origins"],
                "n_horizons": HORIZONS,
                **{key: m[key] for key in TABLE_METRICS},
                "scope": "CUSTOMER_BASELINE",
                "final_customer_scope": True,
            })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


COMPOSITE_FIELDS = (
    "D_m", "distribution_crps_ratio", "index_100_over_D", "interval_is80_ratio",
    "pin99_only_index", "point_mae_rmse_ratio", "upper_pinball_ratio",
)
EXACT_TABLE_FIELDS = (
    "coverage99_upper", "crps", "is80", "j", "mae", "picp80", "pinball99",
    "rmse", "width80",
)
ASSESSMENT_QAC = ("Residual_LSTM_QAC", BQ_ID, FQ_ID)
EXACT_DIAGNOSTICS = ("A_GIBBS_TRAINED_EXACT", "D_SA_TRAINED_EXACT")


def _frozen_csv(root: Path, table_name: str) -> Path | None:
    for candidate in (root / "tables" / f"{table_name}.csv",
                      root / "final_tables" / f"{table_name}.csv"):
        if candidate.is_file():
            return candidate
    return None


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _compare_rows(table_name: str, rows: list[dict], frozen_rows: list[dict],
                  fields, *, key_fields=("model", "track")) -> dict:
    """Compare field by field using frozen row keys; the frozen CSV determines which rows to check."""
    by_key = {tuple(str(r[k]) for k in key_fields): r for r in rows}
    max_abs = 0.0
    mismatches = []
    compared = 0
    for ref in frozen_rows:
        key = tuple(str(ref[k]) for k in key_fields)
        row = by_key.get(key)
        if row is None:
            mismatches.append({"key": key, "reason": "missing_recomputed_row"})
            continue
        compared += 1
        for field in fields:
            if field not in ref or field not in row:
                mismatches.append({"key": key, "field": field, "reason": "field_absent"})
                continue
            try:
                a, b = float(row[field]), float(ref[field])
            except (TypeError, ValueError):
                mismatches.append({"key": key, "field": field, "reason": "non_numeric",
                                   "recomputed": row.get(field), "frozen": ref.get(field)})
                continue
            diff = abs(a - b)
            max_abs = max(max_abs, diff)
            if diff > 1e-9:
                mismatches.append({"key": key, "field": field, "recomputed": a,
                                   "frozen": b, "abs_diff": diff})
    return {
        "table": table_name,
        "n_rows_recomputed": len(rows),
        "n_rows_frozen": len(frozen_rows),
        "n_rows_compared": compared,
        "fields_checked": list(fields),
        "max_abs_diff": max_abs,
        "mismatches": mismatches,
        "status": "PASS" if not mismatches else "FAIL",
    }


def verify_frozen_tables(frozen_exp05_dir, out_dir) -> dict:
    """Recompute the derivable tables from per-origin NPZ scores and compare each field against the frozen CSV files.

    Frozen tables currently derivable from per-origin score values: 01, 02, 03,
    04, 08, and 10. The direct-sample J of table 05 can be rechecked from the
    same NPZ; its paired bootstrap requires a fixed resampling implementation.
    Tables 06/07/09 depend on raw joint paths, sampling files, and run logs, so
    they are not fabricated here; the related evidence is registered separately
    in audit records.
    """
    root = Path(frozen_exp05_dir)
    npz_path = root / "A3_PER_ORIGIN_METRICS.npz"
    if not npz_path.is_file():
        raise EvaluationError(f"Missing {npz_path}")
    per_origin = load_per_origin(npz_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks = []

    metric_specs = (
        ("TABLE-01_FINAL_BASELINE_VALIDATION_658", "FULL_VALIDATION_658", CUSTOMER_VALIDATION),
        ("TABLE-02_FINAL_BASELINE_HISTORICAL_TEST_660", "HISTORICAL_TEST_660", CUSTOMER_TEST),
        ("TABLE-03_FINAL_QAC_ASSESSMENT_327", "ASSESSMENT_327", ASSESSMENT_QAC),
        ("TABLE-04_FINAL_QAC_HISTORICAL_TEST_660", "HISTORICAL_TEST_660", ASSESSMENT_QAC),
    )
    for table_name, partition, model_ids in metric_specs:
        rows = final_table_rows(per_origin, partition, model_ids)
        _write_csv(out / f"{table_name}_RECOMPUTED.csv", rows)
        frozen_csv = _frozen_csv(root, table_name)
        if frozen_csv is None:
            checks.append({"table": table_name, "status": "FROZEN_TABLE_NOT_PRESENT"})
            continue
        frozen_rows = _read_csv(frozen_csv)
        checks.append(_compare_rows(
            table_name, rows, frozen_rows, TABLE_METRICS,
            key_fields=("partition", "model", "track"),
        ))

    composite_specs = (
        ("FULL_VALIDATION_658",
         CUSTOMER_VALIDATION + (BQ_ID, FQ_ID, "Residual_LSTM_QAC")),
        ("ASSESSMENT_327",
         ("Persistence", "ETS", "Residual_LSTM", B_ID, F_ID, BQ_ID, FQ_ID,
          "Residual_LSTM_QAC")),
        ("HISTORICAL_TEST_660",
         CUSTOMER_TEST + (BQ_ID, FQ_ID, "Residual_LSTM_QAC")),
    )
    composite = []
    for partition, model_ids in composite_specs:
        composite.extend(composite_rows(per_origin, partition, tuple(dict.fromkeys(model_ids))))
    _write_csv(out / "TABLE-08_FINAL_COMPOSITE_PERFORMANCE_INDEX_RECOMPUTED.csv", composite)
    frozen_csv = _frozen_csv(root, "TABLE-08_FINAL_COMPOSITE_PERFORMANCE_INDEX")
    if frozen_csv is None:
        checks.append({"table": "TABLE-08_FINAL_COMPOSITE_PERFORMANCE_INDEX",
                       "status": "FROZEN_TABLE_NOT_PRESENT"})
    else:
        checks.append(_compare_rows(
            "TABLE-08_FINAL_COMPOSITE_PERFORMANCE_INDEX", composite,
            _read_csv(frozen_csv), COMPOSITE_FIELDS,
            key_fields=("partition", "model", "track"),
        ))

    exact_models = (B_ID, F_ID) + EXACT_DIAGNOSTICS
    exact_rows = []
    for partition in ("FULL_VALIDATION_658", "ASSESSMENT_327",
                      "HISTORICAL_TEST_660", "REUSED_PRIMARY_200"):
        exact_rows.extend(final_table_rows(per_origin, partition, exact_models))
    _write_csv(out / "TABLE-10_EXACT_DIAGNOSTIC_COMPARISON_RECOMPUTED.csv", exact_rows)
    frozen_csv = _frozen_csv(root, "TABLE-10_EXACT_DIAGNOSTIC_COMPARISON")
    if frozen_csv is None:
        checks.append({"table": "TABLE-10_EXACT_DIAGNOSTIC_COMPARISON",
                       "status": "FROZEN_TABLE_NOT_PRESENT"})
    else:
        checks.append(_compare_rows(
            "TABLE-10_EXACT_DIAGNOSTIC_COMPARISON", exact_rows,
            _read_csv(frozen_csv), EXACT_TABLE_FIELDS,
            key_fields=("partition", "model", "track"),
        ))

    # TABLE-05 direct-sample J can be rechecked from the same per-origin
    # scores; bootstrap columns cannot be hard-coded here and are audited
    # separately against the frozen bootstrap JSON.
    paired_rows = []
    for partition in ("FULL_VALIDATION_658", "ASSESSMENT_327", "HISTORICAL_TEST_660"):
        for model in (B_ID, F_ID, BQ_ID, FQ_ID):
            for track in TRACKS:
                if (partition, GPUS[0], model, track) not in per_origin:
                    continue
                metrics = six_gpu_metrics(per_origin, partition, model, track)
                paired_rows.append({
                    "partition": partition, "model": model, "track": track,
                    "j_direct_sample": metrics["j"],
                })
    frozen_csv = _frozen_csv(root, "TABLE-05_GIBBS_SA_PAIRED_COMPARISON")
    if frozen_csv is not None:
        frozen_rows = _read_csv(frozen_csv)
        summary = [r for r in frozen_rows if r.get("row_type") == "MODEL_SUMMARY"]
        by_key = {(r["partition"], r["model"], r["track"]): r for r in paired_rows}
        max_abs = 0.0
        mismatches = []
        for ref in summary:
            key = (ref["partition"], ref["model"], ref["track"])
            row = by_key.get(key)
            if row is None or not ref.get("j_direct_sample"):
                continue
            a, b = float(row["j_direct_sample"]), float(ref["j_direct_sample"])
            max_abs = max(max_abs, abs(a - b))
            if abs(a - b) > 1e-9:
                mismatches.append({"key": key, "field": "j_direct_sample",
                                   "recomputed": a, "frozen": b})
        checks.append({
            "table": "TABLE-05_GIBBS_SA_PAIRED_COMPARISON",
            "scope": "DIRECT_SAMPLE_J_ONLY_BOOTSTRAP_AUDITED_SEPARATELY",
            "n_rows_recomputed": len(paired_rows),
            "n_rows_frozen": len(frozen_rows),
            "n_rows_compared": len(summary),
            "fields_checked": ["j_direct_sample"],
            "max_abs_diff": max_abs,
            "mismatches": mismatches,
            "status": "PASS" if not mismatches else "FAIL",
        })

    result = {
        "schema": "GPU_FORECASTING_FROZEN_TABLE_RECHECK_V2",
        "mode": "PER_ORIGIN_SCORE_REAGGREGATION",
        "note": ("Re-aggregates per-origin scores only; raw predictions were not read, "
                 "and no resampling or retraining was performed. Table 05 only "
                 "rechecks direct-sample J; 06/07/09 depend on raw joint/sampling/run assets."),
        "checks": checks,
        "all_pass": all(c["status"] == "PASS" for c in checks),
    }
    write_json(out / "FROZEN_TABLE_RECHECK.json", result)
    return result


COMPOSITE_DIM_KEYS = (
    "distribution_crps", "point_mae_rmse", "interval_is80",
    "upper_pinball_p90_p95_p99",
)


def _aggregate_gpu_components(gpu_components: list[dict]) -> dict | None:
    """Equal-weight six-GPU aggregation: average each dimension's ratio first, then compute D_m and 100/D_m.

    The P99-only sensitivity metric uses an independent mean of per-GPU P99
    loss ratios and never reuses the combined P90/P95/P99 upper-tail dimension.
    """
    if len(gpu_components) != len(GPUS):
        return None
    if any(c.get("dims") is None for c in gpu_components):
        return None
    if any(any(c["dims"].get(k) is None for k in COMPOSITE_DIM_KEYS)
           for c in gpu_components):
        return None
    dims = {
        key: float(np.mean([c["dims"][key] for c in gpu_components]))
        for key in COMPOSITE_DIM_KEYS
    }
    d_m = float(np.mean(list(dims.values())))
    index = float(100.0 / d_m) if d_m > 0 else None
    pin_ratios = [c.get("pin99_only_ratio") for c in gpu_components]
    if any(x is None for x in pin_ratios):
        pin99_ratio = None
        pin99 = None
    else:
        pin99_ratio = float(np.mean(pin_ratios))
        pin99 = float(100.0 / pin99_ratio) if pin99_ratio > 0 else None
    return {
        "dims": dims,
        "D_m": d_m,
        "index_100_over_D": index,
        "pin99_only_ratio": pin99_ratio,
        "pin99_only_index": pin99,
    }


def composite_direct_sample(per_origin: dict, partition: str,
                            model: str, track: str) -> dict | None:
    """Direct-sample (unresampled) six-GPU four-dimension composite index; the single primary-evaluation implementation."""
    if (partition, GPUS[0], model, track) not in per_origin:
        return None
    m = six_gpu_metrics(per_origin, partition, model, track)
    comps = []
    for v in m["per_gpu"]:
        comps.append(composite_index(v["model"], v["persistence"]))
    return _aggregate_gpu_components(comps)


def bootstrap_entry(per_origin: dict, partition: str, model: str, track: str,
                    *, reps: int = BOOTSTRAP_REPS) -> dict:
    """Recompute the 2000-replicate block bootstrap for one model/track with the frozen parameters.

    Every replicate follows the primary-evaluation formula exactly:
    1. For each GPU, recompute CRPS/MAE/RMSE/IS80 and the upper-tail ratio on
       the resampled sample;
    2. Average each dimension's ratio equally across the six GPUs;
    3. Average the four dimensions equally to obtain D_m, then take 100/D_m.
    The direct-sample point estimate and the replicate mean are reported
    separately.
    """
    n = PARTITION_INFO[partition]["n"]
    idxs = block_indices(n, BOOTSTRAP_BLOCK, reps, BOOTSTRAP_SEED)
    j_gpu = []
    dims_gpu = []  # each: [4, reps]
    pin99_gpu = []
    for gpu in GPUS:
        pm = per_origin[(partition, gpu, "Persistence", track)]
        mm = per_origin[(partition, gpu, model, track)]
        boot_crps_m = np.mean(mm["crps"][idxs], axis=1)
        boot_crps_p = np.mean(pm["crps"][idxs], axis=1)
        rdist = boot_crps_m / boot_crps_p
        j_gpu.append(rdist)
        if track == "A":
            mae = np.sum(mm["mae_sum"][idxs], axis=1) / (n * HORIZONS)
            mae_p = np.sum(pm["mae_sum"][idxs], axis=1) / (n * HORIZONS)
            rmse = np.sqrt(np.sum(mm["sse_sum"][idxs], axis=1) / (n * HORIZONS))
            rmse_p = np.sqrt(np.sum(pm["sse_sum"][idxs], axis=1) / (n * HORIZONS))
            is80 = np.sum(mm["is80_sum"][idxs], axis=1) / (n * HORIZONS)
            is80_p = np.sum(pm["is80_sum"][idxs], axis=1) / (n * HORIZONS)
            point = 0.5 * (mae / mae_p + rmse / rmse_p)
            pin_ratios = [
                np.sum(mm[k][idxs], axis=1) / np.sum(pm[k][idxs], axis=1)
                for k in ("pin90_sum", "pin95_sum", "pin99_sum")
            ]
            upper = np.mean(pin_ratios, axis=0)
            dims_gpu.append(np.stack([rdist, point, is80 / is80_p, upper], axis=0))
            pin99_gpu.append(pin_ratios[2])
    j6 = np.mean(np.asarray(j_gpu), axis=0)
    direct_j = float(np.mean([
        float(np.mean(per_origin[(partition, gpu, model, track)]["crps"]))
        / float(np.mean(per_origin[(partition, gpu, "Persistence", track)]["crps"]))
        for gpu in GPUS
    ]))
    out = {
        "model": model, "track": track,
        # Legacy alias remains the replicate mean; direct-sample estimate is
        # exposed explicitly to avoid conflating the two quantities.
        "J_estimate": float(np.mean(j6)),
        "J_mean_replicate": float(np.mean(j6)),
        "J_direct_sample": direct_j,
        "J_ci95": [float(np.percentile(j6, 2.5)), float(np.percentile(j6, 97.5))],
        "CRPSS_estimate": float(1.0 - np.mean(j6)),
        "CRPSS_mean_replicate": float(1.0 - np.mean(j6)),
        "CRPSS_direct_sample": float(1.0 - direct_j),
    }
    if dims_gpu:
        # Exact main-evaluation order on every replicate: aggregate dimension
        # ratios over six GPUs first, then average four dimensions, then 100/D.
        dims6 = np.mean(np.asarray(dims_gpu), axis=0)  # [4, reps]
        D_rep = np.mean(dims6, axis=0)
        c6 = 100.0 / D_rep
        direct = composite_direct_sample(per_origin, partition, model, track)
        out["composite_index_estimate"] = float(np.mean(c6))
        out["composite_index_mean_replicate"] = float(np.mean(c6))
        out["composite_index_direct_sample"] = (
            float(direct["index_100_over_D"])
            if direct is not None and direct.get("index_100_over_D") is not None
            else None
        )
        out["composite_index_ci95"] = [
            float(np.percentile(c6, 2.5)), float(np.percentile(c6, 97.5))
        ]
        pin_ratio_rep = np.mean(np.asarray(pin99_gpu), axis=0)
        pin_rep = 100.0 / pin_ratio_rep
        out["pin99_only_index_mean_replicate"] = float(np.mean(pin_rep))
        out["pin99_only_index_ci95"] = [
            float(np.percentile(pin_rep, 2.5)),
            float(np.percentile(pin_rep, 97.5)),
        ]
        out["pin99_only_index_direct_sample"] = (
            float(direct["pin99_only_index"])
            if direct is not None and direct.get("pin99_only_index") is not None
            else None
        )
    return out


def composite_rows(per_origin: dict, partition: str, model_ids) -> list[dict]:
    """Recompute the SIX_GPU_EQUAL four-dimension composite index (descriptive, not an admission decision).

    The frozen order is: first compute the model/Persistence four-dimension
    ratios per GPU, then take the equal-weight mean of each dimension across
    the six GPUs, and finally let ``D_m`` be the mean of the four dimensions.
    ``pin99_only_index`` uses an independent equal-weight six-GPU P99 loss
    ratio: aggregate the ratios first, then take 100/r; it must not mix in
    P90/P95 and must not reuse the composite upper-tail dimension.
    """
    rows = []
    for model in model_ids:
        for track in TRACKS:
            if (partition, GPUS[0], model, track) not in per_origin:
                continue
            m = six_gpu_metrics(per_origin, partition, model, track)
            gpu_comps = [
                composite_index(v["model"], v["persistence"])
                for v in m["per_gpu"]
            ]
            agg = _aggregate_gpu_components(gpu_comps)
            if agg is None:
                continue
            dims = agg["dims"]
            rows.append({
                "schema": "P2_FSFB_COMPOSITE_INDEX_V1",
                "partition": partition, "partition_label": PARTITION_INFO[partition]["label"],
                "gpu": "SIX_GPU_EQUAL", "gpu_label": "SIX_GPU_EQUAL",
                "model": model, "model_label": MODEL_LABEL.get(model, model), "track": track,
                "D_m": agg["D_m"], "index_100_over_D": agg["index_100_over_D"],
                "pin99_only_index": agg["pin99_only_index"],
                "distribution_crps_ratio": dims["distribution_crps"],
                "point_mae_rmse_ratio": dims["point_mae_rmse"],
                "interval_is80_ratio": dims["interval_is80"],
                "upper_pinball_ratio": dims["upper_pinball_p90_p95_p99"],
                "mae": m["mae"], "rmse": m["rmse"], "crps": m["crps"],
                "is80": m["is80"], "pinball90": m["pinball90"],
                "pinball95": m["pinball95"], "pinball99": m["pinball99"],
                "scope": "SIX_GPU_EQUAL_MEAN_OF_RATIOS_THEN_DIMENSION_MEAN",
            })
    return rows


def check_frozen_manifest(frozen_root, manifest_path) -> dict:
    """Check the existence and SHA256 of each files entry in the manifest."""
    from .io import sha256_file

    root = Path(frozen_root)
    manifest = read_json(manifest_path)
    entries = manifest.get("files", manifest.get("entries", []))
    problems = []
    for e in entries:
        rel = Path(e.get("customer_path", e.get("path", "")))
        bases = [root, root.parent]
        if root.name == "frozen":
            bases.append(root.parent.parent)
        candidates = [base / rel for base in bases]
        path = next((c for c in candidates if c.is_file()), candidates[0])
        if not path.is_file():
            problems.append({"path": str(path), "error": "missing"})
            continue
        if sha256_file(path) != e.get("sha256"):
            problems.append({"path": str(path), "error": "sha256_mismatch"})
    return {
        "n_entries": len(entries),
        "n_problems": len(problems),
        "problems": problems,
        "all_pass": not problems,
    }

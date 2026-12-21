"""Re-score imported per-origin prediction assets against evaluation labels.

This module implements the manifest, SHA256, coverage, sample-budget and
optional QAC/grid/joint gates behind ``gpu-forecast evaluate`` and
``gpu-forecast reproduce --level rescore``.  Output-path protection stays in
:mod:`gpu_forecasting.cli` so that all commands share one write guard.

The scoring functions here are pure data transformations over explicitly
provided assets; they never train models, call an SA solver or write into
frozen result directories.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .io import read_json, sha256_file, utcnow, write_json

# Imported prediction assets may retain historical float32-inverse anchors that
# differ from raw demand anchors by ~1e-5.  This tolerance only checks asset
# identity; it is never used in evaluation arithmetic.
ANCHOR_MATCH_ATOL = 2e-4


def load_support_asset(path) -> np.ndarray:
    """Load the common-grid support from a ``.npy`` array or NPZ ``support`` key."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"support asset does not exist: {p}")
    if p.suffix == ".npy":
        support = np.load(p, allow_pickle=False)
    else:
        with np.load(p, allow_pickle=False) as z:
            if "support" not in z.files:
                raise ValueError(f"{p} is missing the support key")
            support = np.asarray(z["support"], dtype=np.float64)
    support = np.asarray(support, dtype=np.float64).reshape(-1)
    if support.size < 2 or np.any(~np.isfinite(support)) or np.any(np.diff(support) <= 0.0):
        raise ValueError("support must be at least two strictly increasing finite centre points")
    return support


def load_label_asset(labels_path) -> dict:
    """Load and validate labels, optional anchors, support and high threshold."""
    with np.load(labels_path, allow_pickle=False) as z:
        files = set(z.files)
        if "origins" not in files or "y" not in files:
            raise ValueError("labels NPZ requires origins[N] and y[N,4]")
        origins = np.asarray(z["origins"], dtype=np.int64).reshape(-1)
        y = np.asarray(z["y"], dtype=np.float64)
        anchors = np.asarray(z["anchors"], dtype=np.float64).reshape(-1) \
            if "anchors" in files else None
        support = np.asarray(z["support"], dtype=np.float64).reshape(-1) \
            if "support" in files else None
        threshold = np.asarray(z["high_threshold"], dtype=np.float64).reshape(-1) \
            if "high_threshold" in files else (
            np.asarray(z["high_demand_k"], dtype=np.float64).reshape(-1)
            if "high_demand_k" in files else None
        )
    if y.ndim != 2 or y.shape[1] != 4 or origins.size != y.shape[0]:
        raise ValueError("labels NPZ requires origins[N] and y[N,4]")
    if len(set(int(o) for o in origins)) != origins.size:
        raise ValueError("labels Origins contain duplicates")
    if not np.all(np.isfinite(y)):
        raise ValueError("labels y contains non-finite values")
    if anchors is not None:
        if anchors.size != origins.size:
            raise ValueError("labels anchors count does not match the number of Origins")
        if not np.all(np.isfinite(anchors)):
            raise ValueError("labels anchors contain non-finite values")
    if threshold is not None:
        if threshold.size not in (1, origins.size):
            raise ValueError("labels high_threshold must be a scalar or per-Origin length")
        if not np.all(np.isfinite(threshold)):
            raise ValueError("labels high_threshold contains non-finite values")
    if support is not None:
        support = np.asarray(support, dtype=np.float64).reshape(-1)
        if (support.size < 2 or not np.all(np.isfinite(support))
                or np.any(np.diff(support) <= 0.0)):
            raise ValueError("labels support must be at least two strictly increasing finite centre points")
    return {
        "origins": origins, "y": y, "anchors": anchors, "support": support,
        "threshold": threshold,
        "path": str(labels_path), "sha256": sha256_file(labels_path),
    }


def read_prediction_manifest(predictions: Path, manifest_path=None) -> tuple[dict, Path]:
    """Read and validate the prediction-run manifest; missing/ambiguous identity fails."""
    p = Path(manifest_path) if manifest_path else Path(predictions) / "PREDICTION_RUN.json"
    if not p.is_file():
        raise ValueError(
            f"Prediction run manifest {p} is missing; cannot verify prediction identity, SHA256, and Origin coverage"
        )
    meta = read_json(p)
    if not isinstance(meta, dict):
        raise ValueError(f"{p} is not a JSON object")
    schema = str(meta.get("schema", ""))
    if not schema.startswith("GPU_FORECASTING_PREDICTION_RUN_"):
        raise ValueError(f"{p} schema {schema!r} is not a prediction run manifest")
    if str(meta.get("backend")) not in ("gibbs", "sa", "exact"):
        raise ValueError(f"{p} has invalid backend: {meta.get('backend')!r}")
    if not meta.get("gpu"):
        raise ValueError(f"{p} is missing gpu identity")
    budget = int(meta.get("samples_per_origin", 0) or 0)
    if budget <= 0:
        raise ValueError(f"{p} is missing a valid samples_per_origin sample budget")
    index = meta.get("index")
    if not isinstance(index, list) or not index:
        raise ValueError(f"{p} index is missing or empty")
    if int(meta.get("n_origins", -1)) != len(index):
        raise ValueError(f"{p} n_origins does not match index length")
    seen_origins, seen_files = set(), set()
    for entry in index:
        if not isinstance(entry, dict):
            raise ValueError(f"{p} index entry is not an object")
        for key in ("origin", "file", "samples", "sha256"):
            if key not in entry:
                raise ValueError(f"{p} index entry is missing {key}")
        name = str(entry["file"])
        if (Path(name).name != name or not name.lower().startswith("origin_")
                or not name.endswith(".npz")):
            raise ValueError(f"{p} has invalid prediction filename {name!r}")
        if int(entry["samples"]) != budget:
            raise ValueError(
                f"{p} entry {name} samples={entry['samples']} != budget {budget}"
            )
        digest = str(entry["sha256"])
        if len(digest) != 32 * 2:
            raise ValueError(f"{p} entry {name} has invalid sha256 format")
        origin = int(entry["origin"])
        if origin in seen_origins:
            raise ValueError(f"{p} index contains duplicate Origin {origin}")
        if name in seen_files:
            raise ValueError(f"{p} index contains duplicate file {name}")
        seen_origins.add(origin)
        seen_files.add(name)
    return meta, p


def metric_row(pmf_rows, atom_rows, y) -> dict:
    """Compute all marginal metrics for one prediction using frozen definitions."""
    from .metrics import pmf_metrics

    crps_h = []
    mae_sum = sse_sum = is80_sum = 0.0
    pin90 = pin95 = pin99 = picp80 = width80 = cov99 = 0.0
    for h in range(4):
        metric = pmf_metrics(pmf_rows[h], atom_rows[h], float(y[h]))
        crps_h.append(float(metric["crps"]))
        mae_sum += float(metric["mae"])
        sse_sum += float(metric["sse"])
        is80_sum += float(metric["is80"])
        pin90 += float(metric["pinball90"])
        pin95 += float(metric["pinball95"])
        pin99 += float(metric["pinball99"])
        picp80 += float(metric["picp80"])
        width80 += float(metric["width80"])
        cov99 += float(metric["coverage99_upper"])
    return {
        "crps": float(np.mean(crps_h)),
        "crps_h": crps_h,
        "mae_sum": mae_sum,
        "sse_sum": sse_sum,
        "abs_y_sum": float(np.sum(np.abs(y))),
        "is80_sum": is80_sum,
        "pin90_sum": pin90,
        "pin95_sum": pin95,
        "pin99_sum": pin99,
        "picp80_sum": picp80,
        "width80_sum": width80,
        "coverage99_sum": cov99,
    }


def aggregate_metric_rows(rows, key: str) -> dict:
    """Aggregate per-origin metric records under ``key`` into summary metrics."""
    values = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        return {"status": "UNAVAILABLE"}
    n = len(values)
    total = lambda k: float(sum(float(v[k]) for v in values))
    abs_y = total("abs_y_sum") / (4 * n)
    crps = float(np.mean([float(v["crps"]) for v in values]))
    mae = total("mae_sum") / (4 * n)
    rmse = float(np.sqrt(total("sse_sum") / (4 * n)))
    return {
        "status": "SCORED",
        "n_origins": n,
        "crps": crps,
        "ncrps": (crps / abs_y) if abs_y > 0 else None,
        "crps_h_mean": [float(np.mean([v["crps_h"][h] for v in values])) for h in range(4)],
        "mae": mae,
        "rmse": rmse,
        "nrmse": (rmse / abs_y) if abs_y > 0 else None,
        "is80": total("is80_sum") / (4 * n),
        "pinball90": total("pin90_sum") / (4 * n),
        "pinball95": total("pin95_sum") / (4 * n),
        "pinball99": total("pin99_sum") / (4 * n),
        "picp80": total("picp80_sum") / (4 * n),
        "width80": total("width80_sum") / (4 * n),
        "coverage99_upper": total("coverage99_sum") / (4 * n),
    }


def _verify_prediction_files(predictions: Path, meta: dict) -> None:
    """Require exact manifest/file set equality and matching per-file SHA256."""
    listed = [str(e["file"]) for e in meta["index"]]
    actual_files = sorted(
        p.name for p in predictions.iterdir()
        if p.is_file() and p.name.lower().startswith("origin_") and p.suffix == ".npz"
    )
    if set(actual_files) != set(listed):
        missing = sorted(set(listed) - set(actual_files))
        extra = sorted(set(actual_files) - set(listed))
        raise ValueError(
            f"{predictions} prediction files do not match the manifest: missing {missing[:4]}, "
            f"extra {extra[:4]}"
        )
    for entry in meta["index"]:
        if sha256_file(predictions / str(entry["file"])) != str(entry["sha256"]):
            raise ValueError(
                f"Prediction file {entry['file']} SHA256 does not match the manifest index"
            )


def _resolve_origin_coverage(labels: dict, meta: dict, allow_partial: bool) -> dict:
    """Check prediction/label Origin sets and return coverage context."""
    label_origins = labels["origins"]
    pred_origins = [int(e["origin"]) for e in meta["index"]]
    label_index = {int(o): i for i, o in enumerate(label_origins)}
    extra_origins = sorted(set(pred_origins) - set(label_index))
    if extra_origins:
        raise ValueError(
            f"Predictions contain Origins not in the labels: {extra_origins[:8]} ({len(extra_origins)} total)"
        )
    missing_origins = sorted(set(int(o) for o in label_origins) - set(pred_origins))
    if missing_origins and not allow_partial:
        raise ValueError(
            f"Predictions cover only {len(pred_origins)}/{label_origins.size} labeled Origins; "
            f"missing {missing_origins[:8]}. For explicit partial coverage, add --allow-partial."
        )
    coverage_status = "PARTIAL_EXPLICIT" if missing_origins else "FULL"
    return {
        "label_origins": label_origins,
        "label_index": label_index,
        "missing_origins": missing_origins,
        "coverage_status": coverage_status,
    }


def _resolve_support(labels: dict, support_path):
    """Resolve the common-grid support and its bin edges, if provided."""
    from .metrics import support_edges

    if support_path is not None:
        support = load_support_asset(support_path)
        support_source = str(support_path)
    elif labels["support"] is not None:
        support = labels["support"]
        support_source = "LABELS_NPZ"
    else:
        support = None
        support_source = None
    edges = support_edges(support) if support is not None else None
    return support, edges, support_source


def _resolve_qac(backend: str, gpu: str, qac_maps_path):
    """Load QAC maps for the prediction backend and reject unsupported/missing maps."""
    from .calibration import load_frozen_qac_maps

    qac_backend = {"gibbs": "B", "sa": "F"}.get(backend)
    if qac_maps_path is None:
        return None, qac_backend
    if qac_backend is None:
        raise ValueError(f"backend {backend} has no frozen QAC maps; exact does not apply QAC")
    qac_loaded = load_frozen_qac_maps(qac_maps_path)
    if gpu not in qac_loaded["maps"].get(qac_backend, {}):
        raise ValueError(f"QAC maps are missing {qac_backend}/{gpu}")
    return qac_loaded, qac_backend


def _resolve_thresholds(labels: dict, high_threshold):
    """Resolve the joint high-demand threshold values and their source label."""
    if high_threshold is not None:
        threshold_value = float(high_threshold)
        return (np.full(labels["origins"].size, threshold_value), "COMMAND_LINE")
    if labels["threshold"] is not None:
        t = labels["threshold"]
        threshold_values = np.full(labels["origins"].size, float(t[0])) \
            if t.size == 1 else t
        return threshold_values, "LABELS_NPZ"
    return None, None


def _load_origin_arrays(predictions: Path, entry: dict, budget: int) -> tuple[int, np.ndarray, float]:
    """Load one origin NPZ and validate origin, anchor, values, bits and codes."""
    origin = int(entry["origin"])
    with np.load(predictions / str(entry["file"]), allow_pickle=False) as z:
        if "origin" not in z.files or "values" not in z.files or "anchor" not in z.files:
            raise ValueError(f"{entry['file']} is missing origin/values/anchor")
        file_origin = int(np.asarray(z["origin"]).reshape(-1)[0])
        values = np.asarray(z["values"], dtype=np.float64)
        anchor = float(np.asarray(z["anchor"]).reshape(-1)[0])
        bits = np.asarray(z["bits"], dtype=np.float64) if "bits" in z.files else None
        codes = np.asarray(z["codes"], dtype=np.int64) if "codes" in z.files else None
    if file_origin != origin:
        raise ValueError(f"{entry['file']} origin field {file_origin} != {origin}")
    if not np.isfinite(anchor):
        raise ValueError(f"{entry['file']} anchor is non-finite")
    if values.shape != (budget, 4) or not np.all(np.isfinite(values)):
        raise ValueError(f"{entry['file']} values shape/finiteness error {values.shape}")
    if bits is None or bits.shape != (budget, 28):
        raise ValueError(f"{entry['file']} is missing bits or its shape is not [{budget},28]")
    if not np.all(np.isin(bits, (0.0, 1.0))):
        raise ValueError(f"{entry['file']} bits are not 0/1")
    if codes is None or codes.shape != (budget, 4):
        raise ValueError(f"{entry['file']} is missing codes or its shape is not [{budget},4]")
    if np.any(codes < 0) or np.any(codes >= 128):
        raise ValueError(f"{entry['file']} codes are outside the DDA-H state range")
    return origin, values, anchor


def _score_one_origin(
    *,
    origin: int,
    values: np.ndarray,
    anchor: float,
    y: np.ndarray,
    label_idx: int,
    labels: dict,
    entry: dict,
    budget: int,
    support,
    edges,
    qac_loaded,
    qac_backend,
    gpu: str,
    threshold_values,
) -> dict:
    """Compute native/grid/QAC/joint metrics for one validated origin prediction."""
    from .calibration import apply_frozen_map
    from .metrics import (empirical_pmf, joint_scores_two_groups,
                          project_pmf_to_grid)

    if labels["anchors"] is not None:
        if abs(anchor - float(labels["anchors"][label_idx])) > ANCHOR_MATCH_ATOL:
            raise ValueError(
                f"{entry['file']} anchor {anchor} does not match label anchor "
                f"{float(labels['anchors'][label_idx])}"
            )
    atoms_pmf = [empirical_pmf(values[:, h]) for h in range(4)]
    native = metric_row([p for _, p in atoms_pmf], [a for a, _ in atoms_pmf], y)
    grid = None
    if support is not None:
        mass = [project_pmf_to_grid(p, a, edges, support)[1]
                for a, p in atoms_pmf]
        grid = metric_row(mass, [support] * 4, y)
    qac_native = None
    qac_grid = None
    if qac_loaded is not None:
        qa_rows, qp_rows = [], []
        for a, p in atoms_pmf:
            qa, qp, _ = apply_frozen_map(
                qac_loaded, backend=qac_backend, gpu=gpu, pmf=p, atoms=a
            )
            qa_rows.append(qa)
            qp_rows.append(qp)
        qac_native = metric_row(qp_rows, qa_rows, y)
        if support is not None:
            qm = [project_pmf_to_grid(qp_rows[h], qa_rows[h], edges, support)[1]
                  for h in range(4)]
            qac_grid = metric_row(qm, [support] * 4, y)

    joint = None
    if threshold_values is not None:
        if budget % 2 != 0:
            raise ValueError("joint/tail scoring requires an even sample budget")
        joint = joint_scores_two_groups(
            values[: budget // 2], values[budget // 2:], y,
            float(threshold_values[label_idx]),
        )
        joint["high_threshold"] = float(threshold_values[label_idx])
    return {
        "origin": origin,
        "anchor": anchor,
        "n_samples": int(values.shape[0]),
        "y": y.tolist(),
        "native": native,
        "grid": grid,
        "qac_native": qac_native,
        "qac_grid": qac_grid,
        "joint": joint,
        # Compatibility fields kept for existing consumers: native marginal scores.
        "crps": native["crps"],
        "mae_sum": native["mae_sum"],
        "sse_sum": native["sse_sum"],
        "abs_y_sum": native["abs_y_sum"],
        "crps_h": native["crps_h"],
    }


def _write_per_origin_outputs(
    out: Path,
    *,
    rows: list[dict],
    predictions: Path,
    manifest_path: Path,
    labels: dict,
    labels_path: Path,
) -> None:
    """Write the per-origin JSON and CSV artifacts for a rescore run."""
    write_json(out / "RESCORE_PER_ORIGIN.json", {
        "schema": "GPU_FORECASTING_RESCORE_PER_ORIGIN_V2",
        "created_utc": utcnow(),
        "predictions": str(predictions),
        "prediction_manifest": {"path": str(manifest_path),
                                "sha256": sha256_file(manifest_path)},
        "labels": {"path": str(labels_path), "sha256": labels["sha256"]},
        "n_origins": len(rows),
        "rows": rows,
    })
    fieldnames = [
        "origin", "anchor", "n_samples", "crps", "mae_sum", "sse_sum", "abs_y_sum",
        "is80_sum", "pin90_sum", "pin95_sum", "pin99_sum", "picp80_sum",
        "width80_sum", "coverage99_sum", "grid_crps", "qac_crps", "joint_ES",
    ]
    with (out / "RESCORE_PER_ORIGIN.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {k: row[k] for k in fieldnames if k in row}
            flat.update({
                "grid_crps": row["grid"]["crps"] if row["grid"] else "",
                "qac_crps": row["qac_native"]["crps"] if row["qac_native"] else "",
                "joint_ES": row["joint"]["ES"] if row["joint"] else "",
            })
            writer.writerow({k: flat.get(k, "") for k in fieldnames})


def _summarize_joint(rows: list[dict], threshold_values, threshold_source) -> dict:
    """Build the joint/tail summary status block."""
    joint_rows = [r["joint"] for r in rows if r["joint"] is not None]
    if threshold_values is None:
        return {
            "status": "NOT_SCORED_NO_HIGH_THRESHOLD",
            "reason": "labels do not provide high_threshold, and --high-threshold was not passed",
            "counts_as_pass": False,
        }
    return {
        "status": "SCORED",
        "n_origins": len(joint_rows),
        "threshold_source": threshold_source,
        "means": {
            k: float(np.mean([float(j[k]) for j in joint_rows]))
            for k in joint_rows[0] if k != "high_threshold"
        } if joint_rows else {},
        "counts_as_pass": True,
    }


def _build_gates(
    *,
    coverage: dict,
    budget: int,
    support,
    support_source,
    qac_loaded,
    threshold_values,
    threshold_source,
    scored_origins: int,
) -> list[dict]:
    """Build explicit rescore gates; skipped optional assets remain visible."""
    return [
        {"name": "prediction_manifest", "status": "PASS"},
        {"name": "manifest_sha256_index", "status": "PASS"},
        {"name": "origin_coverage",
         "status": "PASS" if coverage["coverage_status"] == "FULL" else "FAIL",
         "coverage_status": coverage["coverage_status"],
         "expected": int(coverage["label_origins"].size),
         "scored": scored_origins,
         "missing": len(coverage["missing_origins"])},
        {"name": "sample_budget", "status": "PASS", "n_samples": budget},
        {"name": "label_match", "status": "PASS"},
        {"name": "no_extra_origins", "status": "PASS"},
        {"name": "support_grid", "status": "PASS" if support is not None else "SKIPPED",
         "source": support_source},
        {"name": "qac_maps", "status": "PASS" if qac_loaded is not None else "SKIPPED"},
        {"name": "joint_threshold",
         "status": "PASS" if threshold_values is not None else "FAIL",
         "source": threshold_source},
    ]


def score_prediction_dir(
    predictions: Path,
    labels_path: Path,
    out: Path,
    *,
    support_path=None,
    qac_maps_path=None,
    high_threshold=None,
    allow_partial: bool = False,
    manifest_path=None,
) -> dict:
    """Rescore raw per-origin prediction files with manifest and coverage gates.

    ``out`` must already be validated by the caller's output-path guard.
    """
    predictions = Path(predictions)
    labels_path = Path(labels_path)
    labels = load_label_asset(labels_path)
    meta, manifest_path = read_prediction_manifest(predictions, manifest_path)
    budget = int(meta["samples_per_origin"])
    backend = str(meta["backend"])
    gpu = str(meta["gpu"])

    _verify_prediction_files(predictions, meta)
    coverage = _resolve_origin_coverage(labels, meta, allow_partial)
    support, edges, support_source = _resolve_support(labels, support_path)
    qac_loaded, qac_backend = _resolve_qac(backend, gpu, qac_maps_path)
    threshold_values, threshold_source = _resolve_thresholds(labels, high_threshold)

    rows = []
    label_index = coverage["label_index"]
    for entry in meta["index"]:
        origin, values, anchor = _load_origin_arrays(predictions, entry, budget)
        idx = label_index[origin]
        rows.append(_score_one_origin(
            origin=origin, values=values, anchor=anchor, y=labels["y"][idx],
            label_idx=idx, labels=labels, entry=entry, budget=budget,
            support=support, edges=edges, qac_loaded=qac_loaded,
            qac_backend=qac_backend, gpu=gpu, threshold_values=threshold_values,
        ))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write_per_origin_outputs(
        out, rows=rows, predictions=predictions, manifest_path=manifest_path,
        labels=labels, labels_path=labels_path,
    )
    joint_summary = _summarize_joint(rows, threshold_values, threshold_source)
    gates = _build_gates(
        coverage=coverage, budget=budget, support=support,
        support_source=support_source, qac_loaded=qac_loaded,
        threshold_values=threshold_values, threshold_source=threshold_source,
        scored_origins=len(rows),
    )
    summary = {
        "schema": "GPU_FORECASTING_RESCORE_SUMMARY_V2",
        "created_utc": utcnow(),
        "predictions": str(predictions),
        "labels": str(labels_path),
        "prediction_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "schema": str(meta.get("schema")),
            "backend": backend,
            "gpu": gpu,
            "n_origins": int(meta["n_origins"]),
            "samples_per_origin": budget,
            "solver_identity": (meta.get("sa_solver") or {}).get("identity"),
            "solver_classification": (meta.get("sa_solver") or {}).get("solver_classification"),
        },
        "coverage": {
            "expected_origins": int(coverage["label_origins"].size),
            "scored_origins": len(rows),
            "missing_origins": len(coverage["missing_origins"]),
            "missing_origins_preview": coverage["missing_origins"][:8],
            "extra_origins": 0,
            "coverage_status": coverage["coverage_status"],
            "claims_full_coverage": coverage["coverage_status"] == "FULL",
            "coverage_basis": "PROVIDED_LABELS_NPZ",
        },
        "sample_budget": budget,
        "n_origins": len(rows),
        "support": {
            "status": "SCORED" if support is not None else "UNAVAILABLE_NO_SUPPORT_ASSET",
            "source": support_source,
            "n_atoms": int(support.size) if support is not None else 0,
        },
        "qac": {
            "status": "SCORED" if qac_loaded is not None else "NOT_REQUESTED",
            "maps_path": str(qac_maps_path) if qac_maps_path is not None else None,
            "maps_sha256": qac_loaded.get("sha256") if qac_loaded is not None else None,
            "backend": qac_backend,
            "joint_status": "N/A_JOINT_DISTRIBUTION_NOT_ESTABLISHED"
            if qac_loaded is not None else None,
        },
        "joint": joint_summary,
        "metrics_native": aggregate_metric_rows(rows, "native"),
        "metrics_grid": aggregate_metric_rows(rows, "grid"),
        "metrics_qac_native": aggregate_metric_rows(rows, "qac_native"),
        "metrics_qac_grid": aggregate_metric_rows(rows, "qac_grid"),
        "gates": gates,
        "all_pass": all(g["status"] in ("PASS", "SKIPPED") for g in gates),
        "basis": "REAL_PER_ORIGIN_RESCORING_WITH_MANIFEST_AND_COVERAGE_GATES",
        "note": ("Reconstruct physical-atom PMFs from raw predictions and score per Origin against labels; "
                 "grid and QAC are computed only when the corresponding assets/maps are explicitly provided."),
    }
    write_json(out / "RESCORE_SUMMARY.json", summary)
    return summary

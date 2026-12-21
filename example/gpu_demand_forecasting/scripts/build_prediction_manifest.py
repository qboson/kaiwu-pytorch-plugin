#!/usr/bin/env python3
"""Build a verifiable PREDICTION_RUN manifest for existing ORIGIN_*.npz assets.

The script registers identity, SHA256, origin coverage and sample budget for
predictions the customer legally obtained. It does not generate predictions,
call SA or retrain; it only reads existing NPZ files and writes a manifest.
Each prediction file must contain ``origin``, ``values [N,4]``, ``anchor``,
``bits [N,28]`` and ``codes [N,4]``.

Example::

    python scripts/build_prediction_manifest.py \
        --predictions <dir_with_ORIGIN_*.npz> \
        --backend gibbs --gpu A100-P00 \
        --source-label FROZEN_FULL_VALIDATION_658 \
        --out <dir>/PREDICTION_RUN.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--backend", choices=("gibbs", "sa", "exact"), required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--samples-per-origin", type=int, default=2048)
    parser.add_argument("--source-label", required=True)
    parser.add_argument("--solver-identity", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--force", action="store_true", help="allow overwriting an existing manifest")
    args = parser.parse_args(argv)

    directory = Path(args.predictions)
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.name.lower().startswith("origin_") and p.suffix == ".npz"
    )
    if not files:
        print(f"[FAIL] no origin_*.npz files found in {directory}", file=sys.stderr)
        return 1
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"[FAIL] {out} already exists; use --force to overwrite", file=sys.stderr)
        return 1

    index = []
    origins = []
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            for key in ("origin", "values", "anchor", "bits", "codes"):
                if key not in keys:
                    print(f"[FAIL] {path} is missing {key}", file=sys.stderr)
                    return 1
            origin = int(np.asarray(z["origin"]).reshape(-1)[0])
            values = np.asarray(z["values"], dtype=np.float64)
            bits = np.asarray(z["bits"], dtype=np.float64)
            codes = np.asarray(z["codes"])
            anchor = float(np.asarray(z["anchor"]).reshape(-1)[0])
        n = int(args.samples_per_origin)
        if values.shape != (n, 4) or not np.all(np.isfinite(values)):
            print(f"[FAIL] {path} values shape/finiteness error {values.shape}", file=sys.stderr)
            return 1
        if bits.shape != (n, 28) or not np.all(np.isin(bits, (0.0, 1.0))):
            print(f"[FAIL] {path} bits shape/value error {bits.shape}", file=sys.stderr)
            return 1
        if codes.shape != (n, 4) or np.any(codes < 0) or np.any(codes >= 128):
            print(f"[FAIL] {path} codes shape/range error {codes.shape}", file=sys.stderr)
            return 1
        if not np.isfinite(anchor):
            print(f"[FAIL] {path} anchor is non-finite", file=sys.stderr)
            return 1
        digits = "".join(ch for ch in path.stem if ch.isdigit())
        if not digits or int(digits) != origin:
            print(f"[FAIL] {path.name} filename digits do not match origin {origin}",
                  file=sys.stderr)
            return 1
        origins.append(origin)
        index.append({
            "origin": origin,
            "file": path.name,
            "samples": n,
            "sha256": _sha_file(path),
            "size_bytes": int(path.stat().st_size),
            "anchor": anchor,
        })
    if len(set(origins)) != len(origins):
        print("[FAIL] duplicate prediction Origins", file=sys.stderr)
        return 1
    if sorted(origins) != origins:
        print("[FAIL] prediction files are not sorted by ascending Origin", file=sys.stderr)
        return 1

    payload = {
        "schema": "GPU_FORECASTING_PREDICTION_RUN_V2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": args.backend,
        "gpu": args.gpu,
        "n_origins": len(index),
        "n_input_origins": len(index),
        "samples_per_origin": int(args.samples_per_origin),
        "sample_budget": int(args.samples_per_origin),
        "coverage": {
            "input_origins": len(index),
            "completed_origins": len(index),
            "coverage_status": "FULL",
            "claims_full_coverage": True,
            "partial_reason": None,
        },
        "imported_existing_predictions": True,
        "source_label": str(args.source_label),
        "demonstration_only": True,
        "sa_solver": None if args.backend != "sa" else {
            "identity": args.solver_identity or "IMPORTED_FROZEN_SA_SAMPLES",
            "backend_name": "IMPORTED_FROZEN_ASSET",
            "sdk_version": None,
            "sdk_origin": None,
            "solver_classification": "IMPORTED_FROZEN_ASSET",
            "calls": 0,
            "samples": len(index) * int(args.samples_per_origin),
            "failures": 0,
            "calls_per_origin": 0,
            "samples_per_call": 0,
            "expected_calls": 0,
            "expected_samples": len(index) * int(args.samples_per_origin),
        },
        "index": index,
        "note": ("External/frozen prediction assets imported into a manifest; "
                 "registers SHA256, coverage and sample budget only and does not "
                 "mean this package re-ran prediction or proves solver provenance."),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "ok": True, "manifest": str(out), "n_origins": len(index),
        "samples_per_origin": int(args.samples_per_origin),
        "manifest_sha256": _sha_file(out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

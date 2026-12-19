"""Check retained MNIST result hashes and published training curves."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ARCHIVED_FILES = (
    "ep-full-cpu/summary.json",
    "ep-full-cpu/device_report.json",
    "ep-full-cuda/summary.json",
    "ep-full-cuda/device_report.json",
    "bp-full-cpu/summary.json",
)
CPU_COLUMNS = ["model", "epoch", "train_error", "val_error"]
CONV_COLUMNS = ["model", "epoch", "train_accuracy", "test_accuracy"]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _expected_curve(reference_dir, columns):
    if columns == CONV_COLUMNS:
        runs = _read_json(reference_dir / "ep-conv-sa/summary.json")["runs"]
        return {
            (run["name"], str(row["epoch"])): (row["train_accuracy"], row["test_accuracy"])
            for run in runs for row in run["history"]
        }
    if columns != CPU_COLUMNS:
        raise ValueError("curve file has unexpected columns")
    expected = {}
    for model, folder in (("CPU EP", "ep-full-cpu"), ("CPU BP", "bp-full-cpu")):
        summary = _read_json(reference_dir / folder / "summary.json")
        for epoch in summary["history"]:
            expected[model, str(epoch["epoch"])] = (
                1 - epoch["train_accuracy"], 1 - epoch["val_accuracy"]
            )
    return expected


def verify_reference_results(reference_dir, curve_path):
    """Validate the five archived files and return the verified curve row count."""
    manifest = _read_json(reference_dir / "provenance.json")["files"]
    if set(manifest) != set(ARCHIVED_FILES):
        raise ValueError("provenance.json does not list the five expected archive files")
    for filename in ARCHIVED_FILES:
        digest = hashlib.sha256((reference_dir / filename).read_bytes()).hexdigest()
        if digest != manifest[filename]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {filename}")

    seen = set()
    with curve_path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        expected = _expected_curve(reference_dir, rows.fieldnames)
        for row in rows:
            key = row["model"], row["epoch"]
            if None in row or key not in expected or key in seen:
                raise ValueError(f"unexpected or duplicate curve row: {key}")
            for column, value in zip(rows.fieldnames[2:], expected[key]):
                if row[column] is None or not math.isclose(
                    float(row[column]), value, rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"{column} differs from the archive for {key}")
            seen.add(key)
    if seen != expected.keys():
        raise ValueError(f"missing curve rows: {sorted(expected.keys() - seen)}")
    return len(seen)


def main():
    """Verify the checked-in results by default, without installing Kaiwu."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=SOURCE / "reference_results")
    parser.add_argument("--curves", type=Path,
                        default=SOURCE.parents[1] / "docs/_static/ep-mnist/training_curves.csv")
    args = parser.parse_args()
    try:
        rows = verify_reference_results(args.reference_dir, args.curves)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Reference check failed: {error}\n")
    print(f"Verified {len(ARCHIVED_FILES)} archive hashes and {rows} curve rows.")


if __name__ == "__main__":
    main()

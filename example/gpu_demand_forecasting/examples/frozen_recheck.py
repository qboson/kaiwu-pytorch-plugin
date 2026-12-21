"""Recompute final baseline tables from frozen per-origin scores.

Run from the software root: ``python examples/frozen_recheck.py``.
Reads only frozen per-origin scores; no raw predictions, resampling or training.
"""
from __future__ import annotations

from pathlib import Path

from gpu_forecasting.evaluation import verify_frozen_tables

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    frozen = ROOT / "results" / "frozen" / "EXP-05"
    out = ROOT / "results" / "generated" / "examples"
    result = verify_frozen_tables(frozen, out)
    if not result["all_pass"]:
        raise SystemExit("Frozen table recomputation failed")
    for check in result["checks"]:
        print(
            check["table"],
            check["status"],
            f"rows={check['n_rows_recomputed']}",
            f"max_abs_diff={check['max_abs_diff']}",
        )
    print("Recomputed tables written to:", out)


if __name__ == "__main__":
    main()

"""Frozen data-entry example: condition, anchor and DDA-H Gray-bit semantics.

Run from the software root::

    python examples/frozen_data_entry.py
    python examples/frozen_data_entry.py --hourly /path/to/hourly.npz
    python examples/frozen_data_entry.py --hourly ... --verify-codec

``hourly.npz`` needs keys ``Y``, ``sg``, ``sc``, ``active``, ``calendar``:
the first four are ``[N,6]`` and calendar is ``[N,5]``.  When omitted, synthetic
data is used to demonstrate the interface only (not a scientific result).

Key contract:
* Train frozen replay retains the historical float32 last-frame standardised
  demand inverse anchor (mean/std inverse, ``expm1``, non-negative clipping);
* Validation/Fit/Assessment/Test use raw ``Y[origin,gpu]`` anchors;
* GPU1 packaged ``train_bits`` are BINARY physical codes; the training entry
  remaps ``train_codes`` to little-endian Gray bits; never use them interchangeably.

No SDK call, formal training or internal research source is used.
"""
from __future__ import annotations

import argparse

import numpy as np

from gpu_forecasting import data


def _synthetic_hourly(n_hours: int = 4417, seed: int = 20261213):
    rng = np.random.default_rng(seed)
    hour = np.arange(n_hours, dtype=np.float64)
    y = 200.0 + 80.0 * np.sin(hour / 24.0)[:, None] + rng.normal(
        0.0, 12.0, (n_hours, 6)
    )
    y = np.maximum(y, 1.0)
    sg = np.maximum(100.0 + rng.normal(0.0, 25.0, (n_hours, 6)), 0.0)
    sc = np.maximum(20.0 + rng.normal(0.0, 5.0, (n_hours, 6)), 0.0)
    active = np.maximum(150.0 + rng.normal(0.0, 20.0, (n_hours, 6)), 0.0)
    calendar = np.column_stack([
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * (hour // 24) / 7.0),
        np.cos(2 * np.pi * (hour // 24) / 7.0),
        ((hour // 24) % 7 < 5).astype(np.float64),
    ])
    return y, sg, sc, active, calendar


def _load_hourly(path: str | None):
    if path is None:
        print("Using synthetic hourly arrays (interface demonstration only, not scientific data)")
        return _synthetic_hourly()
    with np.load(path, allow_pickle=False) as z:
        missing = {"Y", "sg", "sc", "active", "calendar"} - set(z.files)
        if missing:
            raise SystemExit(f"hourly.npz is missing keys: {sorted(missing)}")
        return (
            np.asarray(z["Y"], dtype=np.float64),
            np.asarray(z["sg"], dtype=np.float64),
            np.asarray(z["sc"], dtype=np.float64),
            np.asarray(z["active"], dtype=np.float64),
            np.asarray(z["calendar"], dtype=np.float64),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hourly", help="NPZ with Y/sg/sc/active/calendar")
    parser.add_argument("--gpu", default="A800-P00", choices=data.GPU_ORDER)
    parser.add_argument(
        "--verify-codec", action="store_true",
        help="require Train bits to match packaged frozen codec train_origins/train_codes",
    )
    args = parser.parse_args()

    y, sg, sc, active, calendar = _load_hourly(args.hourly)
    if y.shape[0] <= max(data.TEST_ORIGINS) + data.HORIZONS:
        raise SystemExit("hourly data does not cover the frozen Test target window")

    print("GPU:", args.gpu)
    print("Window/condition dim:", data.frozen_window(args.gpu), data.frozen_condition_dim(args.gpu))
    print("Train bits semantics:", data.frozen_train_bits_semantics(args.gpu))

    preprocessor = data.fit_frozen_condition_preprocessor(
        args.gpu, target_curve=y, submitted_gcu=sg, submitted_count=sc,
        active_gcu=active, calendar=calendar,
    )
    codec = data.load_frozen_codec(args.gpu)

    for split in ("train", "validation", "test"):
        bundle = data.build_frozen_origin_bundle(
            args.gpu, split, target_curve=y, submitted_gcu=sg,
            submitted_count=sc, active_gcu=active, calendar=calendar,
            codec=codec, preprocessor=preprocessor,
            verify_train_bits=bool(args.verify_codec and split == "train"),
        )
        direct = data.build_origin_bundle(
            args.gpu, bundle.origins, bundle.conditions, y, codec=codec,
        )
        changed_anchor = int(np.sum(direct.anchors != bundle.anchors))
        changed_bits = int(np.sum(direct.bits != bundle.bits))
        print(
            f"{split:10s} n={bundle.origins.size:4d} "
            f"anchor_rule={bundle.identity['anchor_rule']} "
            f"direct-anchor-diff={changed_anchor} "
            f"direct-bits-diff={changed_bits}"
        )
        if split == "train":
            print("  train_bits_verified:", bundle.identity["train_bits_verified"])
            print("  train_bits_semantics:", bundle.identity["train_bits_semantics"])

    print(
        "\nNote: the frozen entry keeps the historical float32 inverse path for Train only; "
        "Validation/Test use raw Y[origin,gpu] anchors."
    )


if __name__ == "__main__":
    main()

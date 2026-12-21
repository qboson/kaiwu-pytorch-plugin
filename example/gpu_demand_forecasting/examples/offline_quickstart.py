"""Offline quick start: codec, exact marginal, Exact prediction and Ising identity.

Uses synthetic data and random parameter initialisation only; it does not read
business data, call the SDK or train formal models.  Run from the software root:
``python examples/offline_quickstart.py``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gpu_forecasting.crbm import initialise_crbm
from gpu_forecasting.encoding import construct_ddah, verify_gray_mapping
from gpu_forecasting.forecasting import predict_origin_exact
from gpu_forecasting.metrics import crps_pmf
from gpu_forecasting.samplers.ising import verify_energy_mapping


def main() -> None:
    rng = np.random.default_rng(20261211)

    # 1) Synthetic Train residuals -> DDA-H 4x128 centre table.
    residual = rng.normal(0.0, 60.0, size=(3000, 4))
    residual = np.vstack([residual, np.full((1, 4), -150.0), np.full((1, 4), 150.0)])
    codec = construct_ddah(residual)
    print("codec centres:", codec.centres.shape, "zero centre:", int(codec.centres[0, 64]))

    # 2) Small condition vector and random CRBM; frozen models require assets.
    condition = rng.normal(size=(1, 18 * 2 + 11))
    model = initialise_crbm(condition.shape[1], seed=42)

    # 3) Exact hidden-state enumeration marginal per horizon.
    result = predict_origin_exact(
        model, condition, codec=codec, anchor=50.0, n_samples=128, seed=7
    )
    for h, (atoms, pmf) in enumerate(result["pmf_by_horizon"]):
        y = 52.0 + h
        print(
            f"h{h + 1}: atoms={atoms.size} mass={pmf.sum():.6f} "
            f"CRPS@y={y:.0f} -> {crps_pmf(pmf, atoms, y):.4f}"
        )

    # 4) 37-spin Ising mapping identity: H = E + C.
    check = verify_energy_mapping(
        rng.normal(0.0, 0.1, 28),
        rng.normal(0.0, 0.1, 8),
        rng.normal(0.0, 0.05, (28, 8)),
        n_states=1024,
        seed=3,
    )
    print("ising identity:", check["passed"], "max|H-E-C| =", check["max_abs_H_minus_E_minus_C"])

    # 5) Gray mapping central three-point check.
    gray = verify_gray_mapping()
    print("gray 63/64/65 ->", gray["central_63_64_65"])

    print("\nNote: engineering self-check output only, not frozen scientific results.")
    print("Frozen results directory:", Path("results/frozen").resolve())


if __name__ == "__main__":
    main()

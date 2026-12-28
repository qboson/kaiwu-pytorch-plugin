# -*- coding: utf-8 -*-
"""Collect real SPQC hardware samples for the 课题77 study.

Each task submits an integer (8-bit admissible) Ising matrix to the Kaiwu
cloud SPQC through ``kaiwu.cim.CIMOptimizer`` in optimization mode.  The
returned spin configurations (10 per task) are stored verbatim together with
the *precision-adjusted* Ising matrix that was actually submitted, so that
all downstream analysis refers to the exact Hamiltonian seen by the device.

Run:
    python run_hardware.py [--names hw_n20_glass hw_n32_glass hw_n100_glass]
"""

import argparse
import json
import os
import time
import numpy as np


def build_spin_glass(n, seed, degree=3, field_prob=0.6):
    """Random sparse Ising spin glass as an integer Ising matrix.

    Returns M of shape (n+1, n+1) with M[:n,:n] symmetric couplings in
    {-1, 0, +1}, M[:n, n] = M[n, :n] integer local fields and M[n, n] = 0.
    The kaiwu convention is H(s) = -0.5 * [s,1]^T M [s,1].
    """
    rng = np.random.default_rng(seed)
    M = np.zeros((n + 1, n + 1), dtype=np.float64)
    # sparse random regular-ish graph
    edges = set()
    for i in range(n):
        for _ in range(degree):
            j = int(rng.integers(0, n))
            if j == i:
                continue
            a, b = (i, j) if i < j else (j, i)
            edges.add((a, b))
    for a, b in sorted(edges):
        w = float(rng.choice([-1.0, 1.0]))
        M[a, b] = w
        M[b, a] = w
    for i in range(n):
        if rng.random() < field_prob:
            h = float(rng.choice([-1.0, 1.0]))
            M[i, n] = h
            M[n, i] = h
    return M


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--names",
        nargs="+",
        default=["hw_n20_glass", "hw_n32_glass", "hw_n100_glass"],
    )
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "hardware"))
    args = parser.parse_args()
    specs = {
        "hw_n20_glass": dict(n=20, seed=7701, degree=3),
        "hw_n32_glass": dict(n=32, seed=7702, degree=3),
        "hw_n100_glass": dict(n=100, seed=7703, degree=4),
        "hw_n100_glass_b": dict(n=100, seed=7704, degree=4),
        "hw_n100_glass_c": dict(n=100, seed=7705, degree=4),
        "hw_n64_glass": dict(n=64, seed=7706, degree=4),
    }
    os.makedirs(args.outdir, exist_ok=True)
    import kaiwu as kw
    from kaiwu.cim import CIMOptimizer
    kw.common.CheckpointManager.save_dir = os.path.join(args.outdir, "tmp_cim")
    os.makedirs(kw.common.CheckpointManager.save_dir, exist_ok=True)

    for name in args.names:
        spec = specs[name]
        M = build_spin_glass(**spec)
        M_adj = kw.adjust_ising_matrix_precision(M, 8)
        M_adj = np.asarray(M_adj, dtype=np.float64)
        path = os.path.join(args.outdir, name + ".json")
        if os.path.exists(path):
            print("skip existing", path)
            continue
        t0 = time.time()
        opt = CIMOptimizer(task_name=name, wait=True, interval=5,
                           task_mode="optimization")
        sol = np.asarray(opt.solve(M_adj), dtype=np.float64)
        elapsed = time.time() - t0
        record = {
            "name": name,
            "spec": spec,
            "ising_matrix_adjusted": M_adj.tolist(),
            "solutions": sol.tolist(),
            "elapsed_seconds": elapsed,
            "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record, f)
        print(name, "solutions", sol.shape, "elapsed %.1fs" % elapsed)


if __name__ == "__main__":
    main()

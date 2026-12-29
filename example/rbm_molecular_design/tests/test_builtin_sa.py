"""Regression tests for the built-in Metropolis SA QUBO fallback solver."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_qubo_module(variant: str):
    """Load either the cim_sa or sqa qc_mol_design.optimization.qubo module."""
    pkg_root = str(ROOT / variant)
    saved_path = list(sys.path)
    saved_modules = {
        name: mod
        for name, mod in sys.modules.items()
        if name == "qc_mol_design" or name.startswith("qc_mol_design.")
    }
    for name in saved_modules:
        del sys.modules[name]
    sys.path.insert(0, pkg_root)
    try:
        spec = importlib.util.spec_from_file_location(
            f"_test_qubo_{variant}",
            ROOT / variant / "qc_mol_design" / "optimization" / "qubo.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = saved_path
        for name in list(sys.modules):
            if name == "qc_mol_design" or name.startswith("qc_mol_design."):
                del sys.modules[name]
        sys.modules.update(saved_modules)


class TestBuiltinSAFallback(unittest.TestCase):
    """Verify _solve_builtin_sa runs cleanly without float64 bitwise XOR crashes."""

    def test_builtin_sa_random_start_and_warm_start_both_variants(self):
        # Simple diagonal QUBO with unique minimum x = [1, 0, 1, 0] (energy -6).
        qubo = np.diag([-3.0, 4.0, -3.0, 5.0])
        warm = [{0: 0, 1: 1, 2: 0, 3: 1}]

        for variant in ("cim_sa", "sqa"):
            qubo_mod = _load_qubo_module(variant)
            for initial_states in (None, warm):
                random.seed(7)
                np.random.seed(7)
                solutions = qubo_mod._solve_builtin_sa(
                    qubo,
                    num_reads=5,
                    num_sweeps=200,
                    initial_states=initial_states,
                )
                self.assertEqual(len(solutions), 5)
                energies = []
                for sol in solutions:
                    self.assertEqual(set(sol.keys()), {0, 1, 2, 3})
                    self.assertTrue(all(v in (0, 1) for v in sol.values()))
                    vec = np.array([sol[i] for i in range(4)], dtype=np.float64)
                    energies.append(float(vec @ qubo @ vec))
                # Returned solutions must be sorted best-first and reach the optimum.
                self.assertEqual(energies, sorted(energies))
                self.assertEqual(solutions[0], {0: 1, 1: 0, 2: 1, 3: 0})


if __name__ == "__main__":
    unittest.main()

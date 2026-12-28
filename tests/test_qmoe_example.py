"""Exercise the license-free QMoE comparison through its public CLI."""

import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import pytest


def test_qmoe_example_compare(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "metrics.json"
    proc = subprocess.run(
        [sys.executable, "-B", "example/qmoe/qmoe_routing_example.py", "--sampler", "compare",
         "--device", "cpu", "--epochs", "3", "--out-json", str(output)],
        cwd=root, capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Greedy Top-k" in proc.stdout and "Ising (local)" in proc.stdout
    results = json.loads(output.read_text(encoding="utf-8"))
    assert set(results) == {"greedy", "ising"}
    for result in results.values():
        for split in ("train", "val"):
            loss = result[f"{split}_loss"]
            assert math.isfinite(loss) and loss >= 0
            assert 0 <= result[f"{split}_accuracy"] <= 1
        loads = result["expert_loads"]
        assert len(loads) == 4 and all(isinstance(n, int) and n >= 0 for n in loads)
        assert sum(loads) == 128 * 2
        shares = [n / sum(loads) for n in loads if n]
        entropy = -sum(p * math.log(p) for p in shares) / math.log(len(loads))
        assert result["normalized_routing_entropy"] == pytest.approx(entropy)
        assert result["active_experts_ratio"] == len(shares) / len(loads)
        assert result["load_cv"] == pytest.approx(statistics.pstdev(loads) / statistics.mean(loads))
        assert 0 <= result["solver_time_s"] <= result["wall_time_s"]
    greedy, ising = results["greedy"], results["ising"]
    assert greedy["solver_time_s"] == 0 and ising["solver_time_s"] > 0
    assert ising["load_cv"] <= greedy["load_cv"]

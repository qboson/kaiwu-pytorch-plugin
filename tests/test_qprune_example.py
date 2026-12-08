"""Run the digits compression benchmark through its public CLI on CPU."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


def test_compare_digits(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "digits.json"
    process = subprocess.run(
        [sys.executable, "-B", "example/qprune/qprune_digits_example.py", "--sampler", "compare",
         "--device", "cpu", "--train-epochs", "3", "--finetune-epochs", "2",
         "--out-json", str(output)],
        cwd=root, capture_output=True, text=True, timeout=90, check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["device"] == "cpu"
    assert (report["train_images"], report["test_images"]) == (1437, 360)
    dense = report["dense"]
    assert 0 <= dense["accuracy"] <= 1
    methods = report["methods"]
    assert {key: row["sampler"] for key, row in methods.items()} == {
        "greedy": "greedy", "qprune": "local",
    }
    for row in methods.values():
        width = row["width"]
        assert width == len(set(row["kept_indices"])) == dense["width"] // 2
        assert row["parameters"] == (64 + 1) * width + (width + 1) * 10 < dense["parameters"]
        assert row["flops"] == 2 * (64 + 10) * width < dense["flops"]
        for key in ("width", "parameters", "flops"):
            assert row[f"{key}_reduction_pct"] == pytest.approx(100 * (1 - row[key] / dense[key]))
        for key in ("zero_shot_accuracy", "finetuned_accuracy", "mean_kept_redundancy"):
            assert 0 <= row[key] <= 1
    assert methods["qprune"]["mean_kept_redundancy"] < methods["greedy"]["mean_kept_redundancy"]

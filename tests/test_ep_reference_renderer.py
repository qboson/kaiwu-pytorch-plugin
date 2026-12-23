"""The reference renderer may be run from a non-Agg plotting session."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_preserve_backend_and_reference_records(tmp_path):
    pytest.importorskip("matplotlib")
    root = Path(__file__).resolve().parents[1] / "example/ep_mnist"
    script = root / "plot_reference_results.py"
    run = subprocess.run(
        [sys.executable, "-c", """
import matplotlib
import runpy
import sys
sys.argv = sys.argv[1:]
before = matplotlib.get_backend()
runpy.run_path(sys.argv[0], run_name="__main__")
print(before, matplotlib.get_backend())
""", str(script), "--output-dir", str(tmp_path)],
        env={**os.environ, "MPLBACKEND": "svg"}, check=True, capture_output=True, text=True,
    )
    assert (tmp_path / "training_curves.png").read_bytes().startswith(b"\x89PNG")
    with (tmp_path / "training_curves.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = []
    source = root / "reference_results" / "ep-conv-sa" / "summary.json"
    for series in json.loads(source.read_text(encoding="utf-8"))["runs"]:
        for row in series["history"]:
            expected.append(dict(model=series["name"], epoch=str(row["epoch"]),
                                 train_accuracy=str(row["train_accuracy"]),
                                 test_accuracy=str(row["test_accuracy"])))
    assert rows == expected
    assert run.stdout.strip().lower().splitlines()[-1] == "svg svg"

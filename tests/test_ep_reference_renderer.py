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
    for name, label in (("ep-full-cpu", "CPU EP"), ("bp-full-cpu", "CPU BP")):
        source = root / "reference_results" / name / "summary.json"
        for row in json.loads(source.read_text(encoding="utf-8"))["history"]:
            expected.append(dict(model=label, epoch=str(row["epoch"]),
                                 train_error=str(1 - row["train_accuracy"]),
                                 val_error=str(1 - row["val_accuracy"])))
    assert rows == expected
    assert run.stdout.strip().lower().splitlines()[-1] == "svg svg"

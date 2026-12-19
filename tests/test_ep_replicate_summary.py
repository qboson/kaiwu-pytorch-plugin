"""Report variation over independent comparable EP runs."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "example/ep_mnist/summarize_replicates.py"


def summary(path, **changes):
    data = {
        "seed": 0, "split_seed": 42, "layer_sizes": [784, 128, 10], "conv": False,
        "epochs": 3, "batch_size": 20, "lr": .05, "beta": 2., "input_scale": 2.,
        "sa_iterations": 50, "n_train": 55000, "n_val": 5000, "n_test": 10000,
        "device": "cpu", "validation_only": False,
        "history": [{"epoch": 3, "val_accuracy": .8}], "test_accuracy": .9,
    }
    path.write_text(json.dumps({**data, **changes}), encoding="utf-8")
    return path


def run(*paths):
    return subprocess.run([sys.executable, SCRIPT, *paths], capture_output=True, text=True, check=False)


def test_reports_sample_variation_without_using_the_seed_order(tmp_path):
    first = summary(tmp_path / "first.json", seed=5)
    second = summary(tmp_path / "second.json", seed=1, test_accuracy=.8,
                     stratified_split=False, microbatch_size=40)
    result = run(first, second)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["seeds"] == [1, 5]
    assert report["metrics"]["val_accuracy"] == {"mean": .8, "sample_stddev": 0}
    assert report["metrics"]["test_accuracy"]["mean"] == pytest.approx(.85)
    assert report["metrics"]["test_accuracy"]["sample_stddev"] == pytest.approx(.1 / 2**.5)


@pytest.mark.parametrize(("changes", "message"), [
    ({"seed": 0}, "distinct nonnegative seed"),
    ({"seed": 1, "split_seed": 2}, "differs in split_seed"),
    ({"seed": 1, "optimizer": "adam"}, "differs in optimizer"),
    ({"seed": 1, "crop": True}, "differs in crop"),
    ({"seed": 1, "stratified_split": True}, "differs in stratified_split"),
    ({"seed": 1, "microbatch_size": 4}, "differs in microbatch_size"),
    ({"seed": 1, "history": [{"epoch": 2, "val_accuracy": .8}]}, "missing the final epoch"),
])
def test_rejects_runs_that_cannot_estimate_repeat_variation(tmp_path, changes, message):
    result = run(summary(tmp_path / "first.json"), summary(tmp_path / "second.json", **changes))
    assert result.returncode != 0
    assert message in result.stderr

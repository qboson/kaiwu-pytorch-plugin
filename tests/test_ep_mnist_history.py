"""Offline checks for the single-run MNIST accuracy plot."""

import csv
import json
from pathlib import Path
import runpy
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "example/ep_mnist/plot_training_history.py"


@pytest.fixture(scope="module")
def script():
    pytest.importorskip("matplotlib")
    return runpy.run_path(str(SCRIPT))


@pytest.fixture
def plot(script, monkeypatch, tmp_path):
    """Run the example's CLI with an isolated summary and output directory."""
    def run(summary, filename="summary.json"):
        source = tmp_path / filename
        source.write_text(json.dumps(summary), encoding="utf-8")
        output = tmp_path / "plots"
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(source), "--output-dir", str(output)])
        script["main"]()
        return output

    return run


def test_plot_uses_recorded_epochs_and_both_splits(script):
    rows = [
        {"epoch": 1, "train_accuracy": 0.8, "val_accuracy": 0.7},
        {"epoch": 3, "train_accuracy": 0.9, "val_accuracy": 0.65},
    ]
    axis = script["plot_history"](rows).axes[0]
    train, validation = axis.lines
    assert list(train.get_xdata()) == list(validation.get_xdata()) == [1, 3]
    assert train.get_label() == "Training"
    assert list(train.get_ydata()) == [0.8, 0.9]
    assert validation.get_label() == "Validation"
    assert list(validation.get_ydata()) == [0.7, 0.65]


@pytest.mark.parametrize("conv", [False, True])
def test_export_completed_epochs_only(plot, conv):
    history = [{"epoch": 1, "train_accuracy": 0.75, "val_accuracy": 0.625, "train_seconds": 20}]
    summary = {"conv": conv, "epochs": 3, "history": history, "validation_only": not conv}
    if conv:
        history.append({"epoch": 3, "train_accuracy": 1.0, "val_accuracy": 0.875})
        summary["test_accuracy"] = 0.5
    output = plot(summary, "summary_conv.json" if conv else "summary.json")
    assert (output / "training_history.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with (output / "training_history.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["epoch", "train_accuracy", "val_accuracy"]
        expected = [{key: str(row[key]) for key in reader.fieldnames} for row in history]
        assert list(reader) == expected


@pytest.mark.parametrize("history, message", [
    ([], "non-empty history"),
    ([{"epoch": 1, "train_accuracy": 0.8}], "val_accuracy"),
    ([{"epoch": 1, "train_accuracy": float("nan"), "val_accuracy": 0.5}], "train_accuracy"),
    ([{"epoch": 1, "train_accuracy": 0.8, "val_accuracy": 1.5}], "val_accuracy"),
    ([{"epoch": 1, "train_accuracy": 0.8, "val_accuracy": 0.6}] * 2, "increasing epoch"),
])
def test_invalid_history_creates_no_output(plot, tmp_path, capsys, history, message):
    with pytest.raises(SystemExit) as exc:
        plot({"history": history})
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "plots").exists()

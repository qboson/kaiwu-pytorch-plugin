"""Exercise held-out anomaly evaluation using small labelled score files."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def report():
    pytest.importorskip("sklearn", exc_type=ImportError)
    path = Path(__file__).resolve().parents[1] / "example/qvae_anomaly/score_report.py"
    spec = importlib.util.spec_from_file_location("qvae_anomaly_score_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path, rows):
    path.write_text("score,label\n" + "\n".join(rows), encoding="utf-8")
    return path


def test_f1_threshold_uses_only_calibration_scores(report, tmp_path):
    calibration = _write(tmp_path / "cal.csv", ["0.1,0", "0.2,0", "0.6,1", "0.8,1"])
    test = _write(tmp_path / "test.csv", ["0.2,0", "0.7,0", "0.5,1", "0.9,1"])

    result = report.evaluate_scores(calibration, test)

    assert result["threshold"] == 0.6
    assert result["test_f1"] == 0.5
    assert result["test_roc_auc"] == 0.75
    assert result["test_confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


def test_threshold_tie_chooses_higher_cutoff(report, tmp_path):
    calibration = _write(tmp_path / "cal.csv", ["0.9,1", "0.8,0", "0.7,0", "0.6,1", "0.1,0"])
    test = _write(tmp_path / "test.csv", ["0.1,0", "0.6,1"])

    assert report.evaluate_scores(calibration, test)["threshold"] == 0.9


def test_rejects_using_test_file_for_calibration(report, tmp_path):
    scores = _write(tmp_path / "test.csv", ["0.2,0", "0.9,1"])
    with pytest.raises(ValueError, match="separate files"):
        report.evaluate_scores(scores, scores)


@pytest.mark.parametrize("rows,error", [
    (["NaN,0", "1,1"], "finite score"),
    (["0,0", "1,2"], "label 0 or 1"),
    (["0,0", "1,0"], "both normal"),
])
def test_rejects_invalid_scores(report, tmp_path, rows, error):
    calibration = _write(tmp_path / "cal.csv", ["0,0", "1,1"])
    test = _write(tmp_path / "test.csv", rows)
    with pytest.raises(ValueError, match=error):
        report.evaluate_scores(calibration, test)

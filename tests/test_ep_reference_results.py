"""Verify the published artifact and detect archive or curve changes."""

from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "example/ep_mnist"
CURVES = ROOT / "docs/_static/ep-mnist/training_curves.csv"


def verify(*args):
    return subprocess.run([sys.executable, EXAMPLE / "verify_reference_results.py", *args],
                          capture_output=True, text=True, check=False)


def test_committed_reference_data_passes():
    result = verify()
    assert result.returncode == 0, result.stderr
    assert "5 archive hashes and 42 curve rows" in result.stdout


def test_changed_summary_fails_hash_check(tmp_path):
    archive = shutil.copytree(EXAMPLE / "reference_results", tmp_path / "archive")
    summary = archive / "ep-full-cpu/summary.json"
    summary.write_bytes(summary.read_bytes() + b" ")
    result = verify("--reference-dir", archive)
    assert result.returncode == 1
    assert "SHA-256 mismatch for ep-full-cpu/summary.json" in result.stderr


def test_changed_error_fails_curve_check(tmp_path):
    curves = tmp_path / "curve.csv"
    rows = CURVES.read_text(encoding="utf-8").splitlines()
    model, epoch, _, accuracy = rows[1].split(",")
    rows[1] = ",".join((model, epoch, "0.01", accuracy))
    curves.write_text("\n".join(rows), encoding="utf-8")
    result = verify("--curves", curves)
    assert result.returncode == 1
    assert "train_accuracy differs" in result.stderr

"""Offline integration check for the frequency-group selection example."""

from pathlib import Path
import runpy


def test_recovers_frequency_groups_on_unseen_times():
    path = Path(__file__).resolve().parents[1] / "example/feature_selection/harmonic_groups.py"
    selected, error = runpy.run_path(str(path))["run_example"]()
    assert selected == [2, 5]
    assert error < 1e-10

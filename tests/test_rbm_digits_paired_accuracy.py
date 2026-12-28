"""Paired comparisons use disagreements on the same original images."""

from pathlib import Path

import numpy as np
import pytest


def test_exact_paired_test(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example/rbm_digits"))
    from paired_evaluation import paired_accuracy

    truth = np.array(["A", "B"] * 4)
    baseline = truth.copy()
    baseline[:6] = np.where(truth[:6] == "A", "B", "A")
    report = paired_accuracy(truth, truth, baseline)
    assert report == {"test_rows": 8, "rbm_only_correct": 6, "baseline_only_correct": 0,
                      "accuracy_difference": .75, "mcnemar_exact_p": .03125}
    assert paired_accuracy(truth, baseline, baseline)["mcnemar_exact_p"] == 1
    with pytest.raises(ValueError, match="paired"):
        paired_accuracy(truth, truth[:, None], baseline)

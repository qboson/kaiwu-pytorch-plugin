"""Matched-pair accuracy comparison for classifiers evaluated on the same images."""

import numpy as np
from scipy.stats import binomtest


def paired_accuracy(y_true, rbm_predictions, baseline_predictions):
    """Compare correct/incorrect outcomes using the exact two-sided McNemar test."""
    truth = np.asarray(y_true)
    rbm = np.asarray(rbm_predictions)
    baseline = np.asarray(baseline_predictions)
    if truth.ndim != 1 or not truth.size or rbm.shape != truth.shape or baseline.shape != truth.shape:
        raise ValueError("Expected equally sized nonempty vectors of paired labels")
    rbm_correct = rbm == truth
    baseline_correct = baseline == truth
    rbm_only = int(np.count_nonzero(rbm_correct & ~baseline_correct))
    baseline_only = int(np.count_nonzero(baseline_correct & ~rbm_correct))
    discordant = rbm_only + baseline_only
    p_value = binomtest(rbm_only, discordant).pvalue if discordant else 1.0
    return {
        "test_rows": truth.size,
        "rbm_only_correct": rbm_only,
        "baseline_only_correct": baseline_only,
        "accuracy_difference": (rbm_only - baseline_only) / truth.size,
        "mcnemar_exact_p": p_value,
    }

"""Summarize held-out multiclass prediction probabilities."""

import numpy as np


def calibration_report(labels, probabilities, classes, n_bins=10):
    """Compute multiclass Brier score and equal-width top-label calibration."""
    scores = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels)
    classes = np.asarray(classes)
    if scores.shape != (len(labels), len(classes)) or len(labels) == 0:
        raise ValueError("Expected one probability row per label and one column per class")
    if (not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
            or not np.allclose(scores.sum(axis=1), 1, atol=1e-6)):
        raise ValueError("Expected normalized class probabilities")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")

    top = scores.argmax(axis=1)
    confidence = scores[np.arange(len(labels)), top]
    correct = classes[top] == labels
    # A held-out class absent from training has zero predicted probability.
    truth = labels[:, None] == classes
    brier = (scores ** 2).sum(axis=1) + 1 - 2 * (scores * truth).sum(axis=1)
    bin_ids = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    bins = []
    ece = 0.0
    for index in range(n_bins):
        mask = bin_ids == index
        if mask.any():
            accuracy = float(correct[mask].mean())
            avg_confidence = float(confidence[mask].mean())
            ece += mask.mean() * abs(accuracy - avg_confidence)
            bins.append({"index": index, "count": int(mask.sum()),
                         "accuracy": accuracy, "confidence": avg_confidence})
    return {"accuracy": float(correct.mean()), "brier_score": float(brier.mean()),
            "expected_calibration_error": float(ece), "n_bins": n_bins, "bins": bins}

"""Calibrate an anomaly threshold and report its performance on held-out scores."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _read_scores(path):
    scores, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(reader.fieldnames.count(key) != 1
                                        for key in ("score", "label")):
            raise ValueError(f"{path}: expected one 'score' and one 'label' column")
        for row in reader:
            try:
                score = float(row["score"])
                label = row["label"].strip()
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid score or label") from error
            if not math.isfinite(score) or label not in ("0", "1"):
                raise ValueError(f"{path}:{reader.line_num}: expected finite score and label 0 or 1")
            scores.append(score)
            labels.append(int(label))
    if set(labels) != {0, 1}:
        raise ValueError(f"{path}: expected both normal (0) and anomalous (1) examples")
    return np.asarray(scores), np.asarray(labels)


def _calibrate(scores, labels):
    """Choose the largest threshold among those with the best calibration F1."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The last precision/recall pair represents no predictions and has no threshold.
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate_scores(calibration_path, test_path):
    """Evaluate fixed predictions on the test file, with higher scores anomalous."""
    calibration_path, test_path = Path(calibration_path), Path(test_path)
    if calibration_path.samefile(test_path):
        raise ValueError("calibration and test scores must come from separate files")
    calibration_scores, calibration_labels = _read_scores(calibration_path)
    test_scores, test_labels = _read_scores(test_path)
    threshold = _calibrate(calibration_scores, calibration_labels)
    predictions = test_scores >= threshold
    tn, fp, fn, tp = confusion_matrix(test_labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "calibration_examples": len(calibration_labels),
        "test_examples": len(test_labels),
        "test_precision": float(precision_score(test_labels, predictions, zero_division=0)),
        "test_recall": float(recall_score(test_labels, predictions, zero_division=0)),
        "test_f1": float(f1_score(test_labels, predictions, zero_division=0)),
        "test_average_precision": float(average_precision_score(test_labels, test_scores)),
        "test_roc_auc": float(roc_auc_score(test_labels, test_scores)),
        "test_confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    """Read score CSVs and print the resulting JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = evaluate_scores(args.calibration, args.test)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

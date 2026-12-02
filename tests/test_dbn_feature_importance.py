"""Verify per-feature importance on fitted classifiers in the DBN example."""

from pathlib import Path
import runpy

import numpy as np
import pytest


@pytest.fixture
def estimator(monkeypatch):
    """Load the notebook's estimator without running the DBN pretrainer."""
    pytest.importorskip("sklearn")
    pytest.importorskip("seaborn")
    example = Path(__file__).resolve().parents[1] / "example/dbn_digits"
    monkeypatch.syspath_prepend(str(example))
    implementation = runpy.run_path(str(example / "supervised_dbn_digits.py"))
    return implementation["SupervisedDBNClassification"](fine_tuning=False)


@pytest.mark.parametrize("class_count", [2, 3])
def test_feature_importance_uses_each_fitted_class(estimator, class_count):
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression

    features, labels = make_classification(
        n_samples=60, n_features=8, n_informative=5,
        n_classes=class_count, random_state=27,
    )
    estimator.classifier = LogisticRegression().fit(features, labels)
    magnitudes = np.abs(estimator.classifier.coef_)
    expected = magnitudes.mean(axis=0)

    result = estimator.get_feature_importance()

    assert result.shape == (features.shape[1],)
    np.testing.assert_allclose(result, expected)


def test_feature_importance_is_unavailable_without_coefficients(estimator):
    assert estimator.get_feature_importance() is None

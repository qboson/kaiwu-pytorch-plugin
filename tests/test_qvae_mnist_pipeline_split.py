"""Test the QVAE example's real train/validation split without a solver."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def pipeline(monkeypatch):
    """Stub model training while importing the actual split implementation."""
    pytest.importorskip("sklearn")
    trainer = Mock()
    trainer.return_value.train.return_value = (object(), None, None)
    monkeypatch.setitem(sys.modules, "model", SimpleNamespace(Config=object))
    monkeypatch.setitem(sys.modules, "trainer", SimpleNamespace(Trainer=trainer))
    monkeypatch.setitem(sys.modules, "downstream", SimpleNamespace(MLPClassifier=object))
    path = (
        Path(__file__).resolve().parents[1]
        / "example/qvae_mnist/downstream/pipeline.py"
    )
    loader = importlib.util.spec_from_file_location("mnist_split_example", path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    config = SimpleNamespace(run_tsne=False, compute_energy=False)
    return module.PipelineTransformer(config), trainer


@pytest.mark.parametrize("labels", [
    np.array([0] * 10 + [1] * 10 + [2] * 9 + [3]),
    np.repeat(np.arange(6), 2),
])
def test_small_subsets_use_a_repeatable_fallback(pipeline, labels):
    from sklearn.model_selection import train_test_split

    transformer, trainer = pipeline
    features = np.arange(len(labels) * 3).reshape(len(labels), 3)
    expected = train_test_split(features, labels, test_size=0.2, random_state=42)

    with pytest.warns(RuntimeWarning, match="unstratified"):
        assert transformer.fit(features, labels) is transformer

    train = trainer.call_args.kwargs["custom_train_data"]
    valid = trainer.call_args.kwargs["custom_test_data"]
    for observed, reference in zip((train[0], valid[0], train[1], valid[1]), expected):
        np.testing.assert_array_equal(observed, reference)
    trainer.return_value.train.assert_called_once()


def test_balanced_subsets_keep_the_original_stratified_split(pipeline):
    from sklearn.model_selection import train_test_split

    transformer, trainer = pipeline
    labels = np.repeat(np.arange(3), 10)
    features = np.arange(len(labels) * 3).reshape(len(labels), 3)
    expected = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    transformer.fit(features, labels)

    train = trainer.call_args.kwargs["custom_train_data"]
    valid = trainer.call_args.kwargs["custom_test_data"]
    for observed, reference in zip((train[0], valid[0], train[1], valid[1]), expected):
        np.testing.assert_array_equal(observed, reference)


def test_waits_to_create_trainer_until_split_is_possible(pipeline):
    transformer, trainer = pipeline

    with pytest.raises(ValueError, match="at least two samples"):
        transformer.fit(np.zeros((1, 3)), np.array([0]))

    trainer.assert_not_called()

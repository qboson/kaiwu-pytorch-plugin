"""Check DBN fine-tuning with a caller-owned CPU autocast scope."""

from importlib import import_module
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch

pytest.importorskip("sklearn")
pytest.importorskip("seaborn")


@pytest.fixture(name="classifier")
def load_classifier(monkeypatch):
    """Use a CPU RBM with known weights instead of invoking a solver."""
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/supervised_dbn_digits.py"
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def initialize_identity(_trainer, dbn, _data):
        with torch.no_grad():
            dbn.get_rbm_layer(0).quadratic_coef.copy_(torch.eye(2))
        return dbn.mark_as_trained()

    monkeypatch.setattr(import_module("dbn_trainer").DBNTrainer, "train", initialize_identity)
    return run_path(str(path))["SupervisedDBNClassification"]


INPUTS = np.eye(2, dtype=np.float32).repeat(2, axis=0)
LABELS = np.array([0, 0, 1, 1])


def fit_classifier(classifier):
    """Repeat the same four optimizer steps with the same initial parameters."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1)
        model = classifier(
            hidden_layers_structure=[2], fine_tuning=True, activation_function="relu",
            batch_size=2, n_iter_backprop=2, learning_rate=0.5, verbose=False
        )
        model.pre_train(INPUTS)
        return model.fit(INPUTS, LABELS, pre_train=False)


def test_fine_tuning_uses_updated_weights(classifier):
    """Cache lifetime must not affect any fitted parameter or prediction."""
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        reference = fit_classifier(classifier)
        assert not torch.is_autocast_cache_enabled()
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        actual = fit_classifier(classifier)
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == torch.bfloat16
        assert torch.is_autocast_cache_enabled()
    torch.testing.assert_close(
        actual.fine_tune_network.state_dict(), reference.fine_tune_network.state_dict()
    )
    np.testing.assert_allclose(actual.predict_proba(INPUTS), reference.predict_proba(INPUTS))


@pytest.mark.parametrize("enabled", [True, False])
def test_fine_tuned_probabilities(classifier, enabled):
    """Compare the public NumPy output with the same network's FP32 softmax."""
    model = fit_classifier(classifier)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
        logits = model.fine_tune_network.eval()(torch.from_numpy(INPUTS))
        probabilities = model.predict_proba(INPUTS)
        predictions = model.predict(INPUTS)
    assert probabilities.dtype == np.float32
    np.testing.assert_allclose(probabilities, logits.float().softmax(1).numpy(), atol=1e-6)
    np.testing.assert_allclose(probabilities.sum(1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(predictions, model.classes_[probabilities.argmax(1)])


def test_failed_step_restores_caller_autocast(monkeypatch, classifier):
    """A failed training run must not leave the caller's cache disabled."""
    def fail_step(_optimizer):
        raise RuntimeError("optimizer failed")

    monkeypatch.setattr(torch.optim.SGD, "step", fail_step)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        with pytest.raises(RuntimeError, match="optimizer failed"):
            fit_classifier(classifier)
        assert torch.is_autocast_enabled("cpu")
        assert torch.is_autocast_cache_enabled()

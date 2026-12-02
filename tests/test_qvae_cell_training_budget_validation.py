"""Regression tests for invalid QVAE-cell training budgets."""

# pylint: disable=import-outside-toplevel,redefined-outer-name

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("kaiwu")


@pytest.fixture(scope="module")
def trainer_class():
    """Load the real example Trainer through the project's namespace layout."""
    root = Path(__file__).resolve().parents[1]
    src_root = root / "src"
    example_root = root / "example/qvae_cell"
    sys.path.insert(0, str(src_root))
    sys.path.insert(0, str(example_root))
    import kaiwu

    kaiwu_src_path = str(src_root / "kaiwu")
    if kaiwu_src_path not in kaiwu.__path__:
        kaiwu.__path__ = [kaiwu_src_path, *kaiwu.__path__]
    spec = importlib.util.spec_from_file_location(
        "qvae_cell_budget_trainer", example_root / "trainer.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Trainer


def _args(**overrides):
    values = {
        "val_percentage": 0.2,
        "batch_size": 8,
        "epochs": 2,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("val_percentage", 0, "val_percentage"),
        ("val_percentage", 1, "val_percentage"),
        ("val_percentage", -0.1, "val_percentage"),
        ("val_percentage", 1.1, "val_percentage"),
        ("batch_size", 0, "batch_size"),
        ("batch_size", -1, "batch_size"),
        ("epochs", 0, "epochs"),
        ("epochs", -1, "epochs"),
    ],
)
def test_trainer_rejects_budgets_that_cannot_train(trainer_class, field, value, message):
    """Reject invalid budgets at construction with the parameter named."""
    with pytest.raises(ValueError, match=message):
        trainer_class(_args(**{field: value}), "cpu")


def test_trainer_accepts_a_valid_budget(trainer_class):
    """Normal train/validation budgets still construct a Trainer."""
    trainer_class(_args(), "cpu")


def test_trainer_accepts_narrow_sampler_only_args(trainer_class):
    """Sampler-only callers without the training fields remain supported."""
    trainer_class(SimpleNamespace(sampler_type="sa"), "cpu")

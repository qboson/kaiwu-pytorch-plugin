"""Validate --output-penalty in the EP MNIST CLI before creating output directories."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import pytest


def _load_entry(monkeypatch):
    """Load train_mnist without requiring torchvision to be installed."""
    if "torchvision" not in sys.modules:
        try:
            import torchvision  # noqa: F401
        except ImportError:
            tv = ModuleType("torchvision")
            tv_datasets = ModuleType("torchvision.datasets")
            tv_datasets.MNIST = object
            tv.datasets = tv_datasets
            monkeypatch.setitem(sys.modules, "torchvision", tv)
            monkeypatch.setitem(sys.modules, "torchvision.datasets", tv_datasets)

    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_mnist_output_penalty_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("value", ["-0.5", "-1e-6", "nan", "inf", "-inf"])
def test_invalid_output_penalty_creates_no_output(monkeypatch, tmp_path, value):
    """Reject negative or non-finite --output-penalty before creating output_dir."""
    entry = _load_entry(monkeypatch)
    monkeypatch.setattr(
        entry,
        "_train",
        lambda *_a, **_kw: pytest.fail("_train must not run for invalid --output-penalty"),
    )
    output = tmp_path / "invalid_penalty"
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_mnist", "--output-dir", str(output), "--output-penalty", value],
    )
    with pytest.raises(SystemExit) as exc_info:
        entry.main()
    assert exc_info.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("value,expected", [("0", 0.0), ("0.0", 0.0), ("1.5", 1.5)])
def test_valid_output_penalty_is_accepted_by_parser(monkeypatch, value, expected):
    """Accept finite nonnegative --output-penalty values."""
    entry = _load_entry(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["train_mnist", "--output-penalty", value])
    args = entry._parse_args()
    assert args.output_penalty == expected

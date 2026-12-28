"""Regression tests for the DPLM training epoch budget."""

from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(name="workflow", scope="module")
def load_training_workflow():
    """Import the actual workflow without the optional protein model dependencies."""
    example = Path(__file__).resolve().parents[1] / "example" / "qdiffusion"
    builder = SimpleNamespace(build_qdiffusion=None, build_dplm_qdiffusion=None)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(example))
        patch.setenv("BYPROT_EAGER_IMPORTS", "0")
        patch.setitem(sys.modules, "dplm.utils.dplm_builder", builder)
        loaded = set(sys.modules)
        try:
            yield import_module("dplm.workflows.train")
        finally:
            for name in sys.modules.keys() - loaded:
                if name == "dplm" or name.startswith("dplm."):
                    sys.modules.pop(name)


@pytest.mark.parametrize("epochs", [0, -1])
def test_nonpositive_epochs_rejected_at_construction(workflow, epochs):
    """Fail before any dataset, checkpoint or device setup."""
    with pytest.raises(ValueError, match="epochs"):
        workflow.TrainConfig(epochs=epochs)


@pytest.mark.parametrize("epochs", [1, 25])
def test_positive_epochs_preserved(workflow, epochs):
    """A short run may finish before early stopping becomes eligible."""
    assert workflow.TrainConfig(epochs=epochs).epochs == epochs


def test_default_training_budget(workflow):
    """The default workflow keeps its original training schedule."""
    assert workflow.build_default_workflow_config().train.epochs == 20


def test_one_epoch_writes_final_checkpoint(workflow, monkeypatch, tmp_path):
    """Exercise the minimum budget with real training, history and checkpoint I/O."""
    config = workflow.build_default_workflow_config()
    config.train = workflow.TrainConfig(epochs=1, require_cuda=False)
    model = torch.nn.Linear(1, 1)
    model.energy_model = SimpleNamespace(
        encoder=SimpleNamespace(backbone=torch.nn.Identity()),
        feature_projector=torch.nn.Identity(),
        energy_bm=torch.nn.Identity(),
    )
    model.device = "cpu"
    model.tokenizer = lambda *args, **kwargs: {"input_ids": torch.ones(1, 1)}
    model.objective = lambda batch: {"energy_objective": model(batch["targets"]).square()}
    monkeypatch.setattr(workflow, "build_generator_from_config", lambda *args, **kwargs: model)

    records = [("sample", "A" * 50)]
    history, best_path = workflow.train_and_checkpoint(
        config, "cpu", tmp_path, records, records
    )

    assert [row["epoch"] for row in history] == [1]
    assert best_path == tmp_path / "checkpoints" / "best_epoch_1.pt"
    checkpoint = torch.load(tmp_path / "checkpoints" / "final_epoch_1.pt", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert checkpoint["metric"] == history[0]["val_energy_objective_mean"]

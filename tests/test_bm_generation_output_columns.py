"""Regression tests for the bm_generation NCL output masking."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


TRAINER_PATH = (
    Path(__file__).resolve().parents[1] / "example" / "bm_generation" / "trainer.py"
)


class _FakeBoltzmannMachine:
    def __init__(self, num_nodes):
        self.device = torch.device("cpu")

    def share_memory(self):
        pass


def _load_trainer():
    fake_kaiwu = types.ModuleType("kaiwu")
    fake_kaiwu.common = SimpleNamespace(set_log_level=lambda *args: None)
    fake_torch_plugin = types.ModuleType("kaiwu.torch_plugin")
    fake_torch_plugin.BoltzmannMachine = _FakeBoltzmannMachine
    fake_kaiwu.torch_plugin = fake_torch_plugin
    fake_matplotlib = types.ModuleType("matplotlib")
    fake_pyplot = types.ModuleType("matplotlib.pyplot")
    fake_matplotlib.pyplot = fake_pyplot
    fake_modules = {
        "kaiwu": fake_kaiwu,
        "kaiwu.torch_plugin": fake_torch_plugin,
        "matplotlib": fake_matplotlib,
        "matplotlib.pyplot": fake_pyplot,
    }
    spec = importlib.util.spec_from_file_location("bm_generation_trainer", TRAINER_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fake_modules):
        spec.loader.exec_module(module)
    return module


class _RecordingBM:
    def __init__(self):
        self.device = torch.device("cpu")
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.calls = []

    def parameters(self):
        return [self.weight]

    def sample(self, sampler):
        return torch.zeros((2, 4))

    def objective(self, s_positive, s_negative):
        self.calls.append((s_positive.detach().clone(), s_negative.detach().clone()))
        return (s_positive.sum() + s_negative.sum()) * self.weight


class _StaticPool:
    def __init__(self, result):
        self.result = result

    def map(self, func, iterable):
        return self.result

    def close(self):
        pass

    def join(self):
        pass


@pytest.mark.parametrize(
    ("num_output", "expected_v", "expected_vi"),
    [
        (1, [[1.0, 0.0, 3.0, 4.0]], [[5.0, 0.0, 7.0, 8.0]]),
        (2, [[0.0, 0.0, 3.0, 4.0]], [[0.0, 0.0, 7.0, 8.0]]),
    ],
)
def test_ncl_masks_only_visible_output_columns(
    monkeypatch, num_output, expected_v, expected_vi
):
    trainer_mod = _load_trainer()
    trainer = trainer_mod.Trainer.__new__(trainer_mod.Trainer)
    trainer.data = [torch.ones(1, 2)]
    trainer.saver = SimpleNamespace(save_info=MagicMock(), output_loss=MagicMock())
    trainer.worker = object()
    trainer.num_visible = 2
    trainer.num_hidden = 2
    trainer.num_output = num_output
    trainer.cost_param = {"alpha": 0.5, "beta": 0.5}
    trainer.learning_parameters = {
        "learning_rate": 0.001,
        "weight_decay_rate": 0.0,
        "momentum_rate": 0.0,
    }
    bm = _RecordingBM()
    trainer.bm_net = bm
    trainer.bm_net_cpu = bm
    pool = _StaticPool(
        [
            (
                torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
                torch.tensor([[5.0, 6.0, 7.0, 8.0]]),
            )
        ]
    )
    monkeypatch.setattr(
        trainer_mod, "mp", SimpleNamespace(Pool=lambda processes=1: pool)
    )

    trainer.train(max_steps=1, save_path="unused", num_processes=1)

    assert len(bm.calls) == 2
    ncl_v, ncl_vi = bm.calls[-1]
    assert torch.equal(ncl_v, torch.tensor(expected_v))
    assert torch.equal(ncl_vi, torch.tensor(expected_vi))


def test_rejects_num_output_larger_than_visible():
    trainer_mod = _load_trainer()

    with pytest.raises(ValueError, match="num_output"):
        trainer_mod.Trainer(
            data=[], saver=MagicMock(), worker=object(),
            num_visible=2, num_hidden=2, num_output=3,
        )


@pytest.mark.parametrize(("num_output", "conditioned_width"), [(0, 2), (1, 1)])
def test_worker_conditions_on_visible_chunk_without_output(num_output, conditioned_width):
    trainer_mod = _load_trainer()

    class _CaptureBM:
        def __init__(self):
            self.shapes = []

        def condition_sample(self, sampler, visible):
            self.shapes.append(tuple(visible.shape))
            return torch.zeros((visible.shape[0], 4))

    bm = _CaptureBM()
    chunk = torch.tensor([[1.0, 0.0]])
    trainer_mod.process_solve_graph_worker((bm, object(), chunk, num_output))

    assert bm.shapes == [(1, 2), (1, conditioned_width)]

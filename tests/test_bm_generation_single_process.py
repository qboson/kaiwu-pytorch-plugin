"""Regression tests for the BM-generation single-process path."""

# pylint: disable=import-outside-toplevel,redefined-outer-name

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("kaiwu")
pytest.importorskip("matplotlib")


@pytest.fixture(scope="module")
def trainer_module():
    """Load the real BM-generation Trainer through the local plugin source."""
    root = Path(__file__).resolve().parents[1]
    src_root = root / "src"
    sys.path.insert(0, str(src_root))
    import kaiwu

    kaiwu_src_path = str(src_root / "kaiwu")
    if kaiwu_src_path not in kaiwu.__path__:
        kaiwu.__path__ = [kaiwu_src_path, *kaiwu.__path__]
    path = root / "example/bm_generation/trainer.py"
    spec = importlib.util.spec_from_file_location("bm_generation_single_process", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Saver:
    """Record loss output without writing artifacts."""

    def __init__(self):
        self.losses = []

    def save_info(self, *_args):
        """Accept checkpoint metadata without touching the filesystem."""

    def output_loss(self, *values):
        """Record one training-step loss tuple."""
        self.losses.append(values)


class _InlinePool:
    """Run mapped worker functions inline while retaining Pool lifecycle calls."""

    def __init__(self, processes):
        self.processes = processes
        self.map_calls = 0
        self.closed = False
        self.joined = False

    def map(self, function, items):
        """Execute each submitted worker payload and record the map call."""
        self.map_calls += 1
        return [function(item) for item in items]

    def close(self):
        """Record that the trainer closed the pool."""
        self.closed = True

    def join(self):
        """Record that the trainer joined the pool."""
        self.joined = True


def test_single_process_training_skips_pool_and_shared_memory(
    trainer_module, monkeypatch, tmp_path
):
    """The default path samples inline and leaves process-global state untouched."""
    data = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    saver = _Saver()
    trainer = trainer_module.Trainer([data], saver, worker=object(), num_visible=2,
                                     num_hidden=1, num_output=1)
    trainer.set_learning_parameters(learning_rate=0.01, weight_decay_rate=0.0,
                                    momentum_rate=0.0)
    trainer.bm_net.sample = lambda _worker: torch.zeros((2, 3))

    def condition_sample(_worker, visible):
        hidden = torch.zeros((visible.shape[0], trainer.bm_net.num_nodes - visible.shape[1]))
        return torch.cat((visible, hidden), dim=1)

    trainer.bm_net.condition_sample = condition_sample
    monkeypatch.setattr(
        trainer_module.mp, "Pool", lambda **_kwargs: pytest.fail("Pool must not be created")
    )
    monkeypatch.setattr(
        torch.nn.Module, "share_memory", lambda _self: pytest.fail("Model must not be shared")
    )
    monkeypatch.setattr(
        torch.Tensor, "share_memory_", lambda _self: pytest.fail("Batch must not be shared")
    )
    monkeypatch.setattr(
        trainer_module.kw.common,
        "set_log_level",
        lambda *_args: pytest.fail("Single-process path must not change global logging"),
    )

    trainer.train(max_steps=1, save_path=str(tmp_path / "model.pt"), num_processes=1)

    assert len(saver.losses) == 1


def test_multi_process_training_keeps_shared_pool_path(trainer_module, monkeypatch, tmp_path):
    """Explicit parallel sampling still shares data and uses worker logging."""
    data = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    saver = _Saver()
    trainer = trainer_module.Trainer(
        [data], saver, worker=object(), num_visible=2, num_hidden=1, num_output=1
    )
    trainer.set_learning_parameters(learning_rate=0.01, weight_decay_rate=0.0,
                                    momentum_rate=0.0)
    trainer.bm_net.sample = lambda _worker: torch.zeros((2, 3))

    def condition_sample(_worker, visible):
        hidden = torch.zeros(
            (visible.shape[0], trainer.bm_net.num_nodes - visible.shape[1])
        )
        return torch.cat((visible, hidden), dim=1)

    trainer.bm_net.condition_sample = condition_sample
    pool = _InlinePool(processes=2)
    log_levels = []

    def create_pool(**_kwargs):
        return pool

    def record_log_level(level):
        log_levels.append(level)

    monkeypatch.setattr(trainer_module.mp, "Pool", create_pool)
    monkeypatch.setattr(
        trainer_module.kw.common, "set_log_level", record_log_level
    )

    trainer.train(max_steps=1, save_path=str(tmp_path / "model.pt"), num_processes=2)

    assert pool.processes == 2
    assert pool.map_calls == 1
    assert pool.closed and pool.joined
    assert log_levels == ["ERROR", "ERROR"]
    assert len(saver.losses) == 1

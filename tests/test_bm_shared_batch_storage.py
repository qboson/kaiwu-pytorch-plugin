"""Worker staging must not turn a complete caller-owned dataset into shared memory."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch


def test_workers_share_only_a_copy_of_the_current_rows(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "example/bm_generation/trainer.py"
    spec = importlib.util.spec_from_file_location("bm_trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = np.arange(400, dtype=np.float32).reshape(100, 4) % 2
    source = torch.from_numpy(data)
    batch = source[10:16:2, 1:3]
    expected = batch.clone()
    trainer = module.Trainer([batch], Mock(), None, 2, 1, 1)
    pool = Mock()
    chunks = []

    def run_workers(_fn, args):
        chunks.extend(item[2] for item in args)
        return [(torch.ones(len(x), 3), torch.zeros(len(x), 3)) for x in chunks]

    pool.map.side_effect = run_workers
    monkeypatch.setattr(module.mp, "Pool", lambda **kwargs: pool)
    monkeypatch.setattr(trainer.bm_net, "sample", lambda worker: torch.zeros(1, 3))
    trainer.train(1, tmp_path, num_processes=2)

    assert len(chunks) == 2
    torch.testing.assert_close(torch.cat(chunks), expected)
    for chunk in chunks:
        assert chunk.is_shared()
        assert chunk.untyped_storage().nbytes() == batch.numel() * batch.element_size()
    assert not source.is_shared()
    data[10, 1] = 17
    assert batch[0, 0].item() == 17
    torch.testing.assert_close(torch.cat(chunks), expected)

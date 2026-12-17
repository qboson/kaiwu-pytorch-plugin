"""Exercise the ETTh1 training metric without data downloads or a solver."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("batch_limit, expected", [(0, None), (1, "1.0000"), (2, "3.6667")])
def test_epoch_mse_weights_only_processed_elements(
    monkeypatch, tmp_path, capsys, batch_limit, expected
):
    """Two unit errors and one error of three give (1 + 1 + 9) / 3."""
    directory = Path(__file__).resolve().parents[1] / "example/qdeq/simple"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location(
        "qdeq_train_example", directory / "simple_train_example.py"
    )
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)

    args = SimpleNamespace(
        sampler="anderson", seed=0, epochs=1, max_train_batches=batch_limit,
        data_path=tmp_path, checkpoint=tmp_path / "model.pt", lr=0.0,
    )
    model = torch.nn.Linear(1, 1, bias=False)
    model.deq = SimpleNamespace(
        get_last_stats=lambda: {"forward_nstep": 1, "backward_nstep": 1}
    )
    batches = [(torch.zeros(2, 1), torch.ones(2, 1)),
               (torch.zeros(1, 1), torch.tensor([[3.0]]))]
    monkeypatch.setattr(train, "parse_args", lambda: args)
    monkeypatch.setattr(train, "DEQForecaster", lambda *unused: model)
    monkeypatch.setattr(train, "build_loaders", lambda path: {
        "train": batches, "val": batches, "test": batches,
    })
    with torch.random.fork_rng(devices=[]):
        if not batch_limit:
            with pytest.raises(ValueError, match="No training batches"):
                train.main()
            assert not args.checkpoint.exists()
            return
        train.main()
    assert f"train mse {expected} |" in capsys.readouterr().out

"""Portable ETTh1 forecasts reuse the train split's feature statistics."""

import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1] / "example/qdeq/simple"


def load_example(name, monkeypatch):
    pytest.importorskip("pandas", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(ROOT))
    spec = importlib.util.spec_from_file_location(f"history_{name}", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_loaders_expose_only_the_training_statistics(tmp_path, monkeypatch):
    common = load_example("etth1_common", monkeypatch)
    monkeypatch.setattr(common, "TRAIN_ROWS", 8)
    monkeypatch.setattr(common, "VAL_ROWS", 4)
    monkeypatch.setattr(common, "TEST_ROWS", 4)
    path = tmp_path / "series.csv"
    path.write_text("date,a,b\n" + "\n".join(f"{i},{i},{2 * i}" for i in range(16)), encoding="utf-8")
    train = common.build_loaders(path, seq_len=3, pred_len=2, eval_stride=1)["train"].dataset
    assert train.scaling["columns"] == ("a", "b")
    torch.testing.assert_close(train.scaling["mean"], torch.tensor([3.5, 7.]))
    expected_std = torch.arange(8, dtype=torch.float32).std(unbiased=False)
    torch.testing.assert_close(train.scaling["std"], torch.stack((expected_std, 2 * expected_std)))


def test_cli_forecasts_in_original_units_with_reordered_columns(tmp_path, monkeypatch, capsys):
    entry = load_example("simple_raw_forecast", monkeypatch)
    history = tmp_path / "recent.csv"
    history.write_text("date,b,a\n" + "hour,26,5\n" * 96, encoding="utf-8")
    checkpoint = tmp_path / "portable.pt"
    model = entry.DEQForecaster(96, 96, None, entry.build_config())
    torch.save({"state_dict": model.state_dict(), "normalization": {
        "columns": ["a", "b"], "mean": [3., 20.], "scale": [2., 3.],
    }}, checkpoint)

    def forward(self, inputs):
        assert not self.training
        torch.testing.assert_close(inputs[0, 0], torch.tensor([1., 2.]))
        return inputs + 1

    monkeypatch.setattr(entry.DEQForecaster, "forward", forward)
    monkeypatch.setattr(entry, "build_sampler", lambda *_: None)
    monkeypatch.setattr(sys, "argv", [
        "forecast", "--history-csv", str(history), "--checkpoint", str(checkpoint),
        "--sampler", "anderson",
    ])
    entry.main()

    report = json.loads(capsys.readouterr().out)
    assert report["columns"] == ["a", "b"]
    assert len(report["forecast"]) == 96
    assert report["forecast"][0] == [7., 29.]


def test_raw_history_explains_missing_checkpoint_metadata(tmp_path, monkeypatch):
    entry = load_example("simple_raw_forecast", monkeypatch)
    with pytest.raises(ValueError, match="checkpoint with training normalization"):
        entry._raw_history(tmp_path / "unneeded.csv", None, 96)


@pytest.mark.parametrize("schema", ["scaling", "normalization"])
def test_nonstandard_checkpoint_dimensions(tmp_path, monkeypatch, capsys, schema):
    entry = load_example("simple_raw_forecast", monkeypatch)
    model = entry.DEQForecaster(5, 3, None, entry.build_config()).eval()
    # A zero output projection maps every lead to the selected window's mean.
    # This makes the expected raw-unit forecast independent of solver rounding.
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
    checkpoint = tmp_path / "short.pt"
    scale = torch.tensor([2.0, 3.0])
    mean = torch.tensor([3.0, 20.0])
    if schema == "scaling":
        metadata = {"columns": ("a", "b"), "mean": mean, "std": scale}
    else:
        metadata = {"columns": ["a", "b"], "mean": mean.tolist(), "scale": scale.tolist()}
    torch.save({"state_dict": model.state_dict(), "sampler": "anderson",
                schema: metadata}, checkpoint)
    values = torch.arange(10, dtype=torch.float32).view(5, 2)
    history = tmp_path / "recent.csv"
    rows = ["b,a", "-999,-999", *(f"{b},{a}" for a, b in values.tolist())]
    history.write_text("\n".join(rows), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["forecast", "--checkpoint", str(checkpoint),
                                      "--history-csv", str(history)])
    entry.main()
    report = json.loads(capsys.readouterr().out)
    expected = values.mean(dim=0).expand(3, -1)
    assert report["columns"] == ["a", "b"]
    torch.testing.assert_close(torch.tensor(report["forecast"]), expected)

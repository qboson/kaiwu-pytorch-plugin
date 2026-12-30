"""The exported supervised embedding must reproduce the fitted head logits."""

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("seaborn")


def test_fine_tuned_features_are_the_head_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example/dbn_digits"))
    from supervised_dbn_digits import SupervisedDBNClassification

    model = SupervisedDBNClassification(batch_size=2, verbose=False)
    with pytest.raises(ValueError, match="fine-tuned"):
        model.transform_fine_tuned([[1, 2]])
    model.fine_tune_network = torch.nn.Sequential(
        torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Dropout(.9), torch.nn.Linear(4, 3)
    ).double()
    data = np.arange(10).reshape(5, 2)[::-1]
    expected = model.fine_tune_network.eval()(torch.tensor(data.copy(), dtype=torch.double))
    sizes = []
    handle = model.fine_tune_network[0].register_forward_pre_hook(
        lambda _, args: sizes.append(len(args[0]))
    )
    model.fine_tune_network.train()
    features = model.transform_fine_tuned(data)
    handle.remove()
    assert sizes == [2, 2, 1]
    assert all(layer.training for layer in model.fine_tune_network)
    assert features.shape == (5, 4)
    torch.testing.assert_close(model.fine_tune_network[-1](torch.tensor(features)), expected)

"""Checkpoint coverage for the DBN training marker."""

import io

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.bm.dbn import UnsupervisedDBN


def make_model():
    model = UnsupervisedDBN([2])
    model.device = torch.device("cpu")
    return model.create_rbm_layer(3)


def round_trip(state):
    stream = io.BytesIO()
    torch.save(state, stream)
    stream.seek(0)
    return torch.load(stream, map_location="cpu", weights_only=True)


def test_trained_checkpoint_restores_inference():
    source = make_model().mark_as_trained()
    inputs = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    expected = source.transform(inputs)
    target = make_model()
    target.load_state_dict(round_trip(source.state_dict()), strict=True)
    np.testing.assert_allclose(target.transform(inputs), expected)


def test_untrained_checkpoint_does_not_enable_inference():
    target = make_model().mark_as_trained()
    target.load_state_dict(round_trip(make_model().state_dict()), strict=True)
    with pytest.raises(ValueError, match="Model not trained"):
        target.transform(np.zeros((1, 3), dtype=np.float32))


@pytest.mark.parametrize("trained", [False, True])
def test_legacy_nested_checkpoint_preserves_target_marker(trained):
    source = torch.nn.Sequential(make_model())
    checkpoint = source.state_dict()
    del checkpoint["0._extra_state"]
    model = make_model()
    if trained:
        model.mark_as_trained()
    target = torch.nn.Sequential(model)
    target.load_state_dict(round_trip(checkpoint), strict=True)
    inputs = np.zeros((1, 3), dtype=np.float32)
    if trained:
        assert target[0].transform(inputs).shape == (1, 2)
    else:
        with pytest.raises(ValueError, match="Model not trained"):
            target[0].transform(inputs)

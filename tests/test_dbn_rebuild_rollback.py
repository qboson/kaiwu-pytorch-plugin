"""A failed DBN rebuild must not expose random partial layers."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import UnsupervisedDBN
from kaiwu.torch_plugin.bm import dbn


@pytest.mark.parametrize("trained", [True, False])
def test_second_layer_failure_preserves_stack(monkeypatch, trained):
    model = UnsupervisedDBN([3, 2])
    model.device = torch.device("cpu")
    if trained:
        model.create_rbm_layer(4).mark_as_trained()
    original_layers = model.rbm_layers
    before = {key: value.clone() for key, value in model.state_dict().items()}
    factory = dbn.RestrictedBoltzmannMachine

    def fail_second(**kwargs):
        if kwargs["num_hidden"] == 2:
            raise RuntimeError("second layer unavailable")
        return factory(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(dbn, "RestrictedBoltzmannMachine", fail_second)
        with pytest.raises(RuntimeError, match="second layer unavailable"):
            model.create_rbm_layer(5)

    assert model.rbm_layers is original_layers
    assert model.input_dim == (4 if trained else None)
    torch.testing.assert_close(dict(model.state_dict()), before)
    if trained:
        assert model.transform(np.ones((2, 4))).shape == (2, 2)
    else:
        with pytest.raises(ValueError, match="not built"):
            model.transform(np.ones((2, 4)))

    assert model.create_rbm_layer(5) is model
    assert model.num_layers == 2 and model.input_dim == 5
    with pytest.raises(ValueError, match="not trained"):
        model.transform(np.ones((2, 5)))

"""Regression tests for UnsupervisedDBN state queries, device sync, and dtypes."""

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import UnsupervisedDBN


def test_unbuilt_dbn_queries_do_not_raise_type_error():
    """Querying layer metadata before create_rbm_layer() must not crash."""
    dbn = UnsupervisedDBN([4, 2])
    assert dbn.num_layers == 0
    assert dbn.output_dim is None
    assert dbn.get_rbm_layer(0) is None
    assert dbn.get_rbm_layer(-1) is None

    dbn.create_rbm_layer(6)
    assert dbn.num_layers == 2
    assert dbn.output_dim == 2
    assert dbn.get_rbm_layer(-1) is None
    assert dbn.get_rbm_layer(2) is None
    with pytest.raises(ValueError, match="out of range"):
        dbn.reconstruct(np.ones((2, 6), dtype=np.float32), layer_index=-1)


@pytest.mark.parametrize("nested", [False, True])
def test_dbn_apply_synchronizes_device_attribute(nested):
    """Moving a DBN directly or through a parent module must update self.device."""
    dbn = UnsupervisedDBN([4, 2]).create_rbm_layer(6)
    owner = nn.ModuleList([dbn]) if nested else dbn

    owner.to("meta")
    assert dbn.device == torch.device("meta")
    assert dbn.rbm_layers[0].device == torch.device("meta")
    assert dbn.rbm_layers[0].quadratic_coef.device == torch.device("meta")


@pytest.mark.parametrize("method", ["float", "double", "half", "bfloat16"])
def test_dbn_forward_and_reconstruct_support_all_floating_dtypes(method):
    """DBN forward() and reconstruct() must work after precision conversions."""
    dbn = UnsupervisedDBN([4, 2]).create_rbm_layer(6).mark_as_trained()
    assert getattr(dbn, method)() is dbn

    data = np.linspace(0.0, 1.0, 12, dtype=np.float64).reshape(2, 6)
    transformed = dbn(data)
    recon, errors = dbn.reconstruct(data, layer_index=0)

    assert transformed.shape == (2, 2)
    assert recon.shape == (2, 6)
    assert errors.shape == (2,)
    assert np.all(np.isfinite(transformed))
    assert np.all(np.isfinite(recon))
    assert np.all(np.isfinite(errors))

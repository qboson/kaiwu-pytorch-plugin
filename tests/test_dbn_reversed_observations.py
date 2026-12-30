"""NumPy image flips should be legal inputs to both DBN reconstruction APIs."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import UnsupervisedDBN


@pytest.mark.parametrize("selection", [
    np.s_[::-1, :], np.s_[:, ::-1], np.s_[:1, :], np.s_[::2, ::-1],
])
def test_reconstruction_preserves_numpy_view_order(selection):
    model = UnsupervisedDBN([3])
    model.device = torch.device("cpu")
    model.create_rbm_layer(4).mark_as_trained()
    source = np.arange(24, dtype=np.float32).reshape(6, 4) / 23
    original = source.copy()
    view = source[selection]
    if len(view) == 1:
        view = view[::-1]
    assert any(stride < 0 for stride in view.strides)
    expected, error = model.reconstruct(view.copy())
    for actual, mse in (model.reconstruct(view),
                        model.reconstruct_with_rbm(model.get_rbm_layer(0), view)):
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(mse, error)
        np.testing.assert_allclose(mse, np.mean((actual - view) ** 2, axis=1), rtol=1e-6)
    np.testing.assert_array_equal(source, original)

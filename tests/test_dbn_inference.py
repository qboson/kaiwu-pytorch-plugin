"""Public DBN inference respects the dtype of converted RBM layers."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import UnsupervisedDBN


def sigmoid(values):
    """Evaluate the analytical reference using NumPy."""
    return 1 / (1 + np.exp(-values))


@pytest.mark.parametrize(
    ("dtype", "array_dtype", "tolerance"),
    [(torch.float32, np.float32, 2e-7), (torch.float64, np.float64, 1e-14)],
)
def test_multilayer_transform_and_reconstruction(dtype, array_dtype, tolerance):
    """Compare stacked inference with the analytic RBM probabilities."""
    model = UnsupervisedDBN([3, 2]).create_rbm_layer(4).mark_as_trained()
    model.to(device="cpu", dtype=dtype)
    with torch.no_grad():
        for rbm in model.rbm_layers:
            rbm.quadratic_coef.copy_(
                torch.linspace(-1.2, 1.5, rbm.quadratic_coef.numel(), dtype=dtype)
                .reshape_as(rbm.quadratic_coef)
            )
            rbm.linear_bias.copy_(
                torch.linspace(-0.2, 0.3, rbm.linear_bias.numel(), dtype=dtype)
            )
    data = np.array([[0.0123456789, 0.25, 0.6, 0.85], [0.7, 0.22, 0.5, 0.15]])
    data = data[:, ::-1]
    layer1, layer2 = model.rbm_layers
    layer1_weights = layer1.quadratic_coef.detach().numpy()
    hidden = sigmoid(data @ layer1_weights + layer1.hidden_bias.detach().numpy())
    expected = sigmoid(
        hidden @ layer2.quadratic_coef.detach().numpy()
        + layer2.hidden_bias.detach().numpy()
    )
    recon = sigmoid(hidden @ layer1_weights.T + layer1.visible_bias.detach().numpy())

    transformed = model.transform(data)
    reconstructed, error = model.reconstruct(data)

    assert transformed.dtype == reconstructed.dtype == error.dtype == array_dtype
    np.testing.assert_allclose(transformed, expected, rtol=0, atol=tolerance)
    np.testing.assert_allclose(reconstructed, recon, rtol=0, atol=tolerance)
    np.testing.assert_allclose(error, ((data - recon) ** 2).mean(axis=1), rtol=0, atol=tolerance)


def test_bfloat16_dbn_returns_numpy_compatible_arrays():
    """bfloat16 inference returns float32 arrays at the NumPy boundary."""
    model = UnsupervisedDBN([3]).create_rbm_layer(2).mark_as_trained()
    model.to(device="cpu", dtype=torch.bfloat16)
    data = np.array([[0.2, 0.5], [0.7, 0.4]])

    assert model.transform(data).dtype == np.float32
    reconstructed, error = model.reconstruct(data)
    assert reconstructed.dtype == error.dtype == np.float32
    assert np.isfinite(reconstructed).all()
    assert np.isfinite(error).all()

import pytest
import torch

from kaiwu.torch_plugin import UnsupervisedDBN


def test_encoder_matches_upward_probabilities_and_is_independent():
    dbn = UnsupervisedDBN([4, 2])
    dbn.device = torch.device("cpu")
    dbn.create_rbm_layer(3).double().mark_as_trained()
    encoder = dbn.to_encoder()
    data = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    expected = data.detach()
    for rbm in dbn.rbm_layers:
        expected = (expected @ rbm.quadratic_coef + rbm.hidden_bias).sigmoid()
    actual = encoder(data)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert data.grad is not None and all(p.grad is not None for p in encoder.parameters())
    assert all(p.grad is None for p in dbn.parameters())
    with torch.no_grad():
        encoder[0].weight.zero_()
    assert dbn.rbm_layers[0].quadratic_coef.abs().sum() > 0


def test_encoder_requires_a_pretrained_stack():
    with pytest.raises(ValueError, match="train"):
        UnsupervisedDBN([2]).to_encoder()

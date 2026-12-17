"""Checkpoint dtype regressions for QVAE models without parameters."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kaiwu.torch_plugin import QVAE


def make_parameterless_model(dtype=torch.float32, mean=None):
    """Build a QVAE whose supplied components own no parameters."""
    config = SimpleNamespace(
        num_latent_units=2,
        loss_type="bernoulli",
        dist_beta=1.0,
        kl_beta=0.0,
        weight_decay=0.0,
    )
    model = QVAE(
        2,
        None,
        config,
        encoder=nn.Identity(),
        decoder=nn.Identity(),
        bm=nn.Identity(),
        sampler=object(),
    ).to(dtype=dtype).eval()
    model.set_dataset_mean(mean)
    return model


def test_parameterless_load_converts_mean_to_destination_buffer_dtype():
    source = make_parameterless_model(
        dtype=torch.float64,
        mean=torch.tensor([0.50000001, 0.5], dtype=torch.float64),
    )
    target = make_parameterless_model()

    target.load_state_dict(source.state_dict())

    assert target._train_bias.dtype == torch.float32
    assert target._dataset_mean.dtype == torch.float32
    expected_mean = source._dataset_mean.float()
    torch.testing.assert_close(target._dataset_mean, expected_mean, rtol=0, atol=0)
    torch.testing.assert_close(target._train_bias, source._train_bias.float(), rtol=0, atol=0)

    # The saved mean must be rounded on ordinary load, not kept at FP64 precision.
    target.double()
    with torch.no_grad():
        logits = target(torch.tensor([[0.5, 0.5]], dtype=torch.float64))[2]
    torch.testing.assert_close(logits, torch.zeros_like(logits), rtol=0, atol=0)


def test_parameterless_assign_load_preserves_checkpoint_tensor_properties():
    source = make_parameterless_model(
        dtype=torch.float64,
        mean=torch.tensor([0.50000001, 0.5], dtype=torch.float64),
    )
    target = make_parameterless_model()

    target.load_state_dict(source.state_dict(), assign=True)

    assert target._train_bias.dtype == torch.float64
    assert target._dataset_mean.dtype == torch.float64
    torch.testing.assert_close(
        target._dataset_mean, source._dataset_mean, rtol=0, atol=0
    )


def test_parameterized_load_still_uses_parameter_dtype():
    config = SimpleNamespace(
        num_latent_units=2,
        loss_type="bernoulli",
        dist_beta=1.0,
        kl_beta=0.0,
        weight_decay=0.0,
    )
    source = QVAE(
        2,
        None,
        config,
        encoder=nn.Linear(2, 2),
        decoder=nn.Linear(2, 2),
        bm=nn.Identity(),
        sampler=object(),
    ).double().eval()
    source.set_dataset_mean(torch.tensor([0.50000001, 0.5], dtype=torch.float64))
    target = QVAE(
        2,
        None,
        config,
        encoder=nn.Linear(2, 2),
        decoder=nn.Linear(2, 2),
        bm=nn.Identity(),
        sampler=object(),
    ).float().eval()

    target.load_state_dict(source.state_dict())

    assert target._dataset_mean.dtype == torch.float32
    torch.testing.assert_close(
        target._dataset_mean, source._dataset_mean.float(), rtol=0, atol=0
    )


def test_parameterless_load_keeps_disabled_mean_disabled():
    source = make_parameterless_model(dtype=torch.float64)
    target = make_parameterless_model()

    target.load_state_dict(source.state_dict())

    assert target._dataset_mean is None
    assert target._train_bias.dtype == torch.float32

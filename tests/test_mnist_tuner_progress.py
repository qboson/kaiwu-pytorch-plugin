"""Exercise MNIST tuner logging with real CPU DataLoaders and optimizer steps."""

import logging
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.datapipes.iter import IterableWrapper

from kaiwu.torch_plugin import BoltzmannMachine, QVAE


@pytest.fixture(name="training_loop")
def _training_loop(monkeypatch, caplog):
    """Load the lower-level tuner without importing plotting or solver dependencies."""
    root = Path(__file__).resolve().parents[1] / "example" / "qvae_mnist"
    monkeypatch.syspath_prepend(str(root))
    logger = logging.Logger("mnist.progress")
    logger.addHandler(caplog.handler)
    # The example normally configures a rotating log file at import time.
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == "utils" or name.startswith("utils."):
                del sys.modules[name]
        sys.modules["utils.logging"] = SimpleNamespace(get_logger=lambda _: logger)
        module = runpy.run_path(str(root / "trainer" / "model_tuner.py"))
    tuner = module["ModelTuner"](SimpleNamespace(type="QVAE"))
    return tuner, logger


class ScalarModel(nn.Module):
    """A single trainable scalar with the QVAE forward and loss interface."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))

    def forward(self, values):
        """Only the reconstruction is needed for one-stage training."""
        return self.weight * values, None, None, None

    @staticmethod
    def loss(_inputs, outputs, _posterior):
        """Use a deterministic mean over the current batch."""
        return (outputs - 1).square().mean()


def _run(tuner, loader):
    model = ScalarModel()
    tuner.register_model(model)
    tuner.register_optimiser(torch.optim.SGD(model.parameters(), lr=0.01))
    tuner.register_dataLoaders(loader, None)
    loss = tuner.train(epoch=1)
    return model.weight.item(), loss


@pytest.mark.parametrize("level", [logging.WARNING, logging.INFO])
@pytest.mark.parametrize("kind", ["stream", "batch_sampler"])
def test_unsized_input_finishes_the_same_updates(training_loop, caplog, kind, level):
    """A logging attempt must never interrupt training after the first update."""
    tuner, logger = training_loop
    logger.setLevel(level)
    data = TensorDataset(torch.arange(1.0, 6.0), torch.zeros(5))
    if kind == "stream":
        stream = IterableWrapper(iter(data), deepcopy=False)
        loader = DataLoader(stream, batch_size=2, generator=torch.Generator())
    else:
        batches = iter([[0, 1], [2, 3], [4]])
        loader = DataLoader(data, batch_sampler=batches, generator=torch.Generator())

    # The batches take the scalar from 0 to .03, .0925 and .14625.
    weight, loss = _run(tuner, loader)
    assert weight == pytest.approx(0.14625)
    assert loss == pytest.approx(0.77828125)
    if level == logging.INFO:
        assert "Train Epoch: 1 [2 samples]" in caplog.text
    else:
        assert not caplog.records


def test_disabled_progress_does_not_query_length(training_loop):
    """No progress metadata is needed with the tuner's default WARNING level."""
    tuner, _ = training_loop
    data = TensorDataset(torch.ones(2), torch.zeros(2))
    loader = DataLoader(data, batch_size=2, generator=torch.Generator())
    with patch.object(DataLoader, "__len__", side_effect=AssertionError("length queried")):
        assert _run(tuner, loader) == pytest.approx((0.02, 1.0))


def test_sized_progress_counts_a_short_final_batch(training_loop, caplog):
    """At the next logging interval the 101st batch contains only one sample."""
    tuner, logger = training_loop
    logger.setLevel(logging.INFO)
    data = TensorDataset(torch.ones(201), torch.zeros(201))
    _run(tuner, DataLoader(data, batch_size=2, generator=torch.Generator()))

    assert "2 samples, 1/101 batches (1%)" in caplog.text
    assert "201 samples, 101/101 batches (100%)" in caplog.text


def _register_bias_model(tuner):
    """Use an actual QVAE whose reconstruction is the decoder bias."""
    config = SimpleNamespace(
        num_latent_units=2, loss_type="mse", dist_beta=1.0, kl_beta=0.0, weight_decay=0.0
    )
    encoder = nn.Linear(1, 2, bias=False).requires_grad_(False)
    decoder = nn.Linear(2, 1)
    decoder.weight.requires_grad_(False)
    nn.init.zeros_(encoder.weight)
    nn.init.zeros_(decoder.weight)
    nn.init.zeros_(decoder.bias)
    prior = BoltzmannMachine(2, torch.zeros(2, 2), torch.zeros(2), device="cpu")

    def solve(_):
        # Uniform binary states match the zero-logit posterior moments.
        return np.array([[-1, -1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, 1]], dtype=np.float32)

    model = QVAE(
        1, None, config, encoder=encoder, decoder=decoder,
        bm=prior, sampler=SimpleNamespace(solve=solve),
    )
    tuner.register_model(model)
    return decoder, prior


@pytest.mark.parametrize("two_optimisers", [False, True])
@pytest.mark.parametrize("validate_first", [False, True])
def test_autocast_uses_current_weights(training_loop, two_optimisers, validate_first):
    """Eight steps on (bias - 1)**2 should halve the error eight times."""
    tuner, _ = training_loop
    decoder, prior = _register_bias_model(tuner)
    stream = IterableWrapper([(torch.ones(1), 0)] * 8)
    loader = DataLoader(stream, batch_size=1, generator=torch.Generator())
    tuner.register_dataLoaders(loader, [(torch.ones(1, 1), torch.zeros(1))])
    optimiser = torch.optim.SGD([decoder.bias], lr=0.25)
    if two_optimisers:
        tuner.register_two_optimisers(optimiser, torch.optim.SGD(prior.parameters(), lr=0.125))
    else:
        tuner.register_optimiser(optimiser)

    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        if validate_first:
            tuner.test()
        mean = tuner.train(epoch=1)
        assert torch.is_autocast_cache_enabled()
        validation = tuner.test()[0]

    assert decoder.bias.item() == 1 - 2**-8
    assert mean == sum(4**-step for step in range(8)) / 8
    assert validation == tuner.test()[0] == 4**-8


@pytest.mark.parametrize("cast_during_load", [False, True])
def test_autocast_validation_uses_each_checkpoint(training_loop, tmp_path, cast_during_load):
    """Scoring several checkpoints in one autocast block must reflect each load."""
    tuner, _ = training_loop
    decoder, _ = _register_bias_model(tuner)
    tuner.register_dataLoaders(None, [(torch.ones(1, 1), torch.zeros(1))])
    tuner.outpath = tmp_path
    for bias in (0, 1, 3):
        nn.init.constant_(decoder.bias, bias)
        tuner.save_model(str(bias))

    losses = []
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        for bias in (0, 1, 3):
            tuner.infile = tmp_path / f"model_{bias}.pt"
            with torch.autocast("cpu", enabled=cast_during_load):
                tuner.load_model()
            assert decoder.bias.item() == bias
            losses.append(tuner.test()[0])
        assert torch.is_autocast_cache_enabled()

    assert losses == [1.0, 0.0, 4.0]


@pytest.mark.parametrize("cast, cache", [(False, True), (True, False)])
def test_outer_validation_sees_training_updates(training_loop, cast, cache):
    """Training in an inner scope must invalidate the outer validation weights."""
    tuner, _ = training_loop
    decoder, _ = _register_bias_model(tuner)
    batch = [(torch.ones(1, 1), torch.zeros(1))]
    tuner.register_dataLoaders(batch, batch)
    tuner.register_optimiser(torch.optim.SGD([decoder.bias], lr=0.25))

    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        losses = [tuner.test()[0]]
        for epoch in (1, 2):
            with torch.autocast("cpu", enabled=cast, cache_enabled=cache):
                tuner.train(epoch)
            losses.append(tuner.test()[0])

    assert decoder.bias.item() == 0.75
    assert losses == [1.0, 0.25, 0.0625]

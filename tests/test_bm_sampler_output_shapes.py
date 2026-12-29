"""Regression tests for Boltzmann Machine sampler output normalization and validation."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


class _ConstantSampler:
    """Test sampler returning a caller-supplied raw output object."""

    def __init__(self, payload_fn) -> None:
        self.payload_fn = payload_fn
        self.seen_shapes: list[tuple[int, int]] = []

    def solve(self, ising_mat):
        self.seen_shapes.append(tuple(ising_mat.shape))
        return self.payload_fn(ising_mat)


@pytest.mark.parametrize(
    "raw_factory, expected_rows",
    [
        (
            lambda width: np.array([1, -1, 1, -1, 1], dtype=np.int8),
            [[1.0, 0.0, 1.0, 0.0]],
        ),
        (
            # Global spin flip must decode to the exact same binary vector.
            lambda width: np.array([-1, 1, -1, 1, -1], dtype=np.int8),
            [[1.0, 0.0, 1.0, 0.0]],
        ),
        (
            lambda width: [1, -1, -1, 1, 1],
            [[1.0, 0.0, 0.0, 1.0]],
        ),
        (
            lambda width: ([-1, 1, -1, 1, -1], [1, 1, -1, -1, 1]),
            [[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        ),
        (
            lambda width: torch.tensor([1.0, 1.0, -1.0, 1.0, 1.0]),
            [[1.0, 1.0, 0.0, 1.0]],
        ),
    ],
    ids=["1d-int8", "1d-flipped-gauge", "1d-list", "2d-tuple", "1d-tensor"],
)
@pytest.mark.parametrize("model_kind", ["bm", "rbm"])
def test_sample_accepts_1d_and_sequence_outputs_for_bm_and_rbm(
    model_kind, raw_factory, expected_rows
):
    model = (
        BoltzmannMachine(4, device="cpu")
        if model_kind == "bm"
        else RestrictedBoltzmannMachine(2, 2, device="cpu")
    )
    sampler = _ConstantSampler(lambda mat: raw_factory(mat.shape[0]))

    samples = model.sample(sampler)
    expected = torch.tensor(expected_rows, dtype=torch.float32)

    assert sampler.seen_shapes == [(5, 5)]
    assert samples.dtype == torch.float32
    assert samples.device == torch.device("cpu")
    assert samples.shape == expected.shape
    torch.testing.assert_close(samples, expected)


def test_gbrbm_sample_and_gibbs_sample_accept_1d_and_sequence_sampler_outputs():
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=2,
        num_hidden=3,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    # Bernoulli side has 3 units -> Ising matrix is 4x4 (3 spins + 1 auxiliary spin).
    sampler_1d = _ConstantSampler(lambda mat: np.array([-1, 1, -1, -1], dtype=np.int8))
    samples = model.sample(sampler_1d)
    assert sampler_1d.seen_shapes == [(4, 4)]
    assert samples.shape == (1, 5)
    assert samples.dtype == torch.float64
    # Flipped gauge [-1, 1, -1 | -1] decodes Bernoulli units to [1, 0, 1].
    torch.testing.assert_close(
        samples[:, 2:],
        torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float64),
    )

    sampler_list = _ConstantSampler(lambda mat: [1, -1, 1, 1])
    gibbs_out = model.gibbs_sample(n_step=1, n_burnin=0, sampler=sampler_list)
    assert gibbs_out.shape == (1, 5)
    assert gibbs_out.dtype == torch.float64


@pytest.mark.parametrize(
    "payload, expected_hidden",
    [
        (np.array([1, -1, 1], dtype=np.int8), [[1.0, 0.0]]),
        (np.array([-1, 1, -1], dtype=np.int8), [[1.0, 0.0]]),
        ([1, 1, 1], [[1.0, 1.0]]),
        ([[-1, -1, 1], [1, -1, 1]], [[0.0, 0.0], [1.0, 0.0]]),
    ],
    ids=["1d-int8", "1d-flipped-gauge", "1d-list", "2d-list"],
)
def test_condition_sample_accepts_1d_and_sequence_outputs_and_preserves_visible(
    payload, expected_hidden
):
    bm = BoltzmannMachine(4, device="cpu").double()
    s_visible = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    sampler = _ConstantSampler(lambda mat: payload)

    out = bm.condition_sample(sampler, s_visible, dtype=torch.float64)

    n_per_row = len(expected_hidden)
    assert sampler.seen_shapes == [(3, 3), (3, 3)]
    assert out.dtype == torch.float64
    assert out.shape == (2 * n_per_row, 4)

    hidden_block = torch.tensor(expected_hidden, dtype=torch.float64)
    expected_first = torch.cat(
        [s_visible[0].unsqueeze(0).expand(n_per_row, -1), hidden_block], dim=-1
    )
    expected_second = torch.cat(
        [s_visible[1].unsqueeze(0).expand(n_per_row, -1), hidden_block], dim=-1
    )
    torch.testing.assert_close(out, torch.cat([expected_first, expected_second], dim=0))


@pytest.mark.parametrize(
    "bad_payload_fn, match",
    [
        (lambda w: None, "returned None"),
        (lambda w: np.empty((0, w), dtype=np.float64), "spin rows of length"),
        (lambda w: [], "spin rows of length"),
        (lambda w: 1.0, "1-D or 2-D"),
        (lambda w: np.ones((1, 2, w)), "1-D or 2-D"),
        (lambda w: np.ones((2, w - 1)), "spin rows of length"),
        (lambda w: np.ones((w + 1,)), "spin rows of length"),
        (lambda w: np.array([1.0] * (w - 1) + [np.nan]), "finite"),
        (lambda w: np.array([[1.0] * (w - 1) + [np.inf]]), "finite"),
        (lambda w: ["bad"] * w, "non-numeric"),
        (lambda w: [[1, -1], [1, -1, 1]], "ragged"),
    ],
    ids=[
        "none",
        "empty-2d",
        "empty-list",
        "scalar-0d",
        "tensor-3d",
        "too-few-cols",
        "1d-too-long",
        "nan",
        "inf",
        "non-numeric",
        "ragged",
    ],
)
def test_sample_rejects_invalid_sampler_outputs_with_runtime_error(
    bad_payload_fn, match
):
    bm = BoltzmannMachine(4, device="cpu")
    rbm = RestrictedBoltzmannMachine(2, 2, device="cpu")
    sampler = _ConstantSampler(lambda mat: bad_payload_fn(mat.shape[0]))

    with pytest.raises(RuntimeError, match=match):
        bm.sample(sampler)
    with pytest.raises(RuntimeError, match=match):
        rbm.sample(sampler)


@pytest.mark.parametrize(
    "bad_payload_fn, match",
    [
        (lambda w: None, "returned None"),
        (lambda w: np.empty((0, w)), "spin rows of length"),
        (lambda w: np.ones((1, 1, w)), "1-D or 2-D"),
        (lambda w: np.ones((w + 2,)), "spin rows of length"),
        (lambda w: np.array([1.0, np.nan, 1.0]), "finite"),
    ],
    ids=["none", "empty-2d", "tensor-3d", "wrong-width", "nan"],
)
def test_condition_sample_rejects_invalid_sampler_outputs_with_runtime_error(
    bad_payload_fn, match
):
    bm = BoltzmannMachine(4, device="cpu")
    s_visible = torch.tensor([[1.0, 0.0]])
    sampler = _ConstantSampler(lambda mat: bad_payload_fn(mat.shape[0]))

    with pytest.raises(RuntimeError, match=match):
        bm.condition_sample(sampler, s_visible)

# -*- coding: utf-8 -*-
"""Regression tests for sample matrix validation in qvae_dist_util.log_prob_per_var."""

import types
import warnings

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from kaiwu.torch_plugin import QVAE, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import (
    Exponential,
    FactorialBernoulliUtil,
    MixtureGeneric,
)


def _make_dist(dist_kind: str, logits):
    """Construct FactorialBernoulliUtil or MixtureGeneric for tests."""
    if dist_kind == "bernoulli":
        return FactorialBernoulliUtil(logits)
    return MixtureGeneric(logits, smoothing_dist_beta=2.0)


def _make_grad_tensor(shape: tuple[int, ...], start: float, end: float) -> torch.Tensor:
    """Create a leaf tensor with requires_grad=True for any shape (including empty)."""
    numel = int(np.prod(shape))
    if numel == 0:
        return torch.zeros(shape, dtype=torch.float32, requires_grad=True)
    return (
        torch.linspace(start, end, numel, dtype=torch.float32)
        .reshape(shape)
        .clone()
        .requires_grad_(True)
    )


def _make_special_invalid_tensors() -> list[tuple[str, torch.Tensor]]:
    """Build exotic non-dense/nested/quantized tensors while isolating ctor warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        strided_ragged = torch.nested.nested_tensor(
            [[0.0, 1.0], [1.0, 0.0, 1.0]], layout=torch.strided
        )
        strided_rect = torch.nested.nested_tensor(
            [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]], layout=torch.strided
        )
        jagged_nested = torch.nested.nested_tensor(
            [[0.0, 1.0], [1.0, 0.0, 1.0]], layout=torch.jagged
        )
        sparse_csr = torch.zeros(2, 4).to_sparse_csr()
        quantized = torch.quantize_per_tensor(torch.zeros(2, 4), 0.1, 0, torch.quint8)
    return [
        ("bool", torch.tensor([[False, True, False, True], [True, False, True, False]])),
        ("complex64", torch.zeros(2, 4, dtype=torch.complex64)),
        ("complex128", torch.zeros(2, 4, dtype=torch.complex128)),
        (
            "sparse_coo",
            torch.sparse_coo_tensor(
                [[0, 1], [0, 1]], [1.0, 1.0], (2, 4), check_invariants=True
            ),
        ),
        ("sparse_csr", sparse_csr),
        ("nested_strided_ragged", strided_ragged),
        ("nested_strided_rect", strided_rect),
        ("nested_jagged", jagged_nested),
        ("quantized_quint8", quantized),
    ]


SPECIAL_INVALID_TENSORS = _make_special_invalid_tensors()


class _SpySmoothingDist:
    """Wrapper around Exponential that counts pdf calls."""

    def __init__(self, beta: float):
        self._inner = Exponential(beta)
        self.pdf_calls = 0

    def pdf(self, zeta: torch.Tensor) -> torch.Tensor:
        """Record call and delegate to Exponential.pdf."""
        self.pdf_calls += 1
        return self._inner.pdf(zeta)

    def reset(self) -> None:
        """Reset call counter."""
        self.pdf_calls = 0


@pytest.mark.parametrize("dist_kind", ["bernoulli", "mixture"])
@pytest.mark.parametrize(
    "bad_samples",
    [
        None,
        0.5,
        "0101",
        [[0.0, 1.0, 0.0, 1.0]],
        np.zeros((2, 4), dtype=np.float32),
    ],
)
def test_log_prob_per_var_rejects_non_tensor_samples(dist_kind, bad_samples):
    """Non-tensor inputs raise TypeError naming samples."""
    dist = _make_dist(dist_kind, torch.zeros(2, 4))
    with pytest.raises(TypeError, match=r"samples must be a torch\.Tensor"):
        dist.log_prob_per_var(bad_samples)


@pytest.mark.parametrize("dist_kind", ["bernoulli", "mixture"])
@pytest.mark.parametrize(
    ("_label", "bad_samples"),
    SPECIAL_INVALID_TENSORS,
    ids=[label for label, _ in SPECIAL_INVALID_TENSORS],
)
def test_log_prob_per_var_rejects_non_dense_or_non_real_samples(
    dist_kind, _label, bad_samples
):
    """Bool, complex, sparse, nested, and quantized sample tensors raise ValueError."""
    dist = _make_dist(dist_kind, torch.zeros(2, 4))
    with pytest.raises(
        ValueError, match=r"samples must be a dense real-valued torch\.Tensor"
    ):
        dist.log_prob_per_var(bad_samples)


@pytest.mark.parametrize("dist_kind", ["bernoulli", "mixture"])
@pytest.mark.parametrize("logits_shape", [(4,), (1, 4), (2, 4)])
@pytest.mark.parametrize(
    "bad_shape",
    [
        (),
        (4,),
        (3,),
        (2, 3),
        (2, 5),
        (2, 0),
        (1, 2, 4),
        (2, 1, 4),
    ],
)
def test_log_prob_per_var_rejects_non_2d_or_wrong_width_samples(
    dist_kind, logits_shape, bad_shape
):
    """0-D, 1-D, 3-D, and wrong-width 2-D samples raise ValueError naming samples."""
    logits = torch.zeros(logits_shape)
    dist = _make_dist(dist_kind, logits)
    samples = torch.zeros(bad_shape)
    with pytest.raises(
        ValueError,
        match=r"samples must be a 2-D tensor of shape \(num_samples, 4\)",
    ):
        dist.log_prob_per_var(samples)


@pytest.mark.parametrize("dist_kind", ["bernoulli", "mixture"])
def test_log_prob_per_var_validates_meta_and_accepts_non_contiguous_samples(dist_kind):
    """Shape validation works on meta tensors and accepts non-contiguous strided views."""
    dist = _make_dist(dist_kind, torch.zeros(2, 4))
    with pytest.raises(
        ValueError,
        match=r"samples must be a 2-D tensor of shape \(num_samples, 4\)",
    ):
        dist.log_prob_per_var(torch.empty(4, device="meta"))

    non_contig = torch.linspace(0.1, 0.9, 8).reshape(4, 2).t()
    assert not non_contig.is_contiguous()
    out = dist.log_prob_per_var(non_contig)
    assert out.shape == (2, 4)
    assert torch.all(torch.isfinite(out))


@pytest.mark.parametrize("dist_kind", ["bernoulli", "mixture"])
@pytest.mark.parametrize("bad_batch", [0, 1, 3])
def test_log_prob_per_var_rejects_mismatched_2d_batch_size(dist_kind, bad_batch):
    """2-D logit_mu with batch > 1 rejects mismatched sample batch sizes."""
    dist = _make_dist(dist_kind, torch.zeros(2, 4))
    samples = torch.zeros(bad_batch, 4)
    with pytest.raises(
        ValueError,
        match=rf"samples batch size {bad_batch} does not match logit_mu batch size 2",
    ):
        dist.log_prob_per_var(samples)


@pytest.mark.parametrize("dist_kind", ["bernoulli", "mixture"])
@pytest.mark.parametrize(
    ("_label", "bad_logit_mu"),
    [
        ("none", None),
        ("list", [0.0, 0.0, 0.0, 0.0]),
        ("0d", torch.tensor(0.5)),
        ("3d", torch.zeros(2, 3, 4)),
        *SPECIAL_INVALID_TENSORS,
    ],
)
def test_log_prob_per_var_rejects_invalid_logit_mu(dist_kind, _label, bad_logit_mu):
    """Invalid logit_mu (type, rank, bool, complex, sparse, nested, quantized) raises."""
    dist = _make_dist(dist_kind, bad_logit_mu)
    spy = None
    if dist_kind == "mixture":
        spy = _SpySmoothingDist(2.0)
        dist.smoothing_dist = spy
    with pytest.raises(
        ValueError,
        match=r"logit_mu must be a 1-D or 2-D dense real-valued torch\.Tensor",
    ):
        dist.log_prob_per_var(torch.zeros(2, 4))
    if spy is not None:
        assert spy.pdf_calls == 0


def test_mixture_log_prob_per_var_fails_fast_before_smoothing_pdf():
    """MixtureGeneric validates samples before calling smoothing_dist.pdf."""
    dist = MixtureGeneric(torch.zeros(2, 4), smoothing_dist_beta=2.0)
    spy = _SpySmoothingDist(2.0)
    dist.smoothing_dist = spy

    with pytest.raises(ValueError, match=r"samples must be a 2-D tensor"):
        dist.log_prob_per_var(torch.zeros(4))
    with pytest.raises(ValueError, match=r"samples batch size 3 does not match"):
        dist.log_prob_per_var(torch.zeros(3, 4))
    assert spy.pdf_calls == 0

    out = dist.log_prob_per_var(torch.full((2, 4), 0.5))
    assert out.shape == (2, 4)
    assert spy.pdf_calls == 2


@pytest.mark.parametrize(
    ("logits_shape", "samples_shape"),
    [
        ((4,), (3, 4)),
        ((4,), (1, 4)),
        ((4,), (0, 4)),
        ((1, 4), (3, 4)),
        ((1, 4), (0, 4)),
        ((2, 4), (2, 4)),
        ((0, 4), (0, 4)),
        ((0,), (2, 0)),
        ((2, 0), (2, 0)),
    ],
)
def test_bernoulli_log_prob_per_var_valid_shapes_values_and_gradients(
    logits_shape, samples_shape
):
    """Valid 1-D/2-D logit_mu broadcasting preserves exact values, gradients, and inputs."""
    logits = _make_grad_tensor(logits_shape, -1.5, 1.5)
    samples = _make_grad_tensor(samples_shape, 0.0, 1.0)
    logits_before = logits.detach().clone()
    samples_before = samples.detach().clone()

    dist = FactorialBernoulliUtil(logits)
    out = dist.log_prob_per_var(samples)
    expected = -F.binary_cross_entropy_with_logits(
        logits.expand_as(samples), samples, reduction="none"
    )
    assert out.shape == samples_shape
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)
    assert torch.equal(logits.detach(), logits_before)
    assert torch.equal(samples.detach(), samples_before)

    out.sum().backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))
    assert samples.grad is not None and torch.all(torch.isfinite(samples.grad))


@pytest.mark.parametrize(
    ("logits_shape", "samples_shape"),
    [
        ((4,), (3, 4)),
        ((1, 4), (3, 4)),
        ((2, 4), (2, 4)),
        ((4,), (0, 4)),
        ((0, 4), (0, 4)),
        ((0,), (2, 0)),
        ((2, 0), (2, 0)),
    ],
)
def test_mixture_log_prob_per_var_valid_shapes_values_and_gradients(
    logits_shape, samples_shape
):
    """MixtureGeneric preserves 1-D/2-D broadcasting, analytical density, and gradients."""
    logits = _make_grad_tensor(logits_shape, -1.0, 1.0)
    samples = _make_grad_tensor(samples_shape, 0.1, 0.9)

    dist = MixtureGeneric(logits, smoothing_dist_beta=2.0)
    out = dist.log_prob_per_var(samples)
    q = torch.sigmoid(logits)
    exp_dist = Exponential(2.0)
    expected = torch.log(q * exp_dist.pdf(1.0 - samples) + (1.0 - q) * exp_dist.pdf(samples))

    assert out.shape == samples_shape
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)
    out.sum().backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))
    assert samples.grad is not None and torch.all(torch.isfinite(samples.grad))


@pytest.mark.parametrize("dist_kind", ["bernoulli", "mixture"])
@pytest.mark.parametrize(
    "sample_dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int64],
)
def test_log_prob_per_var_accepts_supported_real_dtypes(dist_kind, sample_dtype):
    """Real floating and integer sample dtypes are accepted cleanly."""
    dist = _make_dist(dist_kind, torch.zeros(2, 4, dtype=torch.float32))
    samples = torch.ones((2, 4), dtype=sample_dtype)
    out = dist.log_prob_per_var(samples)
    assert out.shape == (2, 4)
    assert torch.all(torch.isfinite(out))


def test_qvae_bernoulli_loss_surfaces_sample_shape_error():
    """QVAE.loss in bernoulli mode surfaces a clear ValueError for invalid x shapes."""
    encoder = torch.nn.Linear(4, 4)
    decoder = torch.nn.Linear(4, 4)
    rbm = RestrictedBoltzmannMachine(2, 2, device=torch.device("cpu"))
    cfg = types.SimpleNamespace(
        num_latent_units=4,
        loss_type="bernoulli",
        dist_beta=1.0,
        kl_beta=1e-6,
        weight_decay=0.0,
    )
    qvae = QVAE(
        input_dimension=4,
        activation_fct=None,
        config=cfg,
        encoder=encoder,
        decoder=decoder,
        bm=rbm,
        sampler=None,
    )
    recon_x = torch.zeros(2, 4)
    posterior = MixtureGeneric(torch.zeros(2, 4), 1.0)

    with pytest.raises(
        ValueError,
        match=r"samples must be a 2-D tensor of shape \(num_samples, 4\)",
    ):
        qvae.loss(torch.zeros(4), recon_x, posterior)
    with pytest.raises(
        ValueError,
        match=r"samples must be a 2-D tensor of shape \(num_samples, 4\)",
    ):
        qvae.loss(torch.zeros(2, 3), recon_x, posterior)

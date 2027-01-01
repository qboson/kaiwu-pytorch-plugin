"""CPU regression suite for QVAE smoothing, config, state, and loss contracts."""

import math
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import BoltzmannMachine, QVAE
from kaiwu.torch_plugin.quantum_ai.qvae import AutoEncoderBase
from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import (
    Exponential,
    MixtureGeneric,
    validate_smoothing_beta,
)

INVALID_NONNEG_SCALAR_CASES = [
    (-5.0, ValueError), (float("nan"), ValueError), (float("inf"), ValueError),
    (float("-inf"), ValueError), (torch.tensor(-0.5), ValueError),
    (torch.tensor([0.1]), ValueError), (True, TypeError), (False, TypeError),
    (torch.tensor(True), TypeError), ("0.1", TypeError),
    (None, TypeError), (1.0 + 0.0j, TypeError),
]

INVALID_LATENT_Q_CASES = [
    ([[0.1, 0.2]], TypeError), (None, TypeError),
    (torch.tensor([[True, False]]), TypeError),
    (torch.zeros(2, 2, dtype=torch.complex64), TypeError),
    (torch.zeros(2), ValueError), (torch.zeros(2, 1, 2), ValueError),
    (torch.empty(0, 2), ValueError), (torch.zeros(2, 3), ValueError),
]


class _DeterministicSampler:
    """CPU-only Ising sampler returning deterministic binary negative samples."""

    def solve(self, ising_matrix):
        rows = np.ones((2, ising_matrix.shape[0]), dtype=np.float32)
        rows[0, :-1] = -1.0
        return rows


class _MinimalAutoEncoder(AutoEncoderBase):
    """Concrete AutoEncoderBase subclass for testing base constructor contracts."""

    def _create_encoder(self):
        return nn.Identity()

    def _create_decoder(self):
        return nn.Identity()

    def forward(self, x):
        return x


def _make_config(**overrides):
    defaults = dict(
        num_latent_units=2, loss_type="bernoulli", dist_beta=1.0,
        kl_beta=0.1, weight_decay=0.01,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_qvae(input_dim=4, latent_dim=2, **config_overrides):
    config_overrides.setdefault("num_latent_units", latent_dim)
    config = _make_config(**config_overrides)
    encoder, decoder = nn.Linear(input_dim, latent_dim), nn.Linear(latent_dim, input_dim)
    with torch.no_grad():
        encoder.weight.fill_(0.2)
        encoder.bias.fill_(0.05)
        decoder.weight.fill_(0.15)
        decoder.bias.fill_(-0.05)
    quad = torch.tensor([[0.0, 0.25], [0.0, 0.0]]) if latent_dim == 2 else None
    bm = BoltzmannMachine(
        latent_dim, quadratic_coef=quad,
        linear_bias=torch.full((latent_dim,), 0.1), device=torch.device("cpu"),
    )
    return QVAE(
        input_dimension=input_dim, activation_fct=None, config=config,
        encoder=encoder, decoder=decoder, bm=bm, sampler=_DeterministicSampler(),
    )


# ---------------------------------------------------------------------------
# Bug 1: QVAE.forward must honor self.dist_beta updates (not config.dist_beta)
# ---------------------------------------------------------------------------


def test_forward_uses_updated_self_dist_beta_for_annealing():
    """Updating model.dist_beta changes forward posterior smoothing immediately."""
    model = _make_qvae(dist_beta=1.0)
    x = torch.full((4, 4), 0.3)

    for scheduled_beta in (2.5, 10.0, 50.0, torch.tensor(75.0)):
        model.dist_beta = scheduled_beta
        torch.manual_seed(0)
        recon_x, posterior, q, zeta = model(x)

        expected = float(
            scheduled_beta.item()
            if isinstance(scheduled_beta, torch.Tensor)
            else scheduled_beta
        )
        assert posterior.smoothing_dist.beta.item() == pytest.approx(expected)
        assert model.config.dist_beta == pytest.approx(1.0)
        for tensor in (recon_x, q, zeta):
            assert torch.isfinite(tensor).all()

    x_large = torch.zeros(128, 4)
    model.dist_beta = 0.5
    torch.manual_seed(7)
    _, _, _, zeta_soft = model(x_large)
    model.dist_beta = 100.0
    torch.manual_seed(7)
    _, _, _, zeta_sharp = model(x_large)
    assert torch.minimum(zeta_sharp, 1.0 - zeta_sharp).mean() < (
        0.1 * torch.minimum(zeta_soft, 1.0 - zeta_soft).mean()
    )


@pytest.mark.parametrize(
    ("bad_beta", "exc_type"),
    [
        (0.0, ValueError), (-2.0, ValueError), (float("nan"), ValueError),
        (float("inf"), ValueError), (float("-inf"), ValueError),
        (True, TypeError), (torch.tensor([1.0, 2.0]), ValueError),
    ],
)
def test_forward_rejects_invalid_mutated_self_dist_beta(bad_beta, exc_type):
    """Mutating model.dist_beta to an invalid value fails fast in forward()."""
    model = _make_qvae(dist_beta=1.0)
    model.dist_beta = bad_beta
    with pytest.raises(exc_type):
        model(torch.zeros(2, 4))


# ---------------------------------------------------------------------------
# Bug 2 (Issue #1694): Exponential / MixtureGeneric / QVAE.posterior beta checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_beta",
    [
        0, 0.0, -0.0, -2.0, float("nan"), float("inf"), float("-inf"),
        1e300, 1e-50, torch.tensor(0.0), torch.tensor(-1.5),
        torch.tensor(float("nan")), torch.tensor(float("inf")),
        torch.tensor(float("-inf")), torch.tensor(1e300, dtype=torch.float64),
        torch.tensor(1e-50, dtype=torch.float64), torch.tensor([1.0]),
        torch.tensor([1.0, 2.0]), torch.empty(0), torch.ones(1, 1),
    ],
)
def test_smoothing_beta_rejects_nonpositive_nonfinite_and_nonscalar_values(bad_beta):
    """Exponential, MixtureGeneric, and QVAE.posterior reject invalid beta values."""
    q, model = torch.zeros(2, 2), _make_qvae()
    for fn in (
        lambda: validate_smoothing_beta(bad_beta),
        lambda: Exponential(bad_beta),
        lambda: MixtureGeneric(q, bad_beta),
        lambda: model.posterior(q, bad_beta),
        lambda: _make_qvae(dist_beta=bad_beta),
    ):
        with pytest.raises(ValueError):
            fn()


@pytest.mark.parametrize(
    "bad_beta",
    [
        True, False, np.bool_(True), torch.tensor(True), 1.0 + 0.0j,
        torch.tensor(1.0 + 0.0j), "1.0", None, [1.0], [1.0, 2.0], (1.0,),
    ],
)
def test_smoothing_beta_rejects_bool_complex_and_non_numeric_types(bad_beta):
    """Boolean, complex, container, and string betas raise TypeError."""
    q, model = torch.zeros(2, 2), _make_qvae()
    for fn in (
        lambda: Exponential(bad_beta),
        lambda: MixtureGeneric(q, bad_beta),
        lambda: model.posterior(q, bad_beta),
        lambda: _make_qvae(dist_beta=bad_beta),
    ):
        with pytest.raises(TypeError):
            fn()


@pytest.mark.parametrize(
    "valid_beta",
    [
        1, 0.5, 10.0, np.float32(2.5), np.float64(3.0), np.int64(4),
        torch.tensor(2.0), torch.tensor(2.0, dtype=torch.float64),
        torch.tensor(3, dtype=torch.int64), torch.tensor(1.5, requires_grad=True),
    ],
)
def test_exponential_and_mixture_accept_valid_positive_scalars_and_preserve_grads(
    valid_beta,
):
    """Valid positive scalars construct finite Exponential/MixtureGeneric outputs."""
    dist = Exponential(valid_beta)
    assert dist.beta.ndim == 0 and dist.beta.dtype == torch.float32
    assert not dist.beta.requires_grad

    zeta = torch.tensor([[0.2, 0.8], [0.5, 0.1]])
    torch.manual_seed(0)
    samples = dist.sample((3, 2))
    assert samples.shape == (3, 2) and torch.isfinite(samples).all()
    assert ((samples >= 0.0) & (samples <= 1.0)).all()
    assert torch.isfinite(dist.pdf(zeta)).all()
    assert torch.isfinite(dist.cdf(zeta)).all()
    assert torch.isfinite(dist.log_pdf(zeta)).all()

    q_logits = torch.tensor([[0.3, -0.4], [-0.2, 0.7]], requires_grad=True)
    mixture = MixtureGeneric(q_logits, valid_beta)
    torch.manual_seed(1)
    reparam = mixture.reparameterize(is_training=True)
    assert reparam.shape == q_logits.shape and torch.isfinite(reparam).all()
    assert torch.isfinite(mixture.log_prob_per_var(zeta)).all()
    assert torch.isfinite(mixture.log_ratio(zeta)).all()

    reparam.sum().backward()
    assert q_logits.grad is not None and torch.isfinite(q_logits.grad).all()
    if isinstance(valid_beta, torch.Tensor) and valid_beta.requires_grad:
        assert valid_beta.grad is None


@pytest.mark.parametrize(("bad_q", "exc_type"), INVALID_LATENT_Q_CASES)
def test_posterior_validates_q_logits_contract(bad_q, exc_type):
    """QVAE.posterior rejects non-tensor, wrong-rank, empty, or wrong-dim q_logits."""
    model = _make_qvae(latent_dim=2)
    with pytest.raises(exc_type):
        model.posterior(bad_q, 1.0)


# ---------------------------------------------------------------------------
# Bug 3: AutoEncoderBase & QVAE constructor validation (zero assert / -O safe)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_input_dim", "exc_type"),
    [
        (None, TypeError), (True, TypeError), (False, TypeError),
        (4.0, TypeError), ("4", TypeError), ([True], TypeError),
        (0, ValueError), (-4, ValueError), ([], ValueError),
        ([4, 0], ValueError), ([4, -1], ValueError),
    ],
)
def test_autoencoder_base_rejects_invalid_input_dimension(bad_input_dim, exc_type):
    """AutoEncoderBase validates input_dimension with explicit exceptions."""
    with pytest.raises(exc_type):
        _MinimalAutoEncoder(input_dimension=bad_input_dim, config=_make_config())


@pytest.mark.parametrize("valid_input_dim", [4, np.int64(4), [4], [4, 8]])
def test_autoencoder_base_accepts_valid_input_dimensions(valid_input_dim):
    """Positive integer scalars and positive integer lists initialize cleanly."""
    model = _MinimalAutoEncoder(input_dimension=valid_input_dim, config=_make_config())
    assert model._input_dimension == 4 and model._latent_dimensions == 2


@pytest.mark.parametrize(
    ("bad_cfg", "exc_type"),
    [
        (None, ValueError),
        (SimpleNamespace(loss_type="mse"), ValueError),
        (SimpleNamespace(num_latent_units=2), ValueError),
        (_make_config(num_latent_units=True), TypeError),
        (_make_config(num_latent_units=False), TypeError),
        (_make_config(num_latent_units=2.5), TypeError),
        (_make_config(num_latent_units=None), TypeError),
        (_make_config(num_latent_units=0), ValueError),
        (_make_config(num_latent_units=-2), ValueError),
        (_make_config(loss_type="l1"), ValueError),
        (_make_config(loss_type=""), ValueError),
        (_make_config(loss_type=None), ValueError),
        (_make_config(loss_type=123), ValueError),
    ],
)
def test_autoencoder_base_rejects_invalid_config(bad_cfg, exc_type):
    """AutoEncoderBase rejects missing or invalid config fields at init time."""
    with pytest.raises(exc_type):
        _MinimalAutoEncoder(input_dimension=4, config=bad_cfg)


@pytest.mark.parametrize("missing_attr", ["dist_beta", "kl_beta", "weight_decay"])
def test_qvae_init_rejects_missing_hyperparameter_attributes(missing_attr):
    """QVAE.__init__ raises ValueError when required config fields are omitted."""
    cfg = _make_config()
    delattr(cfg, missing_attr)
    with pytest.raises(ValueError, match=missing_attr):
        QVAE(
            input_dimension=4, activation_fct=None, config=cfg,
            encoder=nn.Linear(4, 2), decoder=nn.Linear(2, 4),
            bm=BoltzmannMachine(2, device=torch.device("cpu")),
            sampler=_DeterministicSampler(),
        )


@pytest.mark.parametrize("field", ["kl_beta", "weight_decay"])
@pytest.mark.parametrize(("bad_val", "exc_type"), INVALID_NONNEG_SCALAR_CASES)
def test_qvae_init_rejects_invalid_kl_beta_and_weight_decay(field, bad_val, exc_type):
    """QVAE.__init__ validates kl_beta and weight_decay strictly."""
    with pytest.raises(exc_type):
        _make_qvae(**{field: bad_val})


def test_qvae_init_accepts_zero_boundary_weights():
    """Zero kl_beta and weight_decay (int, float, 0-D tensor) are valid."""
    model = _make_qvae(kl_beta=0, weight_decay=torch.tensor(0.0))
    assert model.kl_beta == 0.0 and model.weight_decay == 0.0


def test_constructor_validation_enforced_under_python_optimized_mode():
    """Constructor guards remain active under `python -O` where asserts disappear."""
    script = (
        "from types import SimpleNamespace\n"
        "import torch\n"
        "from kaiwu.torch_plugin import BoltzmannMachine, QVAE\n"
        "if __debug__: raise SystemExit('expected -O mode')\n"
        "def check(fn, exc):\n"
        "    try:\n"
        "        fn()\n"
        "    except exc:\n"
        "        return\n"
        "    raise SystemExit(f'Expected {exc.__name__}')\n"
        "bm = BoltzmannMachine(2, device=torch.device('cpu'))\n"
        "enc, dec = torch.nn.Linear(4, 2), torch.nn.Linear(2, 4)\n"
        "def build(dim=4, **kw):\n"
        "    d = dict(num_latent_units=2, loss_type='mse', dist_beta=1.0, "
        "kl_beta=0.1, weight_decay=0.0)\n"
        "    d.update(kw)\n"
        "    return QVAE(dim, None, SimpleNamespace(**d), encoder=enc, "
        "decoder=dec, bm=bm, sampler=object())\n"
        "check(lambda: build(dim=0), ValueError)\n"
        "check(lambda: build(dim=[]), ValueError)\n"
        "check(lambda: build(num_latent_units=True), TypeError)\n"
        "check(lambda: build(loss_type='l1'), ValueError)\n"
        "check(lambda: build(dist_beta=0.0), ValueError)\n"
        "check(lambda: build(kl_beta=float('nan')), ValueError)\n"
        "check(lambda: build(weight_decay=-1.0), ValueError)\n"
        "print('OPT_OK')\n"
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    result = subprocess.run(
        [sys.executable, "-O", "-c", script],
        capture_output=True, text=True, env=env, check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "OPT_OK" in result.stdout


# ---------------------------------------------------------------------------
# Bug 4: set_dataset_mean / set_extra_state / set_train_bias NaN & shape guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_mean", "exc_type"),
    [
        (float("nan"), ValueError), (float("inf"), ValueError),
        (float("-inf"), ValueError), (torch.tensor([0.2, float("nan"), 0.4, 0.5]), ValueError),
        (torch.zeros(2, 4), ValueError), (torch.zeros(1, 4), ValueError),
        (torch.full((2, 2), 0.25), ValueError), (torch.zeros(3), ValueError),
        (torch.empty(0), ValueError), (True, TypeError),
        (torch.tensor([True, False, True, False]), TypeError),
        (torch.zeros(4, dtype=torch.complex64), TypeError), ("not-a-number", TypeError),
    ],
)
def test_set_dataset_mean_rejects_corrupt_values_and_preserves_existing_state(
    bad_mean, exc_type
):
    """Invalid dataset means raise and leave the previously stored mean intact."""
    model = _make_qvae(input_dim=4)
    initial = torch.tensor([0.1, 0.2, 0.3, 0.4])
    model.set_dataset_mean(initial)
    with pytest.raises(exc_type):
        model.set_dataset_mean(bad_mean)
    torch.testing.assert_close(model._dataset_mean, initial)


@pytest.mark.parametrize(
    "valid_mean",
    [
        None, 0.25, torch.tensor(0.25), torch.tensor([0.25]),
        [0.1, 0.2, 0.3, 0.4], np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64, requires_grad=True),
    ],
)
def test_set_dataset_mean_accepts_valid_inputs_and_preserves_dtype_and_forward(
    valid_mean,
):
    """Valid scalar or 1-D dataset means work across arbitrary batch sizes."""
    model = _make_qvae(input_dim=4)
    model.set_dataset_mean(valid_mean)
    if valid_mean is None:
        assert model._dataset_mean is None
    else:
        assert not model._dataset_mean.requires_grad
        if isinstance(valid_mean, torch.Tensor):
            assert model._dataset_mean.dtype == valid_mean.dtype

    for batch_size in (1, 2, 3):
        recon_x, _, q, zeta = model(torch.zeros(batch_size, 4))
        assert recon_x.shape == (batch_size, 4)
        assert q.shape == (batch_size, 2) and zeta.shape == (batch_size, 2)
        assert torch.isfinite(recon_x).all()


@pytest.mark.parametrize(
    ("bad_mean", "exc_type"),
    [
        (None, TypeError), (True, TypeError),
        (torch.tensor([True, False, True, False]), TypeError),
        (torch.zeros(4, dtype=torch.complex64), TypeError),
        (float("nan"), ValueError), (float("inf"), ValueError),
        (float("-inf"), ValueError), (1e300, ValueError),
        (torch.tensor([0.2, float("nan"), 0.4, 0.5]), ValueError),
        (torch.full((2, 2), 0.25), ValueError), (torch.zeros(1, 4), ValueError),
        (torch.zeros(2, 4), ValueError), (torch.zeros(3), ValueError),
        (torch.empty(0), ValueError),
    ],
)
def test_set_train_bias_rejects_corrupt_values_atomically(bad_mean, exc_type):
    """Invalid train-bias means fail before mutating _train_bias."""
    model = _make_qvae(input_dim=4)
    model.set_train_bias(torch.full((4,), 0.25))
    before = model._train_bias.detach().clone()
    with pytest.raises(exc_type):
        model.set_train_bias(bad_mean)
    torch.testing.assert_close(model._train_bias, before)


@pytest.mark.parametrize(
    ("mean_val", "expected_clipped"),
    [
        (0.5, torch.full((4,), 0.5)),
        (torch.tensor([0.25]), torch.full((4,), 0.25)),
        (
            np.array([-1.0, 0.0, 0.5, 2.0], dtype=np.float32),
            torch.tensor([0.001, 0.001, 0.5, 0.999]),
        ),
    ],
)
def test_set_train_bias_clips_finite_scalars_and_vectors_cleanly(
    mean_val, expected_clipped
):
    """Finite scalars, length-1 vectors, and feature vectors compute exact logits."""
    model = _make_qvae(input_dim=4)
    model.set_train_bias(mean_val)
    expected_bias = -torch.log(1.0 / expected_clipped - 1.0)
    assert torch.isfinite(model._train_bias).all()
    torch.testing.assert_close(model._train_bias, expected_bias)


def test_extra_state_roundtrip_and_corrupted_checkpoint_rejection():
    """Valid extra_state round-trips cleanly while corrupted states fail fast."""
    source, target = _make_qvae(input_dim=4), _make_qvae(input_dim=4)
    source.set_dataset_mean(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    target.load_state_dict(source.state_dict(), strict=True)
    torch.testing.assert_close(target._dataset_mean, source._dataset_mean)

    target.set_extra_state(torch.empty(0))
    assert target._dataset_mean is None

    for bad_state, exc_type in (
        ("not-a-tensor", TypeError),
        (torch.empty(0, 4), ValueError),
        (torch.zeros(2, 4), ValueError),
        (torch.tensor([0.1, float("nan"), 0.3, 0.4]), ValueError),
        (torch.zeros(3), ValueError),
    ):
        with pytest.raises(exc_type):
            target.set_extra_state(bad_state)
        bad_ckpt = source.state_dict()
        bad_ckpt["_extra_state"] = bad_state
        with pytest.raises(exc_type):
            target.load_state_dict(bad_ckpt, strict=True)


# ---------------------------------------------------------------------------
# Bug 5: QVAE.bm_loss validation and gradient/dtype preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("bad_decay", "exc_type"), INVALID_NONNEG_SCALAR_CASES)
def test_bm_loss_rejects_invalid_bm_weight_decay(bad_decay, exc_type):
    """bm_loss rejects negative, non-finite, boolean, and non-scalar decays."""
    model = _make_qvae(latent_dim=2)
    with pytest.raises(exc_type):
        model.bm_loss(torch.zeros(2, 2), bm_weight_decay=bad_decay)


@pytest.mark.parametrize(("bad_q", "exc_type"), INVALID_LATENT_Q_CASES)
def test_bm_loss_rejects_invalid_q_shapes_and_types(bad_q, exc_type):
    """bm_loss rejects non-2D, empty, wrong-dim, and non-numeric q inputs."""
    model = _make_qvae(latent_dim=2)
    with pytest.raises(exc_type):
        model.bm_loss(bad_q, bm_weight_decay=0.0)


@pytest.mark.parametrize("decay", [0.25, torch.tensor(0.5)])
def test_bm_loss_matches_l2_penalty_and_detaches_encoder_gradients(decay):
    """Valid bm_loss adds exact L2 regularization and updates only BM parameters."""
    model = _make_qvae(latent_dim=2)
    q = torch.tensor([[0.4, -0.6], [-0.2, 0.9]], requires_grad=True)

    loss_zero = model.bm_loss(q, bm_weight_decay=0.0)
    loss_reg = model.bm_loss(q, bm_weight_decay=decay)
    decay_val = float(decay.item() if isinstance(decay, torch.Tensor) else decay)
    expected_reg = decay_val * torch.sum(
        model.bm.quadratic_coef**2
    ) + 0.5 * decay_val * torch.sum(model.bm.linear_bias**2)
    assert loss_reg.dtype == torch.float32 and torch.isfinite(loss_reg)
    torch.testing.assert_close(loss_reg - loss_zero, expected_reg)

    loss_reg.backward()
    assert q.grad is None
    assert model.bm.quadratic_coef.grad is not None
    assert model.bm.linear_bias.grad is not None
    assert torch.isfinite(model.bm.quadratic_coef.grad).all()
    assert torch.isfinite(model.bm.linear_bias.grad).all()


# ---------------------------------------------------------------------------
# Bug 6: QVAE.loss empty-batch, shape-mismatch, weight, and autograd contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss_type", ["mse", "bernoulli"])
def test_loss_rejects_empty_batch_without_corrupting_logged_metrics(loss_type):
    """Empty batches raise ValueError instead of returning NaN or overwriting metrics."""
    model = _make_qvae(input_dim=4, latent_dim=2, loss_type=loss_type)
    x_ok = torch.full((2, 4), 0.4)
    recon_ok, post_ok, _, _ = model(x_ok)
    model.loss(x_ok, recon_ok, post_ok)
    prev_recon, prev_kl = model.last_recon_loss.clone(), model.last_kl_loss.clone()

    empty_x = torch.empty(0, 4)
    empty_post = MixtureGeneric(torch.empty(0, 2), 1.0)
    with pytest.raises(ValueError):
        model.loss(empty_x, empty_x, empty_post)

    torch.testing.assert_close(model.last_recon_loss, prev_recon)
    torch.testing.assert_close(model.last_kl_loss, prev_kl)


@pytest.mark.parametrize("loss_type", ["mse", "bernoulli"])
def test_loss_rejects_mismatched_posterior_and_recon_shapes(loss_type):
    """Mismatched batch sizes, feature counts, or latent dimensions raise ValueError."""
    model = _make_qvae(input_dim=4, latent_dim=2, loss_type=loss_type)
    x, recon = torch.full((2, 4), 0.3), torch.zeros(2, 4)
    post_ok = MixtureGeneric(torch.zeros(2, 2), 1.0)

    for bad_args in (
        (x, recon, MixtureGeneric(torch.zeros(7, 2), 1.0)),
        (x, recon, MixtureGeneric(torch.zeros(2, 3), 1.0)),
        (x, recon, MixtureGeneric(torch.zeros(2), 1.0)),
        (x, torch.zeros(3, 4), post_ok),
        (x, torch.zeros(2, 3), post_ok),
        (x, torch.zeros(2, 1, 4), post_ok),
        (torch.zeros(4), recon, post_ok),
        (torch.zeros(2, 5), recon, post_ok),
    ):
        with pytest.raises(ValueError):
            model.loss(*bad_args)


def test_loss_rejects_invalid_types_and_mutated_weights():
    """Invalid argument types and post-init invalid kl_beta/weight_decay fail fast."""
    model = _make_qvae(input_dim=4, latent_dim=2, loss_type="mse")
    x, recon = torch.zeros(2, 4), torch.zeros(2, 4)
    post = MixtureGeneric(torch.zeros(2, 2), 1.0)

    for bad_args in (
        ([[0.0] * 4], recon, post),
        (x, [[0.0] * 4], post),
        (x, recon, None),
        (x, recon, SimpleNamespace(logit_mu=torch.zeros(2, 2))),
    ):
        with pytest.raises(TypeError):
            model.loss(*bad_args)

    for attr in ("kl_beta", "weight_decay"):
        m = _make_qvae(input_dim=4, latent_dim=2, loss_type="mse")
        for bad_val, exc_type in (
            (float("nan"), ValueError), (-0.5, ValueError), (True, TypeError),
        ):
            setattr(m, attr, bad_val)
            with pytest.raises(exc_type):
                m.loss(x, recon, post)


@pytest.mark.parametrize("loss_type", ["mse", "bernoulli"])
@pytest.mark.parametrize("input_shape", [(3, 4), (3, 1, 2, 2)])
def test_loss_preserves_gradients_dtype_and_multidim_batch_inputs(
    loss_type, input_shape
):
    """Valid 2-D and image-shaped 4-D batches preserve finite gradients and dtypes."""
    model = _make_qvae(input_dim=4, latent_dim=2, loss_type=loss_type)
    torch.manual_seed(42)
    x = torch.full(input_shape, 0.4, dtype=torch.float32)
    recon_x, posterior, _, _ = model(x)

    total_loss = model.loss(x, recon_x, posterior)
    assert total_loss.ndim == 0 and total_loss.dtype == torch.float32
    assert torch.isfinite(total_loss)
    assert math.isfinite(model.last_recon_loss.item())
    assert math.isfinite(model.last_kl_loss.item())
    assert not model.last_recon_loss.requires_grad
    assert not model.last_kl_loss.requires_grad

    total_loss.backward()
    for param in model.parameters():
        assert param.grad is not None and param.grad.dtype == torch.float32
        assert torch.isfinite(param.grad).all()

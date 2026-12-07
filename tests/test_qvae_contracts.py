"""Mathematical and boundary contract tests for ``AutoEncoderBase`` and ``QVAE``.

Every case runs purely on CPU with explicit ``torch.device("cpu")`` tensors,
deterministic mock samplers, and RNG isolation via ``torch.random.fork_rng``.
The suite verifies constructor and configuration validation, factory precedence
and ``sampler_type`` resolution, ``set_train_bias`` logit/clamping behavior,
``posterior`` reparameterization and implicit gradients, ``forward`` reshaping
and centering/bias paths, ``energy`` threshold Hamiltonian evaluation, exact
``loss`` decomposition/gradients, and ``bm_loss`` detachment/regularization.
"""

import itertools
import math
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from kaiwu.torch_plugin import BoltzmannMachine, QVAE, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.qvae import AutoEncoderBase
from kaiwu.torch_plugin.qvae_dist_util import MixtureGeneric

CPU_DEVICE = torch.device("cpu")


class _EnumeratingSampler:
    """Deterministic sampler returning all 2^N binary states in Ising gauge."""

    def __init__(self) -> None:
        self.received_matrices: List[np.ndarray] = []

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Record ``ising_mat`` and return every spin assignment with +1 gauge."""
        self.received_matrices.append(np.array(ising_mat, copy=True))
        num_vars = ising_mat.shape[0] - 1
        spins = np.array(
            list(itertools.product((-1.0, 1.0), repeat=num_vars)),
            dtype=np.float32,
        )
        return np.column_stack([spins, np.ones(len(spins), dtype=np.float32)])

    def call_count(self) -> int:
        """Return the number of ``solve`` calls."""
        return len(self.received_matrices)


class _DummyAutoEncoder(AutoEncoderBase):
    """Minimal concrete AutoEncoderBase subclass for base contract tests."""

    def _create_encoder(self) -> nn.Module:
        return nn.Linear(4, 2)

    def _create_decoder(self) -> nn.Module:
        return nn.Linear(2, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _TrackingQVAE(QVAE):
    """QVAE subclass counting which factory methods are invoked."""

    def __init__(self, *args, **kwargs) -> None:
        self.factory_calls: Dict[str, int] = {
            "encoder": 0,
            "decoder": 0,
            "bm": 0,
            "sampler": 0,
        }
        self.seen_sampler_types: List[str] = []
        super().__init__(*args, **kwargs)

    def _create_encoder(self) -> nn.Module:
        self.factory_calls["encoder"] += 1
        return nn.Linear(4, 4, device=CPU_DEVICE)

    def _create_decoder(self) -> nn.Module:
        self.factory_calls["decoder"] += 1
        return nn.Linear(4, 4, device=CPU_DEVICE)

    def _create_bm(self) -> nn.Module:
        self.factory_calls["bm"] += 1
        return BoltzmannMachine(4, device=CPU_DEVICE)

    def _create_sampler(self, sampler_type: str) -> object:
        self.factory_calls["sampler"] += 1
        self.seen_sampler_types.append(sampler_type)
        return _EnumeratingSampler()


class _MinimalCustomBM(nn.Module):
    """Minimal BM without quadratic_coef/linear_bias attributes for duck-typing."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32, device=CPU_DEVICE))

    def forward(self, s_all: torch.Tensor) -> torch.Tensor:
        """Return a simple linear energy in ``scale``."""
        return self.scale * s_all.sum(dim=1)

    def objective(self, s_pos: torch.Tensor, s_neg: torch.Tensor) -> torch.Tensor:
        """Return positive-minus-negative mean energy."""
        return self(s_pos).mean() - self(s_neg).mean()

    def sample(self, _sampler: object) -> torch.Tensor:
        """Return fixed binary negative samples on CPU."""
        return torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32, device=CPU_DEVICE)


def _make_config(
    num_latent_units: int = 4,
    loss_type: str = "bernoulli",
    dist_beta: float = 2.0,
    kl_beta: float = 0.25,
    weight_decay: float = 0.05,
) -> SimpleNamespace:
    """Create a standard QVAE configuration namespace."""
    return SimpleNamespace(
        num_latent_units=num_latent_units,
        loss_type=loss_type,
        dist_beta=dist_beta,
        kl_beta=kl_beta,
        weight_decay=weight_decay,
    )


def _make_bm(bm_kind: str) -> nn.Module:
    """Create a deterministic 4-node BoltzmannMachine or 2x2 RBM on CPU."""
    if bm_kind == "full_bm":
        quad = torch.tensor(
            [
                [0.0, 0.2, -0.1, 0.3],
                [0.0, 0.0, 0.25, -0.2],
                [0.0, 0.0, 0.0, 0.15],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        bias = torch.tensor([0.1, -0.2, 0.3, -0.15], dtype=torch.float32)
        return BoltzmannMachine(4, quadratic_coef=quad, linear_bias=bias, device=CPU_DEVICE)
    quad_rbm = torch.tensor([[0.3, -0.2], [0.15, 0.4]], dtype=torch.float32)
    bias_rbm = torch.tensor([0.1, -0.2, 0.25, -0.1], dtype=torch.float32)
    return RestrictedBoltzmannMachine(
        2, 2, quadratic_coef=quad_rbm, linear_bias=bias_rbm, device=CPU_DEVICE
    )


def _make_qvae_model(
    bm_kind: str = "full_bm",
    loss_type: str = "bernoulli",
    kl_beta: float = 0.25,
    weight_decay: float = 0.05,
) -> _TrackingQVAE:
    """Build a deterministic 4->4 QVAE with linear encoder/decoder on CPU."""
    encoder = nn.Linear(4, 4, device=CPU_DEVICE)
    decoder = nn.Linear(4, 4, device=CPU_DEVICE)
    with torch.no_grad():
        encoder.weight.copy_(
            torch.tensor(
                [
                    [0.4, -0.2, 0.1, 0.3],
                    [-0.3, 0.5, 0.2, -0.1],
                    [0.2, 0.1, -0.4, 0.6],
                    [0.1, -0.5, 0.3, 0.2],
                ],
                dtype=torch.float32,
            )
        )
        encoder.bias.copy_(torch.tensor([0.1, -0.2, 0.05, -0.15], dtype=torch.float32))
        decoder.weight.copy_(
            torch.tensor(
                [
                    [0.3, 0.1, -0.2, 0.2],
                    [-0.1, 0.4, 0.2, -0.3],
                    [0.2, -0.2, 0.5, 0.1],
                    [-0.3, 0.2, 0.1, 0.4],
                ],
                dtype=torch.float32,
            )
        )
        decoder.bias.copy_(torch.tensor([-0.1, 0.2, -0.05, 0.15], dtype=torch.float32))
    cfg = _make_config(
        num_latent_units=4,
        loss_type=loss_type,
        dist_beta=2.0,
        kl_beta=kl_beta,
        weight_decay=weight_decay,
    )
    return _TrackingQVAE(
        input_dimension=4,
        activation_fct=nn.ReLU(),
        config=cfg,
        encoder=encoder,
        decoder=decoder,
        bm=_make_bm(bm_kind),
        sampler=_EnumeratingSampler(),
    )


def test_autoencoder_base_input_config_and_extra_state_validation() -> None:
    """AutoEncoderBase validates dimensions, config fields, extra state, and repr."""
    cfg = _make_config(num_latent_units=3, loss_type="mse")
    model = _DummyAutoEncoder(input_dimension=[5, 7], config=cfg)
    assert repr(model)

    for bad_dim in (0, -3, []):
        with pytest.raises(AssertionError):
            _DummyAutoEncoder(input_dimension=bad_dim, config=cfg)

    with pytest.raises(AssertionError, match="Config not defined"):
        _DummyAutoEncoder(input_dimension=4, config=None)

    with pytest.raises(AssertionError, match="Latent dimension must be >0"):
        _DummyAutoEncoder(
            input_dimension=4, config=SimpleNamespace(num_latent_units=0, loss_type="mse")
        )

    with pytest.raises(AssertionError, match="loss_type"):
        _DummyAutoEncoder(input_dimension=4, config=SimpleNamespace(num_latent_units=2))

    for bad_state in (0.5, None, "invalid"):
        with pytest.raises(TypeError, match="must be a tensor"):
            model.set_extra_state(bad_state)


def test_qvae_partial_injection_factory_precedence_and_sampler_type_resolution() -> None:
    """Supplied components skip factories while missing ones invoke them."""
    cfg = _make_config(num_latent_units=4, loss_type="mse")
    cfg.sampler_type = "cim"
    custom_enc = nn.Linear(4, 4, device=CPU_DEVICE)
    custom_bm = _make_bm("rbm")

    partial_model = _TrackingQVAE(
        input_dimension=4,
        activation_fct=None,
        config=cfg,
        encoder=custom_enc,
        bm=custom_bm,
    )
    assert partial_model.encoder is custom_enc
    assert partial_model.bm is custom_bm
    assert partial_model.factory_calls == {
        "encoder": 0,
        "decoder": 1,
        "bm": 0,
        "sampler": 1,
    }
    assert partial_model.sampler_type == "cim"
    assert partial_model.seen_sampler_types == ["cim"]

    explicit_sampler_model = _TrackingQVAE(
        input_dimension=4,
        activation_fct=None,
        config=cfg,
        sampler_type="custom_sa",
    )
    assert explicit_sampler_model.sampler_type == "custom_sa"
    assert explicit_sampler_model.seen_sampler_types == ["custom_sa"]

    default_cfg = _make_config(num_latent_units=4, loss_type="mse")
    default_model = _TrackingQVAE(input_dimension=4, activation_fct=None, config=default_cfg)
    assert default_model.sampler_type == "sa"
    assert default_model.seen_sampler_types == ["sa"]


def test_set_train_bias_logit_formula_clamping_and_shape_validation() -> None:
    """set_train_bias computes clipped inverse-sigmoid logits and stays non-trainable."""
    model = _make_qvae_model()
    buffers = dict(model.named_buffers())
    assert "_train_bias" in buffers
    assert "_train_bias" not in dict(model.named_parameters())

    model.set_train_bias(torch.tensor([[0.2, 0.5, 0.8, 0.25]], dtype=torch.float32))
    expected_logits = torch.tensor(
        [
            -math.log(1.0 / 0.2 - 1.0),
            0.0,
            -math.log(1.0 / 0.8 - 1.0),
            -math.log(1.0 / 0.25 - 1.0),
        ],
        dtype=torch.float32,
        device=CPU_DEVICE,
    )
    torch.testing.assert_close(buffers["_train_bias"], expected_logits, rtol=1e-6, atol=1e-6)

    # Extreme means clamp to [0.001, 0.999], keeping train bias finite.
    model.set_train_bias(torch.tensor([-0.5, 0.0, 1.0, 2.0], dtype=torch.float32))
    clamped_low = -math.log(1.0 / 0.001 - 1.0)
    clamped_high = -math.log(1.0 / 0.999 - 1.0)
    expected_clamped = torch.tensor(
        [clamped_low, clamped_low, clamped_high, clamped_high],
        dtype=torch.float32,
        device=CPU_DEVICE,
    )
    assert torch.all(torch.isfinite(buffers["_train_bias"]))
    torch.testing.assert_close(buffers["_train_bias"], expected_clamped, rtol=1e-6, atol=1e-6)

    model.set_train_bias(0.25)
    expected_scalar = torch.full(
        (4,), -math.log(3.0), dtype=torch.float32, device=CPU_DEVICE
    )
    torch.testing.assert_close(buffers["_train_bias"], expected_scalar, rtol=1e-6, atol=1e-6)

    for bad_mean in ([0.5, 0.5], torch.ones(5)):
        with pytest.raises(ValueError, match="Dataset mean"):
            model.set_train_bias(bad_mean)


def test_posterior_reparameterization_determinism_and_logit_gradients() -> None:
    """posterior() builds MixtureGeneric and propagates nonzero gradients to logits."""
    model = _make_qvae_model()
    logits = torch.tensor(
        [[0.4, -0.7, 1.2, -0.1], [-0.5, 0.2, 0.0, 0.8]],
        dtype=torch.float32,
        device=CPU_DEVICE,
        requires_grad=True,
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        posterior_a, zeta_a = model.posterior(logits, beta=3.5)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        _, zeta_b = model.posterior(logits, beta=3.5)

    assert isinstance(posterior_a, MixtureGeneric)
    assert posterior_a.smoothing_dist.beta.item() == pytest.approx(3.5)
    assert torch.equal(zeta_a, zeta_b)
    assert zeta_a.shape == logits.shape
    assert zeta_a.requires_grad

    grad_logits = torch.autograd.grad(zeta_a.sum(), logits)[0]
    assert torch.all(torch.isfinite(grad_logits))
    assert torch.any(grad_logits.abs() > 1e-6)


def test_forward_reshaping_centering_bias_and_gradient_flow() -> None:
    """forward() flattens 3D inputs, isolates Bernoulli vs MSE centering, and routes grads."""
    inputs_3d = torch.tensor(
        [[[0.8, 0.2], [0.6, 0.4]], [[0.1, 0.9], [0.3, 0.7]]],
        dtype=torch.float32,
        device=CPU_DEVICE,
        requires_grad=True,
    )
    mean_vec = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float32, device=CPU_DEVICE)

    # Bernoulli mode: subtract mean before encoder, add _train_bias after decoder.
    bern_model = _make_qvae_model(loss_type="bernoulli")
    bern_model.set_dataset_mean(mean_vec)
    bern_model.set_train_bias(mean_vec)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        recon_bern, _, q_bern, zeta_bern = bern_model(inputs_3d)

    expected_q_bern = bern_model.encoder(inputs_3d.detach().view(-1, 4) - mean_vec)
    expected_recon_bern = bern_model.decoder(zeta_bern.detach()) + dict(
        bern_model.named_buffers()
    )["_train_bias"]
    torch.testing.assert_close(q_bern, expected_q_bern, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(recon_bern, expected_recon_bern, rtol=1e-6, atol=1e-6)

    recon_bern.sum().backward()
    assert inputs_3d.grad is not None and torch.any(inputs_3d.grad.abs() > 0)
    assert bern_model.encoder.weight.grad is not None
    assert bern_model.decoder.weight.grad is not None

    # MSE mode: bypass both centering and _train_bias even when _dataset_mean is set.
    mse_model = _make_qvae_model(loss_type="mse")
    mse_model.set_dataset_mean(mean_vec)
    mse_model.set_train_bias(mean_vec)
    inputs_mse = inputs_3d.detach().clone().requires_grad_(True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        recon_mse, _, q_mse, zeta_mse = mse_model(inputs_mse)

    expected_q_mse = mse_model.encoder(inputs_mse.detach().view(-1, 4))
    expected_recon_mse = mse_model.decoder(zeta_mse.detach())
    torch.testing.assert_close(q_mse, expected_q_mse, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(recon_mse, expected_recon_mse, rtol=1e-6, atol=1e-6)


def test_unsupported_loss_type_rejected_across_forward_energy_and_loss() -> None:
    """Unsupported loss_type raises ValueError across forward, energy, and loss."""
    model = _make_qvae_model(loss_type="huber")
    inputs = torch.zeros(2, 4, dtype=torch.float32, device=CPU_DEVICE)
    logits = torch.zeros(2, 4, dtype=torch.float32, device=CPU_DEVICE)

    with pytest.raises(ValueError, match="Unsupported loss type"):
        model(inputs)
    with pytest.raises(ValueError, match="Unsupported loss type"):
        model.energy(inputs)
    with pytest.raises(ValueError, match="Unsupported loss type"):
        model.loss(inputs, inputs, MixtureGeneric(logits, 2.0))


@pytest.mark.parametrize("bm_kind", ["full_bm", "rbm"])
@pytest.mark.parametrize("loss_type", ["bernoulli", "mse"])
def test_energy_exact_binary_threshold_hamiltonian(bm_kind: str, loss_type: str) -> None:
    """energy() thresholds encoder logits strictly via (q > 0).float() and calls bm()."""
    encoder = nn.Identity()
    decoder = nn.Identity()
    bm = _make_bm(bm_kind)
    cfg = _make_config(num_latent_units=4, loss_type=loss_type)
    model = _TrackingQVAE(
        input_dimension=4,
        activation_fct=None,
        config=cfg,
        encoder=encoder,
        decoder=decoder,
        bm=bm,
        sampler=_EnumeratingSampler(),
    )
    mean_vec = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32, device=CPU_DEVICE)
    model.set_dataset_mean(mean_vec)

    # Include exact 0.5 so Bernoulli centering yields 0.0 (strict > 0 -> 0.0) while MSE gives 1.0.
    inputs_3d = torch.tensor(
        [[[0.5, 1.0], [0.2, 0.8]], [[0.6, 0.4], [0.5, 0.0]]],
        dtype=torch.float32,
        device=CPU_DEVICE,
    )
    flat = inputs_3d.view(-1, 4)
    shifted = flat - mean_vec if loss_type == "bernoulli" else flat
    expected = bm((shifted > 0).float())

    actual = model.energy(inputs_3d)
    actual_explicit = model.energy(inputs_3d, loss_type=loss_type)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual_explicit, expected, rtol=1e-6, atol=1e-6)

    wrong_type = "mse" if loss_type == "bernoulli" else "bernoulli"
    with pytest.raises(ValueError, match="loss_type must match"):
        model.energy(inputs_3d, loss_type=wrong_type)


@pytest.mark.parametrize("bm_kind", ["full_bm", "rbm"])
@pytest.mark.parametrize("loss_type", ["mse", "bernoulli"])
def test_loss_exact_decomposition_and_gradients_with_rbm_and_full_bm(
    bm_kind: str,
    loss_type: str,
) -> None:
    """loss() matches exact recon + kl_beta*kl + wd and matches manual autograd."""
    model = _make_qvae_model(
        bm_kind=bm_kind, loss_type=loss_type, kl_beta=0.35, weight_decay=0.08
    )
    inputs = torch.tensor(
        [[0.2, 0.8, 0.4, 0.6], [0.9, 0.1, 0.7, 0.3], [0.5, 0.5, 0.2, 0.8]],
        dtype=torch.float32,
        device=CPU_DEVICE,
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        recon_x, posterior, q_logits, _ = model(inputs)

    total_loss = model.loss(inputs, recon_x, posterior)

    # Independent closed-form computation using all 16 enumerated states.
    if loss_type == "mse":
        exp_recon = F.mse_loss(recon_x, inputs, reduction="sum") / inputs.size(0)
    else:
        prob = torch.sigmoid(recon_x)
        exp_recon = -(
            inputs * torch.log(prob) + (1.0 - inputs) * torch.log1p(-prob)
        ).sum() / inputs.size(0)

    q_prob = torch.sigmoid(q_logits)
    exp_entropy = -(
        q_prob * torch.log(q_prob) + (1.0 - q_prob) * torch.log1p(-q_prob)
    ).sum(dim=1).mean()
    all_states = torch.tensor(
        list(itertools.product((0.0, 1.0), repeat=4)),
        dtype=torch.float32,
        device=CPU_DEVICE,
    )
    exp_cross = model.bm(q_prob).mean() - model.bm(all_states).mean()
    exp_kl = exp_cross - exp_entropy
    exp_wd = 0.08 * (
        torch.sum(model.bm.quadratic_coef**2) + 0.5 * torch.sum(model.bm.linear_bias**2)
    )
    exp_total = exp_recon + 0.35 * exp_kl + exp_wd

    assert model.last_recon_loss is not None and not model.last_recon_loss.requires_grad
    assert model.last_kl_loss is not None and not model.last_kl_loss.requires_grad
    torch.testing.assert_close(model.last_recon_loss, exp_recon.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(model.last_kl_loss, exp_kl.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(total_loss, exp_total, rtol=1e-5, atol=1e-5)

    params = tuple(model.parameters())
    actual_grads = torch.autograd.grad(total_loss, params, retain_graph=True)
    expected_grads = torch.autograd.grad(exp_total, params)
    for actual_g, expected_g in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_g, expected_g, rtol=1e-5, atol=1e-5)


def test_loss_zero_kl_beta_zero_wd_and_custom_bm_without_coef_attrs() -> None:
    """Zero kl_beta/weight_decay and minimal custom BMs work cleanly in loss()."""
    model = _make_qvae_model(bm_kind="rbm", loss_type="mse", kl_beta=0.0, weight_decay=0.0)
    inputs = torch.tensor([[0.3, 0.7, 0.1, 0.9]], dtype=torch.float32, device=CPU_DEVICE)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        recon_x, posterior, _, _ = model(inputs)
    total = model.loss(inputs, recon_x, posterior)

    assert model.last_recon_loss is not None
    assert model.last_kl_loss is not None
    torch.testing.assert_close(total, model.last_recon_loss, rtol=1e-6, atol=1e-6)

    custom_bm = _MinimalCustomBM()
    cfg = _make_config(num_latent_units=2, loss_type="mse", kl_beta=0.5, weight_decay=0.2)
    custom_qvae = _TrackingQVAE(
        input_dimension=4,
        activation_fct=None,
        config=cfg,
        encoder=nn.Linear(4, 2, device=CPU_DEVICE),
        decoder=nn.Linear(2, 4, device=CPU_DEVICE),
        bm=custom_bm,
        sampler=object(),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(52)
        recon_c, post_c, _, _ = custom_qvae(inputs)
    loss_c = custom_qvae.loss(inputs, recon_c, post_c)
    assert custom_qvae.last_recon_loss is not None
    assert custom_qvae.last_kl_loss is not None
    expected_c = custom_qvae.last_recon_loss + 0.5 * custom_qvae.last_kl_loss
    torch.testing.assert_close(loss_c, expected_c, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("bm_kind", ["full_bm", "rbm"])
@pytest.mark.parametrize("bm_wd", [0.0, 0.15])
def test_bm_loss_detaches_encoder_logits_and_matches_exact_objective(
    bm_kind: str,
    bm_wd: float,
) -> None:
    """bm_loss detaches q, matches bm.objective + L2 wd, and trains BM parameters."""
    model = _make_qvae_model(bm_kind=bm_kind, loss_type="bernoulli")
    q_logits = torch.tensor(
        [[0.6, -0.4, 1.1, -0.2], [-0.8, 0.3, 0.2, 0.9]],
        dtype=torch.float32,
        device=CPU_DEVICE,
        requires_grad=True,
    )
    loss_val = model.bm_loss(q_logits, bm_weight_decay=bm_wd)

    all_states = torch.tensor(
        list(itertools.product((0.0, 1.0), repeat=4)),
        dtype=torch.float32,
        device=CPU_DEVICE,
    )
    q_prob = torch.sigmoid(q_logits.detach())
    expected = model.bm.objective(q_prob, all_states)
    if bm_wd > 0.0:
        expected = expected + bm_wd * torch.sum(model.bm.quadratic_coef**2)
        expected = expected + 0.5 * bm_wd * torch.sum(model.bm.linear_bias**2)

    torch.testing.assert_close(loss_val, expected, rtol=1e-5, atol=1e-5)

    loss_val.backward()
    assert q_logits.grad is None
    assert model.bm.quadratic_coef.grad is not None
    assert model.bm.linear_bias.grad is not None

    expected_w_grad = torch.autograd.grad(expected, model.bm.quadratic_coef, retain_graph=True)[0]
    expected_b_grad = torch.autograd.grad(expected, model.bm.linear_bias)[0]
    torch.testing.assert_close(model.bm.quadratic_coef.grad, expected_w_grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(model.bm.linear_bias.grad, expected_b_grad, rtol=1e-5, atol=1e-5)


def test_bm_loss_supports_custom_bm_without_weight_attributes() -> None:
    """bm_loss skips L2 regularization gracefully when BM lacks coef attributes."""
    custom_bm = _MinimalCustomBM()
    cfg = _make_config(num_latent_units=2, loss_type="mse")
    model = _TrackingQVAE(
        input_dimension=4,
        activation_fct=None,
        config=cfg,
        encoder=nn.Linear(4, 2, device=CPU_DEVICE),
        decoder=nn.Linear(2, 4, device=CPU_DEVICE),
        bm=custom_bm,
        sampler=object(),
    )
    q_logits = torch.tensor([[0.5, -0.5]], dtype=torch.float32, device=CPU_DEVICE)
    loss_val = model.bm_loss(q_logits, bm_weight_decay=0.5)
    expected = custom_bm.objective(torch.sigmoid(q_logits), custom_bm.sample(None))
    torch.testing.assert_close(loss_val, expected, rtol=1e-6, atol=1e-6)
    loss_val.backward()
    assert custom_bm.scale.grad is not None

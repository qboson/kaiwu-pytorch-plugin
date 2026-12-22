"""Tests for the KPP-native probabilistic forecasting example."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ROOT = ROOT / "example" / "gpu_demand_forecasting"
if str(EXAMPLE_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_ROOT))

from kaiwu.torch_plugin import RestrictedBoltzmannMachine  # noqa: E402

from gpu_forecasting import baselines, calibration, data, encoding, forecasting  # noqa: E402
from gpu_forecasting import metrics, sampling, training  # noqa: E402
from gpu_forecasting.config import (  # noqa: E402
    BITS_PER_HORIZON,
    DEFAULT_CONFIG,
    FIXED_CENTER_RADIUS,
    GPU_ORDER,
    GPU_PROFILES,
    HORIZONS,
    NEGATIVE_STATES,
    POSITIVE_STATES,
    STATES_PER_HORIZON,
    VISIBLE_DIM,
    ZERO_STATE,
    Config,
    ModelConfig,
    SamplingConfig,
    TrainingConfig,
    condition_dim_for_window,
)
from gpu_forecasting.model import ConditionalRBM  # noqa: E402
import run_demo as run_demo_module  # noqa: E402
from run_demo import _build_config, build_parser, run_demo  # noqa: E402


def _small_config() -> Config:
    return dataclasses.replace(
        DEFAULT_CONFIG,
        data=dataclasses.replace(
            DEFAULT_CONFIG.data,
            max_train_origins=128,
            max_validation_origins=8,
            max_test_origins=4,
        ),
        training=dataclasses.replace(
            DEFAULT_CONFIG.training,
            epochs=1,
            batch_size=64,
            k=2,
        ),
        sampling=dataclasses.replace(
            DEFAULT_CONFIG.sampling,
            n_chains=4,
            samples_per_chain=4,
            burn_in=4,
            thinning=1,
        ),
        calibration=dataclasses.replace(
            DEFAULT_CONFIG.calibration,
            min_fit_pits=16,
        ),
    )


def _make_arrays(seed: int, condition_dim: int = 5, scale: float = 0.15):
    rng = np.random.default_rng(seed)
    return {
        "W": rng.normal(0.0, scale, size=(28, 8)),
        "a": rng.normal(0.0, scale, size=28),
        "b": rng.normal(0.0, scale, size=8),
        "U": rng.normal(0.0, scale, size=(28, condition_dim)),
        "V": rng.normal(0.0, scale, size=(8, condition_dim)),
    }


def _make_model(arrays: dict, dtype=torch.float64, condition_dim: int | None = None):
    dim = arrays["U"].shape[1] if condition_dim is None else condition_dim
    return ConditionalRBM(
        28,
        8,
        dim,
        quadratic_coef=torch.tensor(arrays["W"], dtype=dtype),
        linear_bias=torch.tensor(
            np.concatenate([arrays["a"], arrays["b"]]), dtype=dtype
        ),
        visible_condition_coef=torch.tensor(arrays["U"], dtype=dtype),
        hidden_condition_coef=torch.tensor(arrays["V"], dtype=dtype),
        device=torch.device("cpu"),
    )


def _small_model():
    arrays = _make_arrays(17, condition_dim=3)
    model = ConditionalRBM(
        2,
        2,
        1,
        quadratic_coef=torch.tensor([[0.25, -0.15], [-0.10, 0.20]], dtype=torch.float64),
        linear_bias=torch.tensor([0.10, -0.05, 0.06, -0.08], dtype=torch.float64),
        visible_condition_coef=torch.tensor([[0.12], [-0.09]], dtype=torch.float64),
        hidden_condition_coef=torch.tensor([[-0.07], [0.11]], dtype=torch.float64),
        device=torch.device("cpu"),
    )
    return model


class FakeIsingSampler:
    """Minimal KPP sampler.solve(matrix) test double; never calls a real SDK."""

    def __init__(self, spins):
        self.spins = np.asarray(spins)
        self.matrices = []

    def solve(self, matrix):
        self.matrices.append(np.asarray(matrix).copy())
        return self.spins


# ---------------------------------------------------------------------------
# Configuration, encoding, data
# ---------------------------------------------------------------------------


def test_config_single_source_and_causal_splits():
    assert tuple(GPU_PROFILES) == GPU_ORDER
    expected_windows = {
        "A10-P01": 24,
        "A100-P00": 12,
        "A800-P00": 12,
        "GPU1-P00": 12,
        "GPU2-P01": 24,
        "H800-P00": 12,
    }
    for name, window in expected_windows.items():
        profile = GPU_PROFILES[name]
        assert profile.window == window
        assert profile.condition_dim == 18 * window + 11
        if window == 24:
            assert profile.condition_dim == 443
        else:
            assert profile.condition_dim == 227
    cfg = DEFAULT_CONFIG
    assert cfg.gpu == "A100-P00"
    assert cfg.condition_dim == cfg.profile.condition_dim == 227
    assert condition_dim_for_window(12) == 227
    assert condition_dim_for_window(24) == 443
    # Geometry is fixed in one authoritative module config, not duplicated as
    # independently editable model fields.
    assert (HORIZONS, BITS_PER_HORIZON, VISIBLE_DIM) == (4, 7, 28)
    assert STATES_PER_HORIZON == 128
    assert ZERO_STATE == 64
    assert (NEGATIVE_STATES, POSITIVE_STATES) == (64, 63)
    assert FIXED_CENTER_RADIUS == 16
    assert cfg.model.visible_dim == VISIBLE_DIM == 28
    assert not hasattr(cfg.model, "bits_per_horizon")
    assert not hasattr(cfg.model, "states_per_horizon")
    assert not hasattr(cfg.model, "zero_state")
    assert not hasattr(cfg.model, "fixed_center_radius")
    with pytest.raises(TypeError):
        ModelConfig(bits_per_horizon=6)
    with pytest.raises(TypeError):
        ModelConfig(fixed_center_radius=1)
    with pytest.raises(ValueError):
        ModelConfig(hidden_dim=0)
    with pytest.raises(ValueError):
        ModelConfig(init_scale=float("nan"))
    with pytest.raises(ValueError):
        dataclasses.replace(cfg, gpu="UNKNOWN")
    assert cfg.data.validation_start_origin > (
        cfg.data.train_end_origin + HORIZONS
    )
    assert cfg.data.test_start_origin > (
        cfg.data.validation_end_origin + HORIZONS
    )


def test_gray_mapping_and_ddah_codec():
    assert encoding.gray_inverse_xor(encoding.physical_to_gray_table()).tolist() == list(
        range(128)
    )
    assert encoding.gray_to_physical(encoding.physical_to_gray(np.array([0, 63, 64, 65, 127]))).tolist() == [0, 63, 64, 65, 127]
    rng = np.random.default_rng(12)
    residuals = rng.normal(0.0, 40.0, size=(120, 4))
    residuals[0] = [-100.0, -100.0, -100.0, -100.0]
    residuals[1] = [100.0, 100.0, 100.0, 100.0]
    codec = encoding.construct_ddah(residuals)
    assert codec.centres.shape == (4, 128)
    assert np.array_equal(codec.centres[:, 64], np.zeros(4, dtype=np.int64))
    for h in range(4):
        assert np.all(np.diff(codec.centres[h]) > 0)
        assert int(np.sum(codec.centres[h] < 0)) == 64
        assert int(np.sum(codec.centres[h] > 0)) == 63
        assert np.all(np.isin(np.arange(-16, 17), codec.centres[h]))
    encoded = codec.encode_residuals(residuals[:8])
    assert encoded["bits"].shape == (8, 28)
    assert np.array_equal(encoding.gray_bits_to_codes(encoded["bits"]), encoded["codes"])
    decoded = codec.decode_demand(encoded["codes"], anchor=3.0)
    assert decoded.shape == (8, 4)
    assert np.all(decoded >= 0.0)
    atoms = codec.physical_atoms(3.0)
    assert atoms.shape == (4, 128)
    # Negative residuals clamp to zero and therefore create duplicate atoms.
    assert np.any(atoms[0] == 0.0)
    with pytest.raises(encoding.EncodingError):
        encoding.construct_ddah(np.zeros((5, 4)))
    with pytest.raises(encoding.EncodingError):
        encoding.gray_bits_to_codes(np.zeros((2, 27)))


def test_synthetic_data_shapes_standardizer_and_temporal_split():
    cfg = _small_config()
    prepared = data.prepare_synthetic_data(cfg)
    series = prepared.series
    assert series.target.shape == (cfg.data.total_hours, 6)
    assert series.submitted_gcu.shape == series.target.shape
    assert series.submitted_count.shape == series.target.shape
    assert series.active_gcu.shape == series.target.shape
    assert series.calendar.shape == (cfg.data.total_hours, 5)
    for array in (
        series.target,
        series.submitted_gcu,
        series.submitted_count,
        series.active_gcu,
        series.calendar,
    ):
        assert np.all(np.isfinite(array))
    for array in (series.target, series.submitted_gcu, series.submitted_count, series.active_gcu):
        assert np.all(array >= 0.0)
    assert prepared.train.conditions.shape[1] == cfg.condition_dim
    assert prepared.train.bits.shape == (prepared.train.origins.size, 28)
    assert prepared.validation.bits.shape == (prepared.validation.origins.size, 28)
    assert prepared.test.bits.shape == (prepared.test.origins.size, 28)

    raw_train = np.stack(
        [
            data.build_condition(
                series, int(origin), prepared.profile.name, prepared.profile.window
            )
            for origin in prepared.train.origins
        ]
    )
    refit = data.ConditionPreprocessor(prepared.profile.window).fit(raw_train)
    np.testing.assert_allclose(prepared.preprocessor.window_means, refit.window_means)
    np.testing.assert_allclose(prepared.preprocessor.target_stds, refit.target_stds)
    # Condition transforms are fitted on train only: changing validation raw
    # data must not alter the preprocessor's parameters.
    assert prepared.preprocessor.window_stds is not None
    assert prepared.train.origins.max() + HORIZONS < prepared.validation.origins.min()
    assert prepared.validation.origins.max() + HORIZONS < prepared.test.origins.min()
    assert np.intersect1d(prepared.train.origins, prepared.validation.origins).size == 0
    assert np.intersect1d(prepared.validation.origins, prepared.test.origins).size == 0
    assert prepared.test.origins.max() + HORIZONS < cfg.data.total_hours
    manual_codec = encoding.construct_ddah(prepared.train.residuals)
    np.testing.assert_array_equal(prepared.codec.centres, manual_codec.centres)


# ---------------------------------------------------------------------------
# Conditional model math, parameters and gradients
# ---------------------------------------------------------------------------


def test_conditional_rbm_inheritance_registration_and_state_dict():
    torch.manual_seed(1)
    model = ConditionalRBM(4, 3, 5, init_scale=0.2, device=torch.device("cpu"))
    assert isinstance(model, RestrictedBoltzmannMachine)
    assert RestrictedBoltzmannMachine in type(model).__mro__
    assert set(model.state_dict()) == {
        "quadratic_coef",
        "linear_bias",
        "visible_condition_coef",
        "hidden_condition_coef",
    }
    assert tuple(model.quadratic_coef.shape) == (4, 3)
    assert tuple(model.linear_bias.shape) == (7,)
    assert tuple(model.visible_condition_coef.shape) == (4, 5)
    assert tuple(model.hidden_condition_coef.shape) == (3, 5)
    assert tuple(model.visible_bias.shape) == (4,)
    assert tuple(model.hidden_bias.shape) == (3,)
    assert model.num_nodes == 7

    arrays = _make_arrays(5, condition_dim=4)
    source = _make_model(arrays)
    restored = ConditionalRBM(28, 8, 4, device=torch.device("cpu")).to(torch.float64)
    restored.load_state_dict(
        {
            "quadratic_coef": torch.tensor(arrays["W"], dtype=torch.float64),
            "linear_bias": torch.tensor(
                np.concatenate([arrays["a"], arrays["b"]]), dtype=torch.float64
            ),
            "visible_condition_coef": torch.tensor(arrays["U"], dtype=torch.float64),
            "hidden_condition_coef": torch.tensor(arrays["V"], dtype=torch.float64),
        },
        strict=True,
    )
    for key, value in source.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value)
    restored.clip_parameters((-0.2, 0.2), (-0.2, 0.2))
    assert torch.all(restored.linear_bias <= 0.2)
    assert torch.all(restored.quadratic_coef.abs() <= 0.2)
    restored.to(torch.device("cpu"))
    assert restored.device == torch.device("cpu")


def test_conditional_energy_probabilities_free_energy_and_batch_broadcast():
    arrays = _make_arrays(7, condition_dim=5)
    model = _make_model(arrays)
    rng = np.random.default_rng(7)
    v = torch.tensor(rng.integers(0, 2, size=(5, 28)), dtype=torch.float64)
    h = torch.tensor(rng.integers(0, 2, size=(5, 8)), dtype=torch.float64)
    c = torch.tensor(rng.normal(size=(5, 5)), dtype=torch.float64)
    a_eff = arrays["a"] + c.numpy() @ arrays["U"].T
    b_eff = arrays["b"] + c.numpy() @ arrays["V"].T
    v_np, h_np = v.numpy(), h.numpy()
    expected_energy = -(v_np * a_eff).sum(1) - (h_np * b_eff).sum(1) - np.sum(
        (v_np @ arrays["W"]) * h_np, axis=1
    )
    state = torch.cat([v, h], dim=-1)
    energy = model(state, condition=c)
    np.testing.assert_allclose(energy.detach().numpy(), expected_energy, rtol=0, atol=1e-12)
    # One condition row broadcasts across a batch using that row's fields.
    broadcast = model(state, condition=c[:1])
    a_row = arrays["a"] + c[0].numpy() @ arrays["U"].T
    b_row = arrays["b"] + c[0].numpy() @ arrays["V"].T
    expected_broadcast = -(v_np * a_row).sum(1) - (h_np * b_row).sum(1) - np.sum(
        (v_np @ arrays["W"]) * h_np, axis=1
    )
    np.testing.assert_allclose(
        broadcast.detach().numpy(), expected_broadcast, rtol=0, atol=1e-12
    )
    expected_hidden_prob = 1.0 / (1.0 + np.exp(-(v_np @ arrays["W"] + b_eff)))
    expected_visible_prob = 1.0 / (1.0 + np.exp(-(h_np @ arrays["W"].T + a_eff)))
    np.testing.assert_allclose(
        model.hidden_prob(v, c).detach().numpy(), expected_hidden_prob, atol=1e-12
    )
    np.testing.assert_allclose(
        model.visible_prob(h, c).detach().numpy(), expected_visible_prob, atol=1e-12
    )
    # Free energy vs brute-force sum over all 256 hidden states.
    expected_free = -(v_np * a_eff).sum(1) - np.logaddexp(
        0.0, b_eff + v_np @ arrays["W"]
    ).sum(1)
    np.testing.assert_allclose(
        model.free_energy(v, c).detach().numpy(), expected_free, atol=1e-12
    )
    bits = np.arange(256, dtype=np.int64)[:, None]
    shifts = np.arange(8, dtype=np.int64)[None, :]
    hidden_table = torch.tensor(
        ((bits >> shifts) & 1).astype(np.float64), dtype=torch.float64
    )
    for index in range(2):
        states = torch.cat(
            [v[index : index + 1].expand(256, -1), hidden_table], dim=-1
        )
        energies = model(states, condition=c[index : index + 1])
        brute = -torch.logsumexp(-energies, dim=0)
        torch.testing.assert_close(
            model.free_energy(v[index : index + 1], c[index : index + 1])[0],
            brute,
            atol=1e-11,
            rtol=0,
        )
    hidden_state = model.get_hidden(v, condition=c)
    visible_state = model.get_visible(h, condition=c)
    torch.testing.assert_close(hidden_state[:, :28], v)
    torch.testing.assert_close(hidden_state[:, 28:], model.hidden_prob(v, c))
    torch.testing.assert_close(visible_state[:, 28:], h)
    torch.testing.assert_close(visible_state[:, :28], model.visible_prob(h, c))
    assert not hidden_state.requires_grad
    # Without a condition, parent KPP methods are delegated to unchanged.
    s_random = torch.tensor(rng.integers(0, 2, size=(4, 36)), dtype=torch.float64)
    torch.testing.assert_close(model(s_random), RestrictedBoltzmannMachine.forward(model, s_random))
    torch.testing.assert_close(
        model.objective(s_random[:2], s_random[2:]),
        model(s_random[:2]).mean() - model(s_random[2:]).mean(),
    )
    with pytest.raises(ValueError):
        model(state, condition=torch.zeros(4, 5, dtype=torch.float64))


def test_visible_rb_gradient_and_one_sgd_step_match_manual_reference():
    arrays = _make_arrays(21, condition_dim=5, scale=0.12)
    model = _make_model(arrays)
    rng = np.random.default_rng(11)
    v_pos = torch.tensor(rng.integers(0, 2, size=(6, 28)), dtype=torch.float64)
    c = torch.tensor(rng.normal(size=(6, 5)), dtype=torch.float64)
    v_neg = torch.tensor(rng.integers(0, 2, size=(6, 28)), dtype=torch.float64)
    h_pos = model.hidden_prob(v_pos, c)
    h_neg = model.hidden_prob(v_neg, c)
    s_pos = training.visible_rb_state(model, v_pos, c)
    s_neg = training.visible_rb_state(model, v_neg, c)
    assert not s_pos.requires_grad and not s_neg.requires_grad
    torch.testing.assert_close(s_pos[:, 28:], h_pos.detach())
    torch.testing.assert_close(s_neg[:, 28:], h_neg.detach())

    # Independent manual positive-minus-negative sufficient statistics.
    vp, vn, cc = v_pos.numpy(), v_neg.numpy(), c.numpy()
    hp, hn = h_pos.detach().numpy(), h_neg.detach().numpy()
    batch = vp.shape[0]
    update = {
        "W": (vp.T @ hp - vn.T @ hn) / batch,
        "a": (vp - vn).mean(axis=0),
        "b": (hp - hn).mean(axis=0),
        "U": (vp.T @ cc - vn.T @ cc) / batch,
        "V": (hp.T @ cc - hn.T @ cc) / batch,
    }
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    optimizer.zero_grad(set_to_none=True)
    loss = model.objective(s_pos, s_neg, c, c)
    loss.backward()
    np.testing.assert_allclose(
        -model.quadratic_coef.grad.numpy(), update["W"], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        -model.linear_bias.grad[:28].numpy(), update["a"], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        -model.linear_bias.grad[28:].numpy(), update["b"], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        -model.visible_condition_coef.grad.numpy(), update["U"], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        -model.hidden_condition_coef.grad.numpy(), update["V"], atol=1e-12, rtol=0
    )
    old = {name: tensor.detach().clone() for name, tensor in model.named_parameters()}
    optimizer.step()
    expected = {
        "quadratic_coef": old["quadratic_coef"] + 0.05 * torch.tensor(update["W"]),
        "linear_bias": old["linear_bias"]
        + 0.05
        * torch.tensor(np.concatenate([update["a"], update["b"]])),
        "visible_condition_coef": old["visible_condition_coef"]
        + 0.05 * torch.tensor(update["U"]),
        "hidden_condition_coef": old["hidden_condition_coef"]
        + 0.05 * torch.tensor(update["V"]),
    }
    for name, tensor in model.named_parameters():
        torch.testing.assert_close(tensor, expected[name], atol=1e-12, rtol=0)


def test_conditional_gibbs_transition_and_small_state_stationary_marginal():
    model = _small_model()
    c = torch.tensor([[0.4]], dtype=torch.float64)
    generator = torch.Generator(device="cpu").manual_seed(1234)
    chains = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float64
    )
    new_visible, hidden = sampling.gibbs_step(model, chains, c, generator)
    assert new_visible.shape == chains.shape
    assert hidden.shape == chains.shape
    assert torch.isin(new_visible, torch.tensor([0.0, 1.0])).all()
    assert torch.isin(hidden, torch.tensor([0.0, 1.0])).all()
    cd_visible = sampling.gibbs_cd_k(model, chains, c, 3, generator)
    assert cd_visible.shape == chains.shape

    states = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float64
    )
    with torch.no_grad():
        exact = torch.softmax(
            -model.free_energy(states, c.expand(4, -1)), dim=0
        ).numpy()
    gen2 = torch.Generator(device="cpu").manual_seed(99)
    samples = sampling.sample_gibbs(
        model,
        c,
        n_chains=2048,
        n_samples=100,
        burn_in=0,
        thinning=1,
        generator=gen2,
    )
    assert samples.shape == (2048, 100, 2)
    final = samples[:, -1, :].numpy().astype(int)
    indices = (final[:, 0] * 2 + final[:, 1]).astype(int)
    empirical = np.bincount(indices, minlength=4) / indices.size
    assert float(np.max(np.abs(empirical - exact))) < 0.05
    # Repeated calls with identical seeded generators are reproducible.
    g_a = torch.Generator(device="cpu").manual_seed(7)
    g_b = torch.Generator(device="cpu").manual_seed(7)
    a = sampling.sample_gibbs(
        model, c, n_chains=4, n_samples=3, burn_in=2, thinning=1, generator=g_a
    )
    b = sampling.sample_gibbs(
        model, c, n_chains=4, n_samples=3, burn_in=2, thinning=1, generator=g_b
    )
    torch.testing.assert_close(a, b)


def test_exact_marginal_matches_brute_force_hidden_enumeration():
    arrays = _make_arrays(31, condition_dim=4, scale=0.1)
    model = _make_model(arrays)
    rng = np.random.default_rng(2)
    condition = torch.tensor(rng.normal(size=(1, 4)), dtype=torch.float64)
    exact = model.exact_marginal_gray(condition)
    assert tuple(exact.shape) == (1, 4, 128)
    torch.testing.assert_close(exact.sum(dim=2), torch.ones(1, 4, dtype=torch.float64), atol=1e-12, rtol=0)
    assert torch.all(exact >= 0.0)
    # Independent NumPy reference over all 256 hidden states and 128 words.
    c_np = condition.numpy()
    a_eff = arrays["a"] + c_np @ arrays["U"].T
    b_eff = arrays["b"] + c_np @ arrays["V"].T
    hidden_table = ((np.arange(256)[:, None] >> np.arange(8)[None, :]) & 1).astype(np.float64)
    log_weights = b_eff[0] @ hidden_table.T + np.logaddexp(
        0.0, a_eff[0][:, None] + arrays["W"] @ hidden_table.T
    ).sum(axis=0)
    weights = np.exp(log_weights) / np.exp(log_weights).sum()
    words = ((np.arange(128)[:, None] >> np.arange(7)[None, :]) & 1).astype(np.float64)
    words = np.hstack([words, 1.0 - words])
    for horizon in range(4):
        logits = a_eff[0][horizon * 7 : (horizon + 1) * 7, None] + (
            arrays["W"][horizon * 7 : (horizon + 1) * 7] @ hidden_table.T
        )
        # words columns: 0..6=1 indicators, 7..13=0 indicators.
        log_p_word = -words[:, :7] @ np.logaddexp(0.0, -logits) - words[:, 7:] @ np.logaddexp(0.0, logits)
        unnormalized = np.exp(log_p_word) @ weights
        reference = unnormalized / unnormalized.sum()
        np.testing.assert_allclose(exact.detach().numpy()[0, horizon], reference, atol=1e-10, rtol=0)
    codec = encoding.DDAHCodec.from_centres(
        np.stack(
            [
                np.arange(-64, 64, dtype=np.int64)
                for _ in range(4)
            ]
        )
    )
    pmfs = forecasting.exact_marginal_pmfs(model, condition, codec, anchor=50.0)
    assert len(pmfs) == 4
    for atoms, pmf in pmfs:
        assert np.isclose(pmf.sum(), 1.0, atol=1e-12)
        assert atoms.shape == pmf.shape


# ---------------------------------------------------------------------------
# KPP Ising conversion and sampler contract
# ---------------------------------------------------------------------------


def test_kpp_ising_matrix_folding_and_fake_sampler_gauge_decoding():
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    dim = 3
    W = torch.tensor(rng.normal(0, 0.15, size=(28, 8)), dtype=torch.float32)
    a = torch.tensor(rng.normal(0, 0.12, size=28), dtype=torch.float32)
    b = torch.tensor(rng.normal(0, 0.12, size=8), dtype=torch.float32)
    U = torch.tensor(rng.normal(0, 0.05, size=(28, dim)), dtype=torch.float32)
    V = torch.tensor(rng.normal(0, 0.05, size=(8, dim)), dtype=torch.float32)
    model = ConditionalRBM(
        28,
        8,
        dim,
        quadratic_coef=W,
        linear_bias=torch.cat([a, b]),
        visible_condition_coef=U,
        hidden_condition_coef=V,
        device=torch.device("cpu"),
    )
    condition = torch.tensor(rng.normal(size=(1, dim)), dtype=torch.float32)
    with torch.no_grad():
        a_eff, b_eff = model.effective_biases(condition)
        folded = model.conditioned_rbm(condition)
    assert isinstance(folded, RestrictedBoltzmannMachine)
    assert all(not p.requires_grad for p in folded.parameters())
    np.testing.assert_allclose(
        folded.linear_bias[:28].numpy(), a_eff[0].numpy(), atol=1e-7
    )
    np.testing.assert_allclose(
        folded.linear_bias[28:].numpy(), b_eff[0].numpy(), atol=1e-7
    )
    expected_J = np.zeros((37, 37), dtype=np.float64)
    w_np = W.numpy().astype(np.float64)
    bias_np = np.concatenate([a_eff[0].numpy(), b_eff[0].numpy()]).astype(np.float64)
    expected_J[:28, 28:-1] = w_np / 8.0
    expected_J[28:-1, :28] = w_np.T / 8.0
    column_sums = expected_J.sum(axis=0)[:-1]
    ising_bias = bias_np / 4.0 + column_sums
    expected_J[:36, -1] = ising_bias
    expected_J[-1, :36] = ising_bias
    np.testing.assert_allclose(
        folded.get_ising_matrix().astype(np.float64), expected_J, atol=2e-6, rtol=0
    )
    assert not np.allclose(
        folded.get_ising_matrix(),
        model.conditioned_rbm(torch.zeros(1, dim)).get_ising_matrix(),
    )
    other_condition = torch.tensor(rng.normal(size=(1, dim)), dtype=torch.float32)
    other = model.conditioned_rbm(other_condition)
    with torch.no_grad():
        other_a, other_b = model.effective_biases(other_condition)
    np.testing.assert_allclose(
        other.linear_bias[:28].numpy(), other_a[0].numpy(), atol=1e-7
    )
    np.testing.assert_allclose(
        other.linear_bias[28:].numpy(), other_b[0].numpy(), atol=1e-7
    )
    assert not np.allclose(folded.linear_bias.numpy(), other.linear_bias.numpy())

    target_bits = rng.integers(0, 2, size=(3, 36)).astype(np.float64)
    standard_spins = np.column_stack(
        [2.0 * target_bits - 1.0, np.ones(3)]
    ).astype(int)
    gauge_spins = -standard_spins
    fake = FakeIsingSampler(np.vstack([standard_spins, gauge_spins]))
    states = sampling.sample_with_kpp_sampler(model, condition, fake)
    assert len(fake.matrices) == 1
    np.testing.assert_array_equal(fake.matrices[0], folded.get_ising_matrix())
    assert tuple(states.shape) == (6, 36)
    assert states.dtype == torch.float32
    assert torch.all((states == 0) | (states == 1))
    expected_bits = torch.tensor(np.vstack([target_bits, target_bits]), dtype=torch.float32)
    torch.testing.assert_close(states, expected_bits)
    assert torch.isfinite(states).all()


def test_fake_sampler_rejects_invalid_shapes_and_builder_is_lazy():
    arrays = _make_arrays(8, condition_dim=2)
    model = _make_model(arrays, dtype=torch.float32)
    condition = torch.zeros(1, 2)
    with pytest.raises(ValueError):
        sampling.sample_with_kpp_sampler(
            model, condition, FakeIsingSampler(np.ones((2, 35), dtype=int))
        )
    with pytest.raises(ValueError):
        sampling.sample_with_kpp_sampler(
            model, condition, FakeIsingSampler(np.full((2, 36), 2, dtype=float))
        )
    with pytest.raises(ValueError):
        sampling.build_kaiwu_sampler("unknown")


# ---------------------------------------------------------------------------
# Metrics, calibration, persistence and synthetic end-to-end flow
# ---------------------------------------------------------------------------


def test_metrics_known_values_duplicate_atoms_and_aggregation():
    atoms, pmf = metrics.aggregate_duplicate_atoms(
        np.array([0.2, 0.3, 0.5]), np.array([1.0, 1.0, 2.0])
    )
    np.testing.assert_array_equal(atoms, [1.0, 2.0])
    np.testing.assert_allclose(pmf, [0.5, 0.5])
    assert metrics.crps_pmf([1.0], [3.0], 5.0) == pytest.approx(2.0)
    # Two-point law {0, 10}: E|X-4| = 0.5*4 + 0.5*6 = 5;
    # E|X-X'| = 0.5*10 = 5; CRPS = 5 - 0.5*5 = 2.5.
    assert metrics.crps_pmf([0.5, 0.5], [0.0, 10.0], 4.0) == pytest.approx(2.5)
    assert metrics.pinball(2.0, 5.0, 0.25) == pytest.approx(0.75)
    assert metrics.pinball(2.0, 1.0, 0.25) == pytest.approx(0.75)
    assert metrics.interval_score(2.0, 8.0, 5.0, 0.2) == pytest.approx(6.0)
    assert metrics.interval_score(2.0, 8.0, 10.0, 0.2) == pytest.approx(26.0)
    values, probs = metrics.empirical_pmf([0.0, 0.0, 4.0])
    np.testing.assert_array_equal(values, [0.0, 4.0])
    np.testing.assert_allclose(probs, [2.0 / 3.0, 1.0 / 3.0])
    row = metrics.pmf_metrics([0.25, 0.75], [1.0, 3.0], 2.0)
    assert set(row) >= {"crps", "mae", "is80", "picp80", "width80", "pinball99"}
    summary = metrics.summarize_metrics([row, {**row, "sse": 4.0}])
    assert summary["rmse"] == pytest.approx(math.sqrt(summary["sse"]))
    with pytest.raises(metrics.MetricError):
        metrics.crps_pmf([-1.0, 2.0], [0.0, 1.0], 0.0)
    with pytest.raises(metrics.MetricError):
        metrics.pmf_quantile([1.0], [1.0], 1.1)


def test_qac_monotone_map_pit_coincidence_and_mass_conservation():
    nodes = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert calibration.monotone_map(np.array([0.0, 0.5, 1.0]), nodes).tolist() == [0.0, 0.5, 1.0]
    values = [0.0, 0.2, 0.6, 0.8, 1.0]
    mapped = calibration.monotone_map(np.array([0.0, 0.25, 1.0]), nodes, values)
    assert mapped[0] == 0.0 and mapped[-1] == 1.0
    assert np.all(np.diff(mapped) >= 0.0)
    with pytest.raises(calibration.CalibrationError):
        calibration.monotone_map([0.5], nodes, [0.0, 0.2, 0.1, 0.8, 1.0])

    atoms = np.array([100.0, 101.0])
    pmf = np.array([0.6, 0.4])
    lo, hi, jump = calibration.pit_interval(pmf, atoms, 100.0)
    assert (lo, hi, jump) == pytest.approx((0.0, 0.6, 0.6))
    # Observation one ULP above an atom still detects that atom's jump.
    almost_atom = 101.0 + np.spacing(101.0)
    lo2, hi2, jump2 = calibration.pit_interval(pmf, atoms, almost_atom)
    assert jump2 == pytest.approx(0.4)
    assert lo2 == pytest.approx(0.6)
    # A genuine non-atom position has zero jump.
    assert calibration.pit_interval(pmf, atoms, 100.5)[2] == pytest.approx(0.0)

    observations = [100.0, 100.5, 101.0, 99.0, 102.0, 100.0, 101.0, 100.0]
    pairs = [(atoms, pmf)] * len(observations)
    cfg = dataclasses.replace(DEFAULT_CONFIG.calibration, min_fit_pits=4)
    fitted = calibration.fit_qac_from_observations(pairs, observations, config=cfg)
    assert fitted["algorithm_id"] == "QAC_V1"
    assert fitted["endpoints_pinned"] is True
    assert fitted["monotone"] is True
    assert len(fitted["values"]) == len(cfg.nodes)
    assert np.all(np.diff(fitted["values"]) >= 0.0)
    new_atoms, new_pmf, diagnostics = calibration.calibrate_pmf(
        pmf, atoms, fitted["nodes"], fitted["values"], mass_atol=cfg.mass_atol
    )
    np.testing.assert_array_equal(new_atoms, atoms)
    assert np.isclose(new_pmf.sum(), 1.0, atol=cfg.mass_atol)
    assert np.all(new_pmf >= 0.0)
    assert diagnostics["support_preserved"] is True
    assert diagnostics["n_new_atoms"] == 0


def test_persistence_baseline_uses_training_residuals_only():
    cfg = _small_config()
    prepared = data.prepare_synthetic_data(cfg)
    baseline = baselines.PersistenceBaseline.fit_from_bundle(prepared.train)
    assert baseline.residuals.shape == (prepared.train.origins.size, 4)
    np.testing.assert_allclose(baseline.residuals, prepared.train.targets - prepared.train.anchors[:, None])
    predictions = baseline.forecast_bundle(prepared.test)
    assert len(predictions) == prepared.test.origins.size
    for prediction in predictions:
        assert len(prediction["pmfs"]) == 4
        for atoms, pmf in prediction["pmfs"]:
            assert atoms.shape == pmf.shape
            assert np.all(atoms >= 0.0)
            assert np.isclose(pmf.sum(), 1.0, atol=1e-12)
    scores = forecasting.score_forecasts(predictions, prepared.test.targets)
    assert all(math.isfinite(scores["overall"][key]) for key in ("crps", "mae", "is80", "picp80", "width80"))


def test_synthetic_training_moves_parameters_and_exports_normalized_pmfs():
    cfg = _small_config()
    prepared = data.prepare_synthetic_data(cfg)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.training.seed)
        model = ConditionalRBM(
            cfg.model.visible_dim,
            cfg.model.hidden_dim,
            cfg.condition_dim,
            init_scale=cfg.model.init_scale,
        )
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    result = training.train_cd_k(
        model,
        torch.from_numpy(prepared.train.bits),
        torch.from_numpy(prepared.train.conditions),
        cfg.training,
    )
    assert result["steps"] > 0
    assert math.isfinite(result["final_loss"])
    assert any(
        not torch.equal(before[name], param.detach())
        for name, param in model.named_parameters()
    )
    predictions = forecasting.predict_bundle(
        model, prepared.test, prepared.codec, cfg.sampling, seed=cfg.sampling.seed
    )
    assert len(predictions) == prepared.test.origins.size
    for prediction in predictions:
        assert prediction["bits"].shape[1] == 28
        assert prediction["values"].shape[1] == 4
        for atoms, pmf in prediction["pmfs"]:
            assert atoms.shape == pmf.shape
            assert np.all(np.isfinite(atoms))
            assert np.all(pmf >= 0.0)
            assert np.isclose(pmf.sum(), 1.0, atol=1e-12)
    scores = forecasting.score_forecasts(predictions, prepared.test.targets)
    assert all(
        math.isfinite(scores["overall"][key])
        for key in ("crps", "mae", "is80", "picp80", "width80")
    )


def test_run_demo_complete_calibrated_flow_returns_finite_results():
    result = run_demo(_small_config(), calibrate=True, verbose=False)
    assert result["split_sizes"]["train"] > 0
    assert result["training"]["steps"] > 0
    assert math.isfinite(result["training"]["final_loss"])
    for section in ("test_metrics", "persistence_metrics"):
        overall = result[section]["overall"]
        for key in ("crps", "mae", "is80", "picp80", "width80"):
            assert math.isfinite(overall[key])
    assert result["calibration"] is not None
    fitted = result["calibration"]["fitted_map"]
    assert fitted["algorithm_id"] == "QAC_V1"
    assert fitted["n_fit_pits"] == result["split_sizes"]["validation"] * 4
    calibrated = result["calibration"]["test_metrics"]["overall"]
    for key in ("crps", "mae", "is80", "picp80", "width80"):
        assert math.isfinite(calibrated[key])


def test_readme_run_demo_command_works_in_normal_installed_environment():
    command = [
        sys.executable,
        str(EXAMPLE_ROOT / "run_demo.py"),
        "--epochs",
        "1",
        "--samples",
        "2",
        "--test-origins",
        "2",
        "--validation-origins",
        "4",
    ]
    completed = subprocess.run(
        command,
        cwd=str(EXAMPLE_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    assert "KPP-native ConditionalRBM synthetic GPU demand forecast" in completed.stdout
    assert "test metrics" in completed.stdout
    assert "Persistence overall" in completed.stdout


def test_public_example_tree_has_no_customer_assets_or_internal_paths():
    allowed_suffixes = {".py", ".md"}
    files = sorted(
        path
        for path in EXAMPLE_ROOT.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    assert files
    for path in files:
        assert path.suffix in allowed_suffixes, path
        text = path.read_text(encoding="utf-8")
        for forbidden in (
            "final_delivery/",
            "customer_feedback/",
            "handoff/outbox",
            "KAIWU_USER_ID",
            "KAIWU_SDK_CODE",
            "frozen_data_entry",
            "sa_ledger",
            "training_protocol",
            "Customer Delivery",
        ):
            assert forbidden not in text, (path, forbidden)
    required = {
        "README.md",
        "README_ZH.md",
        "run_demo.py",
        "gpu_forecasting/__init__.py",
        "gpu_forecasting/config.py",
        "gpu_forecasting/data.py",
        "gpu_forecasting/encoding.py",
        "gpu_forecasting/model.py",
        "gpu_forecasting/sampling.py",
        "gpu_forecasting/training.py",
        "gpu_forecasting/forecasting.py",
        "gpu_forecasting/calibration.py",
        "gpu_forecasting/metrics.py",
        "gpu_forecasting/baselines.py",
    }
    assert required <= {str(path.relative_to(EXAMPLE_ROOT)) for path in files}


def test_readme_python_blocks_compile():
    for name in ("README.md", "README_ZH.md"):
        text = (EXAMPLE_ROOT / name).read_text(encoding="utf-8")
        blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
        assert blocks, f"no Python example block in {name}"
        for block in blocks:
            compile(block, name, "exec")


# ---------------------------------------------------------------------------
# G3 targeted closure regressions
# ---------------------------------------------------------------------------


def test_config_geometry_contract_dimension_alignment_and_invalid_values():
    cfg = DEFAULT_CONFIG
    assert cfg.model.visible_dim == VISIBLE_DIM == 28
    assert HORIZONS * BITS_PER_HORIZON == VISIBLE_DIM
    assert STATES_PER_HORIZON == 2**BITS_PER_HORIZON == 128
    assert ZERO_STATE == 64
    assert FIXED_CENTER_RADIUS == 16
    assert NEGATIVE_STATES == 64 and POSITIVE_STATES == 63

    prepared = data.prepare_synthetic_data(_small_config())
    assert prepared.train.bits.shape[1] == cfg.model.visible_dim
    assert prepared.validation.bits.shape[1] == cfg.model.visible_dim
    assert prepared.test.bits.shape[1] == cfg.model.visible_dim
    assert prepared.codec.centres.shape == (HORIZONS, STATES_PER_HORIZON)
    assert np.array_equal(
        prepared.codec.centres[:, ZERO_STATE], np.zeros(HORIZONS, dtype=np.int64)
    )
    assert np.all(np.isin(np.arange(-FIXED_CENTER_RADIUS, FIXED_CENTER_RADIUS + 1), prepared.codec.centres))

    model = ConditionalRBM(
        cfg.model.visible_dim,
        cfg.model.hidden_dim,
        cfg.condition_dim,
        init_scale=cfg.model.init_scale,
        device=torch.device("cpu"),
    )
    assert model.num_visible == cfg.model.visible_dim
    assert model.num_hidden == cfg.model.hidden_dim
    assert model.condition_dim == cfg.condition_dim

    # The tunable initialization scale must actually affect all initial weights.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        scaled = ConditionalRBM(4, 3, 5, init_scale=0.25, device=torch.device("cpu"))
    assert scaled.quadratic_coef.abs().max().item() > 0.2
    assert scaled.visible_condition_coef.abs().max().item() > 0.15
    assert scaled.hidden_condition_coef.abs().max().item() > 0.15

    with pytest.raises(ValueError):
        condition_dim_for_window(0)
    with pytest.raises(TypeError):
        ModelConfig(bits_per_horizon=6)
    with pytest.raises(TypeError):
        ModelConfig(fixed_center_radius=1)
    with pytest.raises(ValueError):
        ModelConfig(hidden_dim=0)
    with pytest.raises(ValueError):
        ModelConfig(init_scale=float("inf"))
    with pytest.raises(ValueError):
        dataclasses.replace(GPU_PROFILES["A100-P00"], window=0)
    with pytest.raises(ValueError):
        TrainingConfig(k=0)
    with pytest.raises(ValueError):
        TrainingConfig(epochs=0)
    with pytest.raises(ValueError):
        TrainingConfig(batch_size=0)
    with pytest.raises(ValueError):
        TrainingConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        TrainingConfig(seed=-1)
    with pytest.raises(ValueError):
        SamplingConfig(n_chains=0)
    with pytest.raises(ValueError):
        SamplingConfig(samples_per_chain=0)
    with pytest.raises(ValueError):
        SamplingConfig(burn_in=-1)
    with pytest.raises(ValueError):
        SamplingConfig(thinning=0)
    with pytest.raises(ValueError):
        SamplingConfig(seed=-1)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg.data, total_hours=HORIZONS)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg.data, validation_start_origin=cfg.data.train_end_origin + HORIZONS)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg.data, test_start_origin=cfg.data.validation_end_origin)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg.data, max_test_origins=0)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg.data, seed=-1)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg.calibration, shrinkage=1.5)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg.calibration, nodes=(0.0, 0.5, 1.5))
    with pytest.raises(ValueError):
        dataclasses.replace(cfg.calibration, min_fit_pits=0)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg, gpu="UNKNOWN")


def test_cli_defaults_match_api_and_explicit_seed_convention(monkeypatch):
    assert DEFAULT_CONFIG.data.seed == 20261222
    assert DEFAULT_CONFIG.training.seed == 42
    assert DEFAULT_CONFIG.sampling.seed == 123

    parser = build_parser()
    default_args = parser.parse_args([])
    assert default_args.seed is None
    assert _build_config(default_args) == DEFAULT_CONFIG

    explicit_args = parser.parse_args(
        ["--seed", "7", "--samples", "5", "--epochs", "2"]
    )
    explicit = _build_config(explicit_args)
    assert explicit.data.seed == explicit.training.seed == explicit.sampling.seed == 7
    assert explicit.training.epochs == 2
    assert explicit.sampling.samples_per_chain == 5
    assert explicit.data.max_test_origins == DEFAULT_CONFIG.data.max_test_origins

    # The Python API's omitted-config path uses exactly DEFAULT_CONFIG.
    captured = {}

    def capture_prepare(cfg):
        captured["cfg"] = cfg
        raise RuntimeError("captured-default-config")

    monkeypatch.setattr(run_demo_module, "prepare_synthetic_data", capture_prepare)
    with pytest.raises(RuntimeError, match="captured-default-config"):
        run_demo(verbose=False)
    assert captured["cfg"] == DEFAULT_CONFIG


def test_qac_roundoff_boundaries_nonbinary_pmf_and_illegal_inputs():
    counts = np.array([9.0, 4.0, 9.0, 5.0, 1.0])
    atoms = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    # Like a normalized empirical PMF whose naive sum is 1.0000000000000002.
    pmf = counts / counts.sum()
    assert float(pmf.sum()) > 1.0
    for observation in (-10.0, 0.0, 10.0, 15.0, 20.0, 50.0, 60.0, 100.0):
        lo, hi, jump = calibration.pit_interval(pmf, atoms, observation)
        assert 0.0 <= lo <= hi <= 1.0
        assert 0.0 <= jump <= 1.0
        assert jump == pytest.approx(hi - lo, abs=1e-15)
    lo, hi, jump = calibration.pit_interval(pmf, atoms, -10.0)
    assert (lo, hi, jump) == pytest.approx((0.0, 0.0, 0.0))
    lo, hi, jump = calibration.pit_interval(pmf, atoms, 60.0)
    assert (lo, hi, jump) == pytest.approx((1.0, 1.0, 0.0))

    # Coincident atom boundaries preserve the atom's probability jump.
    lo, hi, jump = calibration.pit_interval(pmf, atoms, 10.0)
    assert jump == pytest.approx(9.0 / 28.0)
    just_above_max = 50.0 + np.spacing(50.0)
    lo, hi, jump = calibration.pit_interval(pmf, atoms, just_above_max)
    assert jump == pytest.approx(1.0 / 28.0)
    assert lo == pytest.approx(27.0 / 28.0)
    assert hi == pytest.approx(1.0)

    # Non-binary denominators also exercise the normalization roundoff path.
    empirical_values = np.repeat(atoms, counts.astype(int))
    emp_atoms, emp_pmf = metrics.empirical_pmf(empirical_values)
    for observation in (-100.0, 10.0, 50.0, 100.0):
        lo, hi, jump = calibration.pit_interval(emp_pmf, emp_atoms, observation)
        assert 0.0 <= lo <= hi <= 1.0 and jump >= 0.0
    lo, hi, jump = calibration.pit_interval(emp_pmf, emp_atoms, 100.0)
    assert (lo, hi, jump) == pytest.approx((1.0, 1.0, 0.0))
    lo, hi, jump = calibration.pit_interval(emp_pmf, emp_atoms, -100.0)
    assert (lo, hi, jump) == pytest.approx((0.0, 0.0, 0.0))

    observations = [-5.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 100.0, 15.0]
    cfg = dataclasses.replace(DEFAULT_CONFIG.calibration, min_fit_pits=4)
    fitted = calibration.fit_qac_from_observations(
        [(atoms, pmf)] * len(observations), observations, config=cfg
    )
    assert fitted["monotone"] is True
    assert fitted["endpoints_pinned"] is True
    assert fitted["n_fit_pits"] == len(observations)
    assert np.all(np.diff(fitted["values"]) >= 0.0)
    new_atoms, new_pmf, _ = calibration.calibrate_pmf(
        pmf, atoms, fitted["nodes"], fitted["values"]
    )
    np.testing.assert_array_equal(new_atoms, atoms)
    assert np.isclose(new_pmf.sum(), 1.0, atol=1e-12)

    # Tiny endpoint roundoff is snapped; genuinely illegal values are rejected.
    tiny_over = 1.0 + 0.5 * calibration.PIT_BOUNDARY_ATOL
    tiny_fit = calibration.fit_raw_map(
        np.array([tiny_over, 0.5]),
        np.zeros(2),
        fitted["nodes"],
        min_fit_pits=2,
    )
    assert tiny_fit["monotone"] is True
    nodes = np.array([0.0, 0.5, 1.0])
    with pytest.raises(calibration.CalibrationError):
        calibration.monotone_map(np.array([-0.1]), nodes)
    with pytest.raises(calibration.CalibrationError):
        calibration.monotone_map(np.array([1.05]), nodes)
    with pytest.raises(calibration.CalibrationError):
        calibration.monotone_map(np.array([np.nan]), nodes)
    with pytest.raises(calibration.CalibrationError):
        calibration.fit_raw_map(np.array([1.05, 0.5]), np.zeros(2), nodes, min_fit_pits=2)
    with pytest.raises(calibration.CalibrationError):
        calibration.fit_raw_map(np.array([-0.05, 0.5]), np.zeros(2), nodes, min_fit_pits=2)
    with pytest.raises(calibration.CalibrationError):
        calibration.fit_raw_map(np.array([0.5, 0.5]), np.array([0.6, 0.2]), nodes, min_fit_pits=2)
    with pytest.raises(calibration.CalibrationError):
        calibration.fit_raw_map(np.array([0.5, 0.5]), np.array([-0.1, 0.2]), nodes, min_fit_pits=2)
    with pytest.raises(calibration.CalibrationError):
        calibration.fit_raw_map(np.array([np.nan, 0.5]), np.zeros(2), nodes, min_fit_pits=2)
    with pytest.raises(calibration.CalibrationError):
        calibration.pit_interval(pmf, atoms, float("nan"))
    with pytest.raises(calibration.CalibrationError):
        calibration.monotone_map(np.array([1.0 + 2.0 * calibration.PIT_BOUNDARY_ATOL]), nodes)


@pytest.mark.parametrize("samples", [5, 7, 9])
def test_qac_run_demo_with_non_power_of_two_samples(samples):
    base = _small_config()
    cfg = dataclasses.replace(
        base,
        sampling=dataclasses.replace(base.sampling, samples_per_chain=samples),
    )
    result = run_demo(cfg, calibrate=True, verbose=False)
    assert result["calibration"] is not None
    assert result["calibration"]["fitted_map"]["n_fit_pits"] == 8 * HORIZONS
    overall = result["calibration"]["test_metrics"]["overall"]
    for key in ("crps", "mae", "is80", "picp80", "width80"):
        assert math.isfinite(overall[key])


def test_gray_bits_validate_before_integer_conversion():
    codes = np.array([[0, 63, 64, 65], [127, 1, 126, 64]], dtype=np.int64)
    bits = encoding.codes_to_gray_bits(codes)
    expected = encoding.gray_bits_to_codes(bits)
    np.testing.assert_array_equal(expected, codes)
    # Valid integer, boolean and binary floating variants keep working.
    for variant in (
        bits.astype(np.int64),
        bits.astype(bool),
        bits.astype(np.float64),
        bits.astype(np.float32),
    ):
        np.testing.assert_array_equal(encoding.gray_bits_to_codes(variant), codes)
    # Previously 0.5 was silently truncated to 0 before validation.
    half = np.full((2, VISIBLE_DIM), 0.5, dtype=np.float64)
    with pytest.raises(encoding.EncodingError):
        encoding.gray_bits_to_codes(half)
    for bad_value in (2.0, -1.0, 0.25, float("nan"), float("inf")):
        bad = bits.astype(np.float64).copy()
        bad[0, 0] = bad_value
        with pytest.raises(encoding.EncodingError):
            encoding.gray_bits_to_codes(bad)
        with pytest.raises(encoding.EncodingError):
            encoding.bits_to_integers(bad)
    with pytest.raises(encoding.EncodingError):
        encoding.gray_bits_to_codes(np.array([["0"] * VISIBLE_DIM]))
    with pytest.raises(encoding.EncodingError):
        encoding.bits_to_integers(np.ones(29, dtype=np.int64))


def _readme_integration_contract():
    from kaiwu.classical import SimulatedAnnealingOptimizer
    from kaiwu.cim import CIMOptimizer

    sa_signature = inspect.signature(SimulatedAnnealingOptimizer)
    cim_signature = inspect.signature(CIMOptimizer)
    assert "size_limit" in sa_signature.parameters
    assert cim_signature.parameters["task_name"].default is inspect.Parameter.empty
    for option in ("wait", "interval", "project_no", "task_mode", "sample_number"):
        assert option in cim_signature.parameters

    expected_kwargs = {}
    for readme_name in ("README.md", "README_ZH.md"):
        text = (EXAMPLE_ROOT / readme_name).read_text(encoding="utf-8")
        assert "3.11" in text and "3.13" in text and "3.15" in text
        for phrase in (
            "task_name",
            "project_no",
            "save_dir",
            "wait=True",
            "wait=False",
            "interval",
            "precision=8",
        ):
            assert phrase in text, (readme_name, phrase)
        blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
        assert len(blocks) == 1
        block = blocks[0]
        tree = ast.parse(block)
        calls = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "build_kaiwu_sampler"
            ):
                kind = ast.literal_eval(node.args[0])
                kwargs = {
                    keyword.arg: ast.literal_eval(keyword.value)
                    for keyword in node.keywords
                }
                calls[kind] = kwargs
        assert set(calls) == {"sa", "cim"}, readme_name
        sa_kwargs = calls["sa"]
        cim_kwargs = calls["cim"]
        assert sa_kwargs == {"size_limit": 16}
        assert cim_kwargs["task_name"] == "gpu_demand_forecast"
        assert cim_kwargs["wait"] is True
        assert cim_kwargs["interval"] == 6
        assert cim_kwargs["project_no"] == "<your-project-id>"
        assert cim_kwargs["save_dir"] == "/path/to/kaiwu-cache"
        assert cim_kwargs["precision"] == 8
        # Wrapper-only options are removed before forwarding the rest to CIM.
        forwarded = {
            key: value
            for key, value in cim_kwargs.items()
            if key not in {"save_dir", "precision"}
        }
        bound = cim_signature.bind(**forwarded)
        assert bound.arguments["task_name"] == "gpu_demand_forecast"
        sa_signature.bind(**sa_kwargs)
        expected_kwargs[readme_name] = block
        for token in (
            'result = run_demo(verbose=False)',
            'model = result["model"]',
            'prepared = result["prepared"]',
            "prepared.preprocessor.transform(raw_condition)",
            "build_condition(",
            "sample_with_kpp_sampler(model, condition, sampler)",
            "decode_bits_to_demand(",
        ):
            assert token in block, (readme_name, token)
    return expected_kwargs["README.md"]


def test_readme_sa_cim_access_contract_executes_with_real_kpp_and_fake_solver(monkeypatch):
    block = _readme_integration_contract()

    # Missing CIM task_name must fail before constructing a solver.
    with pytest.raises(ValueError, match="task_name"):
        sampling.build_kaiwu_sampler("cim")

    small = _small_config()

    def small_run_demo(*_args, **_kwargs):
        return run_demo(small, verbose=False)

    monkeypatch.setattr(run_demo_module, "run_demo", small_run_demo)

    rng = np.random.default_rng(91)
    target_bits = rng.integers(0, 2, size=(4, 36)).astype(np.float64)
    standard_spins = np.column_stack(
        [2.0 * target_bits - 1.0, np.ones(4)]
    ).astype(int)

    builder_calls = []

    def fake_builder(kind, **kwargs):
        fake = FakeIsingSampler(standard_spins)
        builder_calls.append((kind, kwargs, fake))
        return fake

    monkeypatch.setattr(sampling, "build_kaiwu_sampler", fake_builder)
    namespace = {}
    exec(compile(block, "README.md", "exec"), namespace)
    assert len(builder_calls) == 1
    kind, kwargs, fake = builder_calls[0]
    assert kind == "sa" and kwargs == {"size_limit": 16}
    assert namespace["decoded"]["values"].shape == (4, 4)
    assert namespace["condition"].shape == (namespace["model"].condition_dim,)
    assert len(fake.matrices) == 1
    expected_matrix = namespace["model"].conditioned_rbm(
        namespace["condition"]
    ).get_ising_matrix()
    np.testing.assert_array_equal(fake.matrices[0], expected_matrix)
    assert torch.isfinite(namespace["states"]).all()
    assert torch.all((namespace["states"] == 0) | (namespace["states"] == 1))

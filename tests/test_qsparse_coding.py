"""Unit and integration tests for QSparseCoding."""

from __future__ import annotations

import itertools
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

import kaiwu as kw
import kaiwu.torch_plugin as plugin
from kaiwu.torch_plugin import QSparseCoding, QSparseCodingConfig
from kaiwu.torch_plugin.quantum_ai import qsparse_coding as qsc_module


class ExactEnumSampler:
    """Deterministic exact Ising solver for small matrices (no license needed).

    Returns both gauges ``+u`` and ``-u`` for the global maximiser of
    ``u^T J u`` plus a deliberately suboptimal decoy row, ensuring callers
    handle Kaiwu's unordered solution pool and gauge symmetry properly.
    """

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Exhaustively enumerate all spin configurations with auxiliary +1."""
        size = ising_mat.shape[0]
        num_vars = size - 1
        best_val = -float("inf")
        best_spin = None
        worst_val = float("inf")
        worst_spin = None
        for bits in itertools.product((-1.0, 1.0), repeat=num_vars):
            vec = np.array((*bits, 1.0), dtype=np.float64)
            val = float(vec @ ising_mat @ vec)
            if val > best_val:
                best_val = val
                best_spin = vec
            if val < worst_val:
                worst_val = val
                worst_spin = vec
        # Put the worst row first and return the negated gauge for the best row.
        return np.stack([worst_spin, -best_spin, best_spin])


class LocalSearchSampler:
    """Deterministic multi-start single-spin-flip maximiser of ``u^T J u``."""

    def __init__(self, restarts: int = 8, seed: int = 0) -> None:
        self.restarts = restarts
        self.seed = seed

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return one locally optimal spin row per restart."""
        rng = np.random.default_rng(self.seed)
        coupling = 0.5 * (ising_mat + ising_mat.T)
        np.fill_diagonal(coupling, 0.0)
        rows = []
        for _ in range(self.restarts):
            spins = rng.choice([-1.0, 1.0], size=coupling.shape[0])
            field = coupling @ spins
            while True:
                gain = -4.0 * spins * field
                idx = int(np.argmax(gain))
                if gain[idx] <= 1e-12:
                    break
                spins[idx] = -spins[idx]
                field += 2.0 * spins[idx] * coupling[:, idx]
            rows.append(spins.copy())
        return np.stack(rows)


def test_public_exports() -> None:
    """QSparseCoding and QSparseCodingConfig are exported from the package root."""
    assert plugin.QSparseCoding is QSparseCoding
    assert plugin.QSparseCodingConfig is QSparseCodingConfig
    assert "QSparseCoding" in plugin.__all__
    assert "QSparseCodingConfig" in plugin.__all__


@pytest.mark.parametrize("mode", ["binary", "spin"])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("use_cardinality", [False, True])
@pytest.mark.parametrize("use_coupling", [False, True])
def test_ising_matrix_exact_equivalence_all_states(
    mode: str,
    use_bias: bool,
    use_cardinality: bool,
    use_coupling: bool,
) -> None:
    """Verify ``E(z) - (-u^T J u)`` is strictly constant across all ``2^K`` states."""
    torch.manual_seed(42)
    input_dim, num_atoms = 5, 6
    coupling = torch.randn(num_atoms, num_atoms, dtype=torch.float64) * 0.25 if use_coupling else None
    cfg = QSparseCodingConfig(
        sparsity_weight=0.35,
        target_sparsity=2 if use_cardinality else None,
        cardinality_penalty=0.6 if use_cardinality else 0.0,
        mode=mode,
        use_bias=use_bias,
    )
    model = QSparseCoding(
        input_dim,
        num_atoms,
        sampler=ExactEnumSampler(),
        config=cfg,
        coupling=coupling,
        dtype=torch.float64,
    )
    if use_bias:
        with torch.no_grad():
            model.bias.copy_(torch.randn(input_dim, dtype=torch.float64))

    sample = torch.randn(input_dim, dtype=torch.float64)
    ising_mat = model.ising_matrix(sample)

    assert ising_mat.shape == (num_atoms + 1, num_atoms + 1)
    assert ising_mat.dtype == np.float64
    np.testing.assert_allclose(ising_mat, ising_mat.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(ising_mat), 0.0, atol=1e-15)

    offsets = []
    for bits in itertools.product((-1.0, 1.0), repeat=num_atoms):
        u_pos = np.array((*bits, 1.0), dtype=np.float64)
        u_neg = -u_pos
        h_pos = float(-(u_pos @ ising_mat @ u_pos))
        h_neg = float(-(u_neg @ ising_mat @ u_neg))
        assert h_pos == pytest.approx(h_neg, abs=1e-12)

        code_vals = [0.5 * (b + 1.0) for b in bits] if mode == "binary" else list(bits)
        code = torch.tensor(code_vals, dtype=torch.float64)
        energy = float(model.energy(sample, code).item())
        offsets.append(energy - h_pos)

    assert max(offsets) - min(offsets) < 1e-10


@pytest.mark.parametrize("mode", ["binary", "spin"])
def test_encode_matches_brute_force_sdk_optimizer(mode: str) -> None:
    """Real Kaiwu BruteForceOptimizer finds the exact minimum-energy code."""
    torch.manual_seed(7)
    cfg = QSparseCodingConfig(
        sparsity_weight=0.2,
        target_sparsity=2,
        cardinality_penalty=0.5,
        mode=mode,
        use_bias=True,
    )
    model = QSparseCoding(
        input_dim=4,
        num_atoms=5,
        sampler=kw.classical.BruteForceOptimizer(),
        config=cfg,
        dtype=torch.float64,
    )
    with torch.no_grad():
        model.bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.1], dtype=torch.float64))

    batch = torch.randn(3, 4, dtype=torch.float64)
    codes_sdk = model.encode(batch)
    codes_exact = model.encode(batch, sampler=ExactEnumSampler())

    torch.testing.assert_close(model.energy(batch, codes_sdk), model.energy(batch, codes_exact))
    stats = model.get_last_stats()
    assert stats["num_samples"] == 3.0
    assert stats["sampler_time"] >= 0.0
    assert 0.0 <= stats["mean_sparsity"] <= 1.0


def test_ising_matches_independent_on_orthogonal_and_beats_on_correlated() -> None:
    """Exact independent thresholding matches Ising on orthogonal atoms, fails on correlated ones."""
    # Part 1: Orthogonal dictionary (non-unit norms) -> no atom coupling W^T W off-diagonal.
    ortho_dict = torch.tensor(
        [
            [1.2, 0.0, 0.0, 0.0],
            [0.0, 0.8, 0.0, 0.0],
            [0.0, 0.0, 1.5, 0.0],
            [0.0, 0.0, 0.0, 0.6],
        ],
        dtype=torch.float64,
    )
    ortho_cfg = QSparseCodingConfig(
        sparsity_weight=0.25, mode="binary", normalize_dictionary=True
    )
    ortho_model = QSparseCoding(
        input_dim=4,
        num_atoms=4,
        sampler=ExactEnumSampler(),
        config=ortho_cfg,
        dictionary=ortho_dict,
        dtype=torch.float64,
    )
    # Explicit dictionary is preserved even when normalize_dictionary=True.
    torch.testing.assert_close(ortho_model.dictionary, ortho_dict)

    torch.manual_seed(11)
    ortho_batch = torch.randn(5, 4, dtype=torch.float64) * 1.5
    ortho_thresh = ortho_cfg.sparsity_weight + 0.5 * ortho_dict.square().sum(
        dim=0, keepdim=True
    )
    ortho_independent = (ortho_batch @ ortho_dict > ortho_thresh).to(torch.float64)
    ortho_ising = ortho_model.encode(ortho_batch)
    torch.testing.assert_close(ortho_ising, ortho_independent)

    # Part 2: Highly correlated atoms -> joint Ising explains away correlated atoms.
    # Input x = a0 + a2 (exact ground-truth code is [1, 0, 1, 0]).
    # Even with exact threshold lambda + 0.5 * ||w_k||_2^2 = 0.75, a1 (0.9) and a3 (0.85)
    # still fire independently.
    dict_mat = torch.tensor(
        [
            [1.0, 0.9, 0.0, 0.0],
            [0.0, 0.43589, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.85],
            [0.0, 0.0, 0.0, 0.52678],
        ],
        dtype=torch.float64,
    )
    cfg = QSparseCodingConfig(
        sparsity_weight=0.25, mode="binary", normalize_dictionary=False
    )
    model = QSparseCoding(
        input_dim=4,
        num_atoms=4,
        sampler=ExactEnumSampler(),
        config=cfg,
        dictionary=dict_mat,
        dtype=torch.float64,
    )
    true_code = torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    signal = model.decode(true_code)

    exact_threshold = cfg.sparsity_weight + 0.5 * dict_mat.square().sum(
        dim=0, keepdim=True
    )
    independent_code = (signal @ dict_mat > exact_threshold).to(torch.float64)
    assert independent_code.sum().item() == 4.0

    # Joint Ising sparse coding recovers the exact sparse code [1, 0, 1, 0].
    inferred_code = model.encode(signal)
    torch.testing.assert_close(inferred_code, true_code)
    assert (
        model.energy(signal, inferred_code).item()
        < model.energy(signal, independent_code).item()
    )


def test_dictionary_learning_reduces_reconstruction_loss() -> None:
    """Gradient descent on QSparseCoding.loss improves reconstruction on synthetic data."""
    torch.manual_seed(123)
    input_dim, num_atoms, n_samples = 6, 4, 24
    true_dict = torch.randn(input_dim, num_atoms)
    true_dict = true_dict / true_dict.norm(dim=0, keepdim=True)
    true_codes = (torch.rand(n_samples, num_atoms) > 0.6).float()
    true_codes[:, 0] = 1.0  # ensure non-empty codes
    data = true_codes @ true_dict.T

    cfg = QSparseCodingConfig(sparsity_weight=0.05, mode="binary")
    model = QSparseCoding(
        input_dim,
        num_atoms,
        sampler=LocalSearchSampler(restarts=6, seed=1),
        config=cfg,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

    with torch.no_grad():
        initial_recon, _ = model(data)
        initial_mse = torch.mean((data - initial_recon) ** 2).item()

    for _ in range(25):
        optimizer.zero_grad()
        loss = model.loss(data)
        loss.backward()
        optimizer.step()
        model.normalize_dictionary_()

    with torch.no_grad():
        final_recon, _ = model(data)
        final_mse = torch.mean((data - final_recon) ** 2).item()
        col_norms = model.dictionary.norm(dim=0)

    assert final_mse < initial_mse * 0.5
    torch.testing.assert_close(col_norms, torch.ones(num_atoms), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["binary", "spin"])
def test_straight_through_gradient_flows_to_inputs(mode: str) -> None:
    """When straight_through=True in train mode, gradients flow back to inputs."""
    torch.manual_seed(0)
    cfg = QSparseCodingConfig(
        sparsity_weight=0.1,
        mode=mode,
        straight_through=True,
        ste_temperature=0.5,
    )
    model = QSparseCoding(4, 3, sampler=ExactEnumSampler(), config=cfg)
    x = torch.randn(2, 4, requires_grad=True)

    recon, codes = model(x)
    # Forward code values remain strictly discrete despite STE attachment.
    allowed = (codes == 0.0) | (codes == 1.0) if mode == "binary" else (codes == -1.0) | (codes == 1.0)
    assert torch.all(allowed)

    target = torch.ones_like(recon)
    ((recon - target) ** 2).mean().backward()
    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad))
    assert x.grad.abs().sum().item() > 0.0
    assert model.dictionary.grad is not None
    assert model.dictionary.grad.abs().sum().item() > 0.0

    # In eval mode, straight-through gradient is disabled on codes.
    model.eval()
    x_eval = torch.randn(2, 4, requires_grad=True)
    _, eval_codes = model(x_eval)
    assert not eval_codes.requires_grad


@pytest.mark.parametrize("mode", ["binary", "spin"])
def test_loss_ste_matches_forward_plus_loss_gradients(mode: str) -> None:
    """loss(x) attaches STE identically to loss(x, forward(x)[1]) without double STE."""
    torch.manual_seed(17)
    cfg = QSparseCodingConfig(
        sparsity_weight=0.15,
        mode=mode,
        use_bias=True,
        straight_through=True,
        ste_temperature=0.7,
    )
    model_direct = QSparseCoding(4, 3, sampler=ExactEnumSampler(), config=cfg)
    model_via_fwd = QSparseCoding(4, 3, sampler=ExactEnumSampler(), config=cfg)
    model_via_fwd.load_state_dict(model_direct.state_dict())

    x_base = torch.randn(3, 4)
    x_direct = x_base.clone().requires_grad_(True)
    x_via_fwd = x_base.clone().requires_grad_(True)

    loss_direct = model_direct.loss(x_direct)
    loss_direct.backward()

    _, fwd_codes = model_via_fwd(x_via_fwd)
    loss_via_fwd = model_via_fwd.loss(x_via_fwd, fwd_codes)
    loss_via_fwd.backward()

    torch.testing.assert_close(loss_direct, loss_via_fwd)
    assert x_direct.grad is not None
    torch.testing.assert_close(x_direct.grad, x_via_fwd.grad)
    torch.testing.assert_close(model_direct.dictionary.grad, model_via_fwd.dictionary.grad)
    torch.testing.assert_close(model_direct.bias.grad, model_via_fwd.bias.grad)


def test_half_precision_numerical_stability() -> None:
    """FP16/BF16 energy, coupling symmetrisation, and dictionary normalisation stay finite."""
    # 1. FP16 energy avoids intermediate residual^2 overflow (300^2 = 90000 > 65504).
    model_fp16 = QSparseCoding(
        1,
        1,
        dictionary=torch.tensor([[1.0]], dtype=torch.float16),
        config=QSparseCodingConfig(sparsity_weight=0.1, mode="binary"),
        dtype=torch.float16,
    )
    x_large = torch.tensor([[301.0]], dtype=torch.float16)
    z_one = torch.tensor([[1.0]], dtype=torch.float16)
    energy_fp16 = model_fp16.energy(x_large, z_one)
    assert energy_fp16.dtype == torch.float32
    assert torch.all(torch.isfinite(energy_fp16))
    assert energy_fp16.item() == pytest.approx(45000.1, rel=1e-5)

    # BF16 also accumulates cleanly in float32.
    model_bf16 = QSparseCoding(
        1,
        1,
        dictionary=torch.tensor([[1.0]], dtype=torch.bfloat16),
        config=QSparseCodingConfig(sparsity_weight=0.1, mode="binary"),
        dtype=torch.bfloat16,
    )
    energy_bf16 = model_bf16.energy(
        torch.tensor([[301.0]], dtype=torch.bfloat16),
        torch.tensor([[1.0]], dtype=torch.bfloat16),
    )
    assert energy_bf16.dtype == torch.float32
    assert torch.all(torch.isfinite(energy_bf16))

    # 2. Symmetric FP16 coupling with 40000 does not overflow 0.5 * (C + C.T) to Inf.
    sym_40k = torch.tensor([[5.0, 40000.0], [40000.0, -3.0]], dtype=torch.float16)
    model_coup_ok = QSparseCoding(2, 2, coupling=sym_40k, dtype=torch.float16)
    assert torch.all(torch.isfinite(model_coup_ok.coupling))
    torch.testing.assert_close(
        model_coup_ok.coupling,
        torch.tensor([[0.0, 40000.0], [40000.0, 0.0]], dtype=torch.float16),
    )
    # Out-of-range coupling after cast to FP16 is rejected.
    overflow_coup = torch.tensor([[0.0, 70000.0], [70000.0, 0.0]], dtype=torch.float32)
    with pytest.raises(ValueError, match="coupling must contain only finite"):
        QSparseCoding(2, 2, coupling=overflow_coup, dtype=torch.float16)

    # 3. FP16 normalize_dictionary_ preserves all-zero columns (no NaN) and normalises large ones.
    dict_edge = torch.tensor(
        [[0.0, 300.0], [0.0, 300.0], [0.0, 300.0]], dtype=torch.float16
    )
    model_norm = QSparseCoding(3, 2, dictionary=dict_edge, dtype=torch.float16)
    model_norm.normalize_dictionary_()
    assert torch.all(torch.isfinite(model_norm.dictionary))
    torch.testing.assert_close(
        model_norm.dictionary[:, 0], torch.zeros(3, dtype=torch.float16)
    )
    assert model_norm.dictionary[:, 1].float().norm().item() == pytest.approx(1.0, abs=1e-2)


def test_1d_and_empty_batch_and_dtype_handling() -> None:
    """Handle 1D inputs, empty batches, float16/float64 conversions, and state_dict."""
    torch.manual_seed(5)
    model = QSparseCoding(
        4,
        3,
        sampler=ExactEnumSampler(),
        config=QSparseCodingConfig(use_bias=True),
        dtype=torch.float64,
    )

    # 1D input round-trip
    vec = torch.randn(4, dtype=torch.float32)
    recon_1d, code_1d = model(vec)
    assert recon_1d.shape == (4,)
    assert code_1d.shape == (3,)
    assert recon_1d.dtype == torch.float64
    assert model.energy(vec, code_1d).ndim == 0

    # Empty batch
    empty_x = torch.empty((0, 4), dtype=torch.float64)
    recon_empty, code_empty = model(empty_x)
    assert recon_empty.shape == (0, 4)
    assert code_empty.shape == (0, 3)
    assert model.get_last_stats()["num_samples"] == 0.0
    empty_loss = model.loss(empty_x)
    assert empty_loss.item() == 0.0
    empty_loss.backward()

    # Half-precision conversion keeps Ising solving finite in float64
    model_half = model.to(dtype=torch.float16)
    x_half = torch.randn(2, 4, dtype=torch.float16)
    recon_h, code_h = model_half(x_half)
    assert recon_h.dtype == torch.float16
    assert code_h.dtype == torch.float16
    assert torch.all(torch.isfinite(recon_h))

    # state_dict round-trip (including non-zero coupling buffer)
    coup_init = torch.tensor(
        [[0.0, 0.3, -0.2], [0.3, 0.0, 0.4], [-0.2, 0.4, 0.0]],
        dtype=torch.float16,
    )
    model_with_coup = QSparseCoding(
        4,
        3,
        sampler=ExactEnumSampler(),
        config=QSparseCodingConfig(use_bias=True),
        coupling=coup_init,
        dtype=torch.float16,
    )
    with torch.no_grad():
        model_with_coup.dictionary.copy_(model_half.dictionary)
        model_with_coup.bias.copy_(model_half.bias)

    restored = QSparseCoding(
        4,
        3,
        sampler=ExactEnumSampler(),
        config=QSparseCodingConfig(use_bias=True),
        coupling=torch.zeros(3, 3, dtype=torch.float16),
        dtype=torch.float16,
    )
    restored.load_state_dict(model_with_coup.state_dict())
    torch.testing.assert_close(restored.dictionary, model_with_coup.dictionary)
    torch.testing.assert_close(restored.bias, model_with_coup.bias)
    torch.testing.assert_close(restored.coupling, model_with_coup.coupling)
    np.testing.assert_allclose(
        restored.ising_matrix(x_half[0]), model_with_coup.ising_matrix(x_half[0])
    )
    torch.testing.assert_close(
        restored.encode(x_half), model_with_coup.encode(x_half)
    )


def test_caller_context_is_entered_during_encode() -> None:
    """Encoding wraps sampler.solve inside kpp_caller_context."""
    entered = []

    class TrackingContext:
        def __enter__(self):
            entered.append("enter")

        def __exit__(self, exc_type, exc_val, exc_tb):
            entered.append("exit")
            return False

    model = QSparseCoding(3, 2, sampler=ExactEnumSampler())
    with patch.object(qsc_module, "kpp_caller_context", return_value=TrackingContext()):
        model.encode(torch.randn(2, 3))
    assert entered == ["enter", "exit", "enter", "exit"]


def test_validation_and_error_paths() -> None:
    """Invalid configuration, inputs, or malformed sampler outputs raise clearly."""
    with pytest.raises(ValueError, match="sparsity_weight"):
        QSparseCodingConfig(sparsity_weight=-0.1)
    with pytest.raises(TypeError, match="sparsity_weight"):
        QSparseCodingConfig(sparsity_weight=True)
    with pytest.raises(ValueError, match="target_sparsity"):
        QSparseCodingConfig(target_sparsity=-1)
    with pytest.raises(ValueError, match="target_sparsity"):
        QSparseCodingConfig(cardinality_penalty=1.0, target_sparsity=None)
    with pytest.raises(ValueError, match="mode"):
        QSparseCodingConfig(mode="ternary")
    with pytest.raises(TypeError, match="ste_temperature"):
        QSparseCodingConfig(ste_temperature=True)
    with pytest.raises(ValueError, match="ste_temperature"):
        QSparseCodingConfig(ste_temperature=0.0)
    with pytest.raises(ValueError, match="input_dim"):
        QSparseCoding(0, 3)
    with pytest.raises(ValueError, match="num_atoms"):
        QSparseCoding(3, 0)
    with pytest.raises(ValueError, match="target_sparsity"):
        QSparseCoding(3, 2, config=QSparseCodingConfig(target_sparsity=3))
    with pytest.raises(ValueError, match="dictionary"):
        QSparseCoding(3, 2, dictionary=torch.zeros(2, 2))
    with pytest.raises(ValueError, match="dictionary must contain only finite"):
        QSparseCoding(3, 2, dictionary=torch.full((3, 2), float("nan")))
    with pytest.raises(ValueError, match="coupling"):
        QSparseCoding(3, 2, coupling=torch.zeros(3, 3))
    with pytest.raises(ValueError, match="coupling must contain only finite"):
        QSparseCoding(3, 2, coupling=torch.full((2, 2), float("inf")))

    model = QSparseCoding(3, 2)
    with pytest.raises(ValueError, match="requires a sampler"):
        model.encode(torch.zeros(1, 3))
    with pytest.raises(ValueError, match="expected input width"):
        model.encode(torch.zeros(4), sampler=ExactEnumSampler())
    with pytest.raises(ValueError, match="expected input width"):
        model.encode(torch.zeros(1, 4), sampler=ExactEnumSampler())
    with pytest.raises(ValueError, match="1D or 2D tensor"):
        model.encode(torch.zeros(1, 1, 3), sampler=ExactEnumSampler())
    with pytest.raises(ValueError, match="finite"):
        model.encode(torch.tensor([[1.0, float("nan"), 0.0]]), sampler=ExactEnumSampler())
    with pytest.raises(ValueError, match="1D tensor of length"):
        model.ising_matrix(torch.zeros(1, 3))
    with pytest.raises(ValueError, match="finite"):
        model.ising_matrix(torch.tensor([1.0, float("inf"), 0.0]))
    with pytest.raises(ValueError, match="codes must have shape"):
        model.energy(torch.zeros(2, 3), torch.zeros(2, 5))
    with pytest.raises(ValueError, match="codes must have last dimension"):
        model.decode(torch.zeros(2, 5))
    assert model.energy(torch.empty((0, 3)), torch.empty((0, 2))).shape == (0,)
    assert model.loss(torch.zeros(1, 3), codes=torch.zeros(2)).ndim == 0

    class BadShapeSampler:
        def solve(self, _mat):
            return np.ones((1, 2))

    class BadSpinSampler:
        def solve(self, mat):
            return np.zeros((1, mat.shape[0]))

    with pytest.raises(RuntimeError, match="spin rows of length"):
        model.encode(torch.zeros(1, 3), sampler=BadShapeSampler())
    with pytest.raises(RuntimeError, match=r"\{-1, \+1\}"):
        model.encode(torch.zeros(1, 3), sampler=BadSpinSampler())


def test_digits_example_runs_offline_and_beats_thresholding() -> None:
    """The offline digits sparse coding example runs end-to-end on CPU."""
    example_path = (
        Path(__file__).resolve().parents[1]
        / "example/qsparse_coding/digits_sparse_coding.py"
    )
    spec = importlib.util.spec_from_file_location("qsparse_digits_example", example_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    args = module.parse_args(["--solver", "local"])
    metrics = module.run_experiment(args)
    assert metrics["ising_energy"] < metrics["greedy_energy"]
    assert metrics["ising_mse"] < metrics["greedy_mse"]


@pytest.mark.kaiwu_license
def test_real_kaiwu_sa_optimizer_end_to_end() -> None:
    """Run QSparseCoding with Kaiwu's real SimulatedAnnealingOptimizer."""
    torch.manual_seed(0)
    sampler = kw.classical.SimulatedAnnealingOptimizer(
        initial_temperature=20,
        alpha=0.95,
        cutoff_temperature=1e-2,
        iterations_per_t=20,
        size_limit=5,
    )
    model = QSparseCoding(
        input_dim=6,
        num_atoms=5,
        sampler=sampler,
        config=QSparseCodingConfig(sparsity_weight=0.1, mode="binary"),
    )
    batch = torch.randn(4, 6)
    recon, codes = model(batch)
    assert recon.shape == (4, 6)
    assert codes.shape == (4, 5)
    assert torch.all((codes == 0.0) | (codes == 1.0))
    loss = model.loss(batch, codes)
    loss.backward()
    assert model.dictionary.grad is not None
    assert torch.all(torch.isfinite(model.dictionary.grad))

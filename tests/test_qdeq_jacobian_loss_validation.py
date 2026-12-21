# -*- coding: utf-8 -*-
"""Regression tests for QDEQ jacobian_loss and jac_loss_vecs probe count validation."""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import numbers
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig


class _IntSubclass(int):
    """Custom int subclass that should be accepted as an integer probe count."""


class _BrokenIntegral(numbers.Integral):
    """Custom numbers.Integral whose __int__ fails."""

    def __int__(self):
        raise ValueError("broken integral")

    def __index__(self):
        raise ValueError("broken index")

    def __abs__(self):
        return self

    def __add__(self, other):
        return NotImplemented

    def __and__(self, other):
        return NotImplemented

    def __ceil__(self):
        return self

    def __eq__(self, other):
        return False

    def __floor__(self):
        return self

    def __floordiv__(self, other):
        return NotImplemented

    def __invert__(self):
        return self

    def __le__(self, other):
        return False

    def __lshift__(self, other):
        return NotImplemented

    def __lt__(self, other):
        return False

    def __mod__(self, other):
        return NotImplemented

    def __mul__(self, other):
        return NotImplemented

    def __neg__(self):
        return self

    def __or__(self, other):
        return NotImplemented

    def __pos__(self):
        return self

    def __pow__(self, exponent, modulus=None):
        return NotImplemented

    def __radd__(self, other):
        return NotImplemented

    def __rand__(self, other):
        return NotImplemented

    def __rfloordiv__(self, other):
        return NotImplemented

    def __rlshift__(self, other):
        return NotImplemented

    def __rmod__(self, other):
        return NotImplemented

    def __rmul__(self, other):
        return NotImplemented

    def __ror__(self, other):
        return NotImplemented

    def __round__(self, ndigits=None):
        return self

    def __rpow__(self, base):
        return NotImplemented

    def __rrshift__(self, other):
        return NotImplemented

    def __rshift__(self, other):
        return NotImplemented

    def __rtruediv__(self, other):
        return NotImplemented

    def __rxor__(self, other):
        return NotImplemented

    def __truediv__(self, other):
        return NotImplemented

    def __trunc__(self):
        return self

    def __xor__(self, other):
        return NotImplemented


@dataclass
class _FalsyConfig(QDEQConfig):
    """QDEQConfig subclass whose truthiness is False."""

    def __bool__(self):
        return False


class _CountingLayer(torch.nn.Module):
    """Simple contraction layer that counts forward calls."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
        self.calls = 0

    def reset_calls(self) -> None:
        """Reset the forward call counter."""
        self.calls = 0

    def forward(self, z, x):
        """Returns ``scale * z + x`` and increments call counter."""
        self.calls += 1
        return self.scale * z + x


class _CountingQDEQ(QDEQ):
    """QDEQ subclass with deterministic fixed-point solver and solve call counter."""

    def __init__(self, layer, config=None):
        super().__init__(layer, sampler=None, config=config)
        self.solve_calls = 0

    def solve_fixed_point(self, func, z0):
        """Runs 20 plain fixed-point iterations and records invocation."""
        self.solve_calls += 1
        z = z0
        for _ in range(20):
            z = func(z)
        return z, {"nstep": 20, "residual": 0.0}


INVALID_NON_INTEGRAL_VALUES = [
    True,
    False,
    np.bool_(True),
    np.bool_(False),
    0.0,
    1.0,
    1.5,
    -1.0,
    float("nan"),
    float("inf"),
    float("-inf"),
    np.float32(1.0),
    np.float64(2.0),
    np.nan,
    np.inf,
    1 + 0j,
    Fraction(2, 1),
    Fraction(3, 2),
    Decimal("2"),
    Decimal("1.5"),
    "1",
    b"1",
    bytearray(b"1"),
    memoryview(b"1"),
    None,
    [1],
    (1,),
    np.array(1),
    np.array([1]),
    np.ma.masked,
    torch.tensor(1),
    torch.tensor(True),
    torch.sparse_coo_tensor([[0]], [1], (1,), check_invariants=True),
    torch.empty((), dtype=torch.int64, device="meta"),
    _BrokenIntegral(),
]


@pytest.mark.parametrize(
    "bad_vecs",
    [
        0,
        -1,
        -100,
        -(2**100),
        np.int64(0),
        np.int64(-1),
        np.uint64(0),
        *INVALID_NON_INTEGRAL_VALUES,
    ],
)
def test_jacobian_loss_rejects_invalid_vecs_before_rng_or_autograd(bad_vecs):
    """Invalid vecs fails fast with ValueError without touching RNG or autograd."""
    z = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    new_z = 0.5 * z
    rng_before = torch.get_rng_state()

    with pytest.raises(ValueError, match=r"vecs must be a positive integer"):
        QDEQ.jacobian_loss(new_z, z, vecs=bad_vecs)

    assert torch.equal(torch.get_rng_state(), rng_before)

    # Also verify non-grad dummy tensors fail on vecs validation first (fail-fast).
    plain = torch.zeros(2, 4)
    with pytest.raises(ValueError, match=r"vecs must be a positive integer"):
        QDEQ.jacobian_loss(plain, plain, vecs=bad_vecs)


@pytest.mark.parametrize(
    "valid_vecs",
    [
        1,
        2,
        np.int32(1),
        np.int64(2),
        np.uint8(2),
        np.uint64(2),
        _IntSubclass(2),
    ],
)
def test_jacobian_loss_accepts_positive_integral_counts_and_differentiates(valid_vecs):
    """Positive Python ints, NumPy integers, and int subclasses run cleanly."""
    scale = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    z = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    new_z = scale * z

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loss = QDEQ.jacobian_loss(new_z, z, vecs=valid_vecs)

    assert caught == []
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
    assert scale.grad is not None
    assert torch.isfinite(scale.grad)


@pytest.mark.parametrize(
    "bad_cfg_vecs",
    [
        -1,
        -10,
        np.int64(-1),
        *INVALID_NON_INTEGRAL_VALUES,
    ],
)
def test_qdeq_config_and_init_reject_invalid_jac_loss_vecs(bad_cfg_vecs):
    """QDEQConfig and QDEQ.__init__ both reject invalid jac_loss_vecs values."""
    with pytest.raises(ValueError, match=r"jac_loss_vecs must be a non-negative integer"):
        QDEQConfig(jac_loss_vecs=bad_cfg_vecs)

    # Pre-mutated QDEQConfig must also be caught by QDEQ.__init__.
    cfg = QDEQConfig()
    cfg.jac_loss_vecs = bad_cfg_vecs
    with pytest.raises(ValueError, match=r"jac_loss_vecs must be a non-negative integer"):
        _CountingQDEQ(_CountingLayer(), config=cfg)


def test_qdeq_init_accepts_and_validates_duck_typed_config():
    """Non-QDEQConfig SimpleNamespace configs are validated on construction."""
    valid_ns = SimpleNamespace(
        stop_mode="rel",
        jac_loss_vecs=2,
        b_thres=25,
        b_eps=1e-3,
        anderson_m=6,
        anderson_lam=1e-4,
    )
    deq = _CountingQDEQ(_CountingLayer(), config=valid_ns)
    assert deq.config is valid_ns
    out = deq(torch.randn(2, 4, dtype=torch.float64, requires_grad=True))
    assert deq.last_jac_loss is not None and torch.isfinite(deq.last_jac_loss)
    assert torch.all(torch.isfinite(out))

    invalid_ns = SimpleNamespace(stop_mode="rel", jac_loss_vecs=-1)
    with pytest.raises(ValueError, match=r"jac_loss_vecs must be a non-negative integer"):
        _CountingQDEQ(_CountingLayer(), config=invalid_ns)


def test_qdeq_init_preserves_falsy_custom_config():
    """Falsy custom QDEQConfig instances are respected rather than silently replaced."""
    cfg = _FalsyConfig(jac_loss_vecs=2)
    deq = _CountingQDEQ(_CountingLayer(), config=cfg)
    assert deq.config is cfg

    # Mutating a falsy config to invalid must be caught by QDEQ.__init__.
    bad_cfg = _FalsyConfig()
    bad_cfg.jac_loss_vecs = -1
    with pytest.raises(ValueError, match=r"jac_loss_vecs must be a non-negative integer"):
        _CountingQDEQ(_CountingLayer(), config=bad_cfg)


@pytest.mark.parametrize("bad_mutated_vecs", [-1, True, False, 1.5, 0.0, float("nan"), None])
@pytest.mark.parametrize("training", [True, False])
def test_qdeq_forward_fails_fast_on_mutated_jac_loss_vecs(bad_mutated_vecs, training):
    """Post-init mutation of config.jac_loss_vecs fails before solver or layer runs."""
    layer = _CountingLayer()
    deq = _CountingQDEQ(layer, config=QDEQConfig(jac_loss_vecs=0))
    deq.train(training)
    deq.config.jac_loss_vecs = bad_mutated_vecs
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)

    with pytest.raises(ValueError, match=r"jac_loss_vecs must be a non-negative integer"):
        deq(x)

    assert deq.solve_calls == 0
    assert layer.calls == 0


@pytest.mark.parametrize("zero_val", [0, np.int64(0), np.uint64(0)])
def test_qdeq_forward_zero_jac_loss_vecs_disables_regularizer(zero_val):
    """Zero jac_loss_vecs cleanly disables Jacobian regularization."""
    layer = _CountingLayer()
    deq = _CountingQDEQ(layer, config=QDEQConfig(jac_loss_vecs=zero_val)).train()
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    out = deq(x)
    assert deq.last_jac_loss is None
    assert torch.all(torch.isfinite(out))


@pytest.mark.parametrize("pos_val", [2, np.int64(2), np.uint64(2)])
def test_qdeq_forward_positive_integral_jac_loss_vecs_computes_finite_loss(pos_val):
    """Positive Python/NumPy integer jac_loss_vecs works end-to-end in forward/backward."""
    layer = _CountingLayer()
    deq = _CountingQDEQ(layer, config=QDEQConfig(jac_loss_vecs=pos_val)).train()
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = deq(x)
        assert deq.last_jac_loss is not None
        assert torch.isfinite(deq.last_jac_loss)
        assert deq.last_jac_loss.item() > 0.0
        (out.sum() + deq.last_jac_loss).backward()

    assert caught == []
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))
    assert layer.scale.grad is not None and torch.isfinite(layer.scale.grad)


def test_jacobian_loss_default_instance_and_multi_probe_parity():
    """Default vecs=1, instance call, multi-probe parity, and large config ints work."""
    z = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    new_z = 0.5 * z
    deq = _CountingQDEQ(_CountingLayer())

    torch.manual_seed(123)
    loss_default = QDEQ.jacobian_loss(new_z, z)
    torch.manual_seed(123)
    loss_instance = deq.jacobian_loss(new_z, z, vecs=np.uint64(1))
    torch.testing.assert_close(loss_default, loss_instance, rtol=0.0, atol=0.0)

    # Multi-probe bit-identical parity across int, np.int64, and int subclass.
    torch.manual_seed(456)
    loss_py3 = QDEQ.jacobian_loss(new_z, z, vecs=3)
    torch.manual_seed(456)
    loss_np3 = QDEQ.jacobian_loss(new_z, z, vecs=np.int64(3))
    torch.manual_seed(456)
    loss_sub3 = QDEQ.jacobian_loss(new_z, z, vecs=_IntSubclass(3))
    torch.testing.assert_close(loss_py3, loss_np3, rtol=0.0, atol=0.0)
    torch.testing.assert_close(loss_py3, loss_sub3, rtol=0.0, atol=0.0)

    # Large positive Python and uint64 ints are valid config counts without warnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg_big = QDEQConfig(jac_loss_vecs=2**100)
        cfg_u64 = QDEQConfig(jac_loss_vecs=np.uint64(2**63))
        assert cfg_big.jac_loss_vecs == 2**100
        assert cfg_u64.jac_loss_vecs == np.uint64(2**63)
    assert caught == []


def test_qdeq_forward_invalid_mutation_is_zero_alloc_and_atomic(monkeypatch):
    """Invalid mutated jac_loss_vecs fails before z0 allocation and preserves prior state."""
    layer = _CountingLayer()
    deq_state = _CountingQDEQ(layer, config=QDEQConfig(jac_loss_vecs=2)).train()
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    deq_state(x)
    prev_loss = deq_state.last_jac_loss
    prev_stats = deq_state.get_last_stats()
    assert prev_loss is not None
    assert prev_stats["forward_nstep"] == 20

    layer.reset_calls()
    deq_state.solve_calls = 0
    zeros_like_calls = 0
    orig_zeros_like = torch.zeros_like

    def _counting_zeros_like(*args, **kwargs):
        nonlocal zeros_like_calls
        zeros_like_calls += 1
        return orig_zeros_like(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros_like", _counting_zeros_like)
    deq_state.config.jac_loss_vecs = -1

    with pytest.raises(ValueError, match=r"jac_loss_vecs must be a non-negative integer"):
        deq_state(x)
    with torch.no_grad(), pytest.raises(
        ValueError, match=r"jac_loss_vecs must be a non-negative integer"
    ):
        deq_state(x)
    with torch.inference_mode(), pytest.raises(
        ValueError, match=r"jac_loss_vecs must be a non-negative integer"
    ):
        deq_state(x)

    assert zeros_like_calls == 0
    assert deq_state.solve_calls == 0
    assert layer.calls == 0
    assert deq_state.last_jac_loss is prev_loss
    assert deq_state.get_last_stats() == prev_stats

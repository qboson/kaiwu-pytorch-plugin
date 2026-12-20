"""Regression tests for CPU float64 promotion and input/target device alignment in EP."""

from __future__ import annotations

import copy
import itertools

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.equilibrium_propagation import (
    EPConv2d,
    EPLinear,
    EquilibriumPropagation,
)


class _EnumerateSampler:  # pylint: disable=too-few-public-methods
    """Exact offline enumerator returning all 2^n spin states with aux spin +1."""

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return every +-1 spin assignment with auxiliary spin +1."""
        n_spins = ising_mat.shape[0] - 1
        return np.asarray(
            [list(row) + [1.0] for row in itertools.product((-1.0, 1.0), repeat=n_spins)],
            dtype=np.float64,
        )


class _NoFloat64AcceleratorTensor(torch.Tensor):
    """CPU-runnable Tensor subclass enforcing the MPS non-float64 contract.

    Calling ``.to(torch.float64)`` or ``.double()`` before ``.cpu()`` raises the
    same ``TypeError`` raised by PyTorch MPS when promoting a device tensor to
    ``float64`` prior to host transfer. Calling ``.cpu()`` returns a standard
    plain CPU ``torch.Tensor`` that supports ``float64``.
    """

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data.detach().clone())

    def cpu(self, memory_format=torch.preserve_format):
        """Transfer to plain host CPU tensor that permits float64 promotion."""
        return self.as_subclass(torch.Tensor).cpu(memory_format=memory_format)

    def to(self, *args, **kwargs):
        """Reject float64 casts unless explicitly moving to CPU first."""
        dtype = kwargs.get("dtype")
        device = kwargs.get("device")
        for arg in args:
            if isinstance(arg, torch.dtype):
                dtype = arg
            elif isinstance(arg, (torch.device, str)):
                device = arg
            elif isinstance(arg, torch.Tensor):
                dtype = arg.dtype
                device = arg.device
        moving_to_cpu = device is not None and torch.device(device).type == "cpu"
        if dtype == torch.float64 and not moving_to_cpu:
            raise TypeError(
                "Cannot convert a non-float64 accelerator Tensor to float64 dtype "
                "before moving to CPU."
            )
        plain = self.as_subclass(torch.Tensor)
        if moving_to_cpu:
            return plain.to(*args, **kwargs)
        result = plain.to(*args, **kwargs)
        if result.dtype == torch.float64:
            raise TypeError(
                "Cannot convert a non-float64 accelerator Tensor to float64 dtype "
                "before moving to CPU."
            )
        return _NoFloat64AcceleratorTensor(result)

    def double(self, memory_format=torch.preserve_format):
        """Reject .double() prior to .cpu()."""
        del memory_format
        raise TypeError(
            "Cannot convert a non-float64 accelerator Tensor to float64 dtype "
            "before moving to CPU."
        )

    def detach(self):
        """Preserve non-float64 accelerator semantics across .detach()."""
        return _NoFloat64AcceleratorTensor(self.as_subclass(torch.Tensor).detach())

    def reshape(self, *shape):
        """Preserve non-float64 accelerator semantics across .reshape()."""
        return _NoFloat64AcceleratorTensor(
            self.as_subclass(torch.Tensor).reshape(*shape)
        )


class _AcceleratorGuardLayer(nn.Module):
    """Wraps an EPLinear or EPConv2d layer to return non-float64 accelerator tensors."""

    def __init__(self, inner: EPLinear | EPConv2d) -> None:
        super().__init__()
        self.inner = inner
        self.in_features = inner.in_features
        self.out_features = inner.out_features
        self.weight = inner.weight
        self.bias = inner.bias

    def drive(self, previous: torch.Tensor) -> torch.Tensor:
        """Delegate drive and wrap output as a non-float64 accelerator tensor."""
        plain = previous.as_subclass(torch.Tensor) if isinstance(previous, _NoFloat64AcceleratorTensor) else previous
        return _NoFloat64AcceleratorTensor(self.inner.drive(plain))

    def coupling(self) -> torch.Tensor:
        """Delegate coupling and wrap output as a non-float64 accelerator tensor."""
        return _NoFloat64AcceleratorTensor(self.inner.coupling())

    def bias_vector(self) -> torch.Tensor:
        """Delegate bias_vector and wrap output as a non-float64 accelerator tensor."""
        return _NoFloat64AcceleratorTensor(self.inner.bias_vector())


def _build_linear_model(dtype: torch.dtype = torch.float32, seed: int = 0) -> EquilibriumPropagation:
    model = EquilibriumPropagation(layer_sizes=(3, 3, 2), dtype=dtype)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen, dtype=dtype))
    return model


def _build_conv_model(dtype: torch.dtype = torch.float32, seed: int = 3) -> EquilibriumPropagation:
    layers = [
        EPLinear(2, 4, dtype=dtype),
        EPConv2d((1, 2, 2), out_channels=2, kernel_size=2, dtype=dtype),
        EPLinear(2, 2, dtype=dtype),
    ]
    model = EquilibriumPropagation(layers)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen, dtype=dtype))
    return model


@pytest.mark.parametrize("factory, width", [(_build_linear_model, 3), (_build_conv_model, 2)])
@pytest.mark.parametrize("beta", [0.0, 1.3])
def test_ising_matrix_transfers_to_cpu_before_float64_promotion(
    factory, width: int, beta: float
) -> None:
    """CPU-only CI regression: bias, drive, coupling, and target must move to CPU before float64."""
    reference = factory(dtype=torch.float32)
    guarded = EquilibriumPropagation(
        [_AcceleratorGuardLayer(copy.deepcopy(layer)) for layer in reference.layers]
    )
    inputs_plain = torch.linspace(-0.7, 0.9, width, dtype=torch.float32)
    target_plain = torch.tensor([1.0, -1.0], dtype=torch.float32)
    inputs_guarded = _NoFloat64AcceleratorTensor(inputs_plain)
    target_guarded = _NoFloat64AcceleratorTensor(target_plain)

    expected = reference.ising_matrix(inputs_plain, target_plain, beta=beta)
    actual = guarded.ising_matrix(inputs_guarded, target_guarded, beta=beta)

    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, actual.T)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("factory, width", [(_build_linear_model, 3), (_build_conv_model, 2)])
@pytest.mark.parametrize("beta", [0.0, 1.3])
def test_equilibrate_batch_transfers_to_cpu_before_float64_promotion(
    factory, width: int, beta: float
) -> None:
    """CPU-only CI regression: batched Ising path must move to CPU before float64."""
    reference = factory(dtype=torch.float32)
    guarded = EquilibriumPropagation(
        [_AcceleratorGuardLayer(copy.deepcopy(layer)) for layer in reference.layers]
    )
    inputs_plain = torch.linspace(-0.7, 0.9, 2 * width, dtype=torch.float32).reshape(2, width)
    target_plain = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32)
    sampler = _EnumerateSampler()

    expected = reference.equilibrate(inputs_plain, sampler, target_plain, beta=beta)
    actual = guarded.equilibrate(inputs_plain, sampler, target_plain, beta=beta)

    for actual_layer, expected_layer in zip(actual, expected):
        torch.testing.assert_close(actual_layer, expected_layer, rtol=0.0, atol=0.0)


def test_ising_matrix_passes_layer_device_and_dtype_to_first_layer_input() -> None:
    """First-layer drive must receive inputs aligned to both layer.weight.device and dtype."""
    recorded: list[tuple[torch.device | None, torch.dtype | None]] = []

    class _TrackingInput(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data.detach().clone())

        def reshape(self, *shape):
            return _TrackingInput(self.as_subclass(torch.Tensor).reshape(*shape))

        def to(self, *args, **kwargs):
            dtype = kwargs.get("dtype")
            device = kwargs.get("device")
            for arg in args:
                if isinstance(arg, torch.dtype):
                    dtype = arg
                elif isinstance(arg, (torch.device, str)):
                    device = torch.device(arg)
            if isinstance(device, str):
                device = torch.device(device)
            recorded.append((device, dtype))
            return self.as_subclass(torch.Tensor).to(*args, **kwargs)

    model = _build_linear_model(dtype=torch.float32)
    tracked_input = _TrackingInput(torch.tensor([0.3, -0.7, 0.5], dtype=torch.float64))
    matrix = model.ising_matrix(tracked_input)

    assert matrix.dtype == np.float64
    assert len(recorded) == 1
    assert recorded[0] == (model.layers[0].weight.device, model.layers[0].weight.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
def test_ising_matrix_cpu_energy_identity_preserved_across_dtypes(dtype: torch.dtype) -> None:
    """Moving to CPU before float64 preserves the exact EP Ising energy identity on CPU."""
    model = _build_conv_model(dtype=dtype)
    inputs = torch.tensor([[0.4, -0.2]], dtype=dtype)
    target = torch.tensor([[-1.0, 1.0]], dtype=dtype)
    beta = 1.25
    ising = model.ising_matrix(inputs[0], target[0], beta=beta)
    assert ising.dtype == np.float64
    np.testing.assert_allclose(ising, ising.T, rtol=0.0, atol=0.0)

    widths = list(model.layer_sizes[1:])
    gaps = []
    for spin_tuple in itertools.product((-1.0, 1.0), repeat=sum(widths)):
        flat = torch.tensor([spin_tuple], dtype=dtype)
        states = list(torch.split(flat, widths, dim=1))
        full = np.append(np.asarray(spin_tuple, dtype=np.float64), 1.0)
        hamiltonian = float(-full @ ising @ full)
        cost = 0.5 * ((states[-1].double() - target.double()) ** 2).sum(-1)
        energy = float((model.energy(inputs, states).detach().double() + beta * cost).item())
        gaps.append(energy - hamiltonian)

    tol = 1e-9 if dtype == torch.float64 else (1e-4 if dtype == torch.float32 else 5e-2)
    np.testing.assert_allclose(gaps, gaps[0], rtol=0.0, atol=tol)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
@pytest.mark.parametrize("factory, width", [(_build_linear_model, 3), (_build_conv_model, 2)])
def test_mps_end_to_end_ising_equilibrate_and_training_match_cpu(factory, width: int) -> None:
    """Linear and conv EP networks run ising_matrix, equilibrate, and SGD on Apple Silicon MPS."""
    cpu_model = factory(dtype=torch.float32)
    mps_model = copy.deepcopy(cpu_model).to("mps")

    x_cpu = torch.linspace(-0.7, 0.9, 2 * width, dtype=torch.float32).reshape(2, width)
    y_cpu = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32)
    x_mps = x_cpu.to("mps")
    y_mps = y_cpu.to("mps")
    sampler = _EnumerateSampler()

    for beta in (0.0, 1.5):
        mat_cpu = cpu_model.ising_matrix(x_cpu[0], y_cpu[0], beta=beta)
        mat_mps = mps_model.ising_matrix(x_mps[0], y_mps[0], beta=beta)
        assert mat_mps.dtype == np.float64
        np.testing.assert_allclose(mat_mps, mat_cpu, rtol=1e-5, atol=1e-5)

    free_cpu = cpu_model.equilibrate(x_cpu, sampler)
    nudged_cpu = cpu_model.equilibrate(x_cpu, sampler, y_cpu, beta=1.5)
    free_mps = mps_model.equilibrate(x_mps, sampler)
    nudged_mps = mps_model.equilibrate(x_mps, sampler, y_mps, beta=1.5)

    for state in free_mps + nudged_mps:
        assert state.device.type == "mps"
        assert state.dtype == torch.float32
    for actual, expected in zip(free_mps + nudged_mps, free_cpu + nudged_cpu):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0.0, atol=0.0)

    loss_cpu = cpu_model.objective(x_cpu, free_cpu, nudged_cpu, beta=1.5)
    loss_cpu.backward()
    loss_mps = mps_model.objective(x_mps, free_mps, nudged_mps, beta=1.5)
    loss_mps.backward()
    torch.testing.assert_close(loss_mps.cpu(), loss_cpu, rtol=1e-5, atol=1e-5)
    for param_cpu, param_mps in zip(cpu_model.parameters(), mps_model.parameters()):
        torch.testing.assert_close(param_mps.grad.cpu(), param_cpu.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_cross_device_inputs_and_targets_with_mps_model() -> None:
    """CPU inputs/targets with an MPS model (and vice versa) align cleanly in ising_matrix."""
    cpu_model = _build_conv_model(dtype=torch.float32)
    mps_model = copy.deepcopy(cpu_model).to("mps")

    x_cpu = torch.tensor([[0.4, -0.2]], dtype=torch.float32)
    y_cpu = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    expected = cpu_model.ising_matrix(x_cpu[0], y_cpu[0], beta=1.2)

    # MPS model with CPU input + CPU target
    mat_mps_from_cpu = mps_model.ising_matrix(x_cpu[0], y_cpu[0], beta=1.2)
    np.testing.assert_allclose(mat_mps_from_cpu, expected, rtol=1e-5, atol=1e-5)

    # MPS model with MPS input + CPU target
    mat_mixed = mps_model.ising_matrix(x_cpu[0].to("mps"), y_cpu[0], beta=1.2)
    np.testing.assert_allclose(mat_mixed, expected, rtol=1e-5, atol=1e-5)

    # CPU model with MPS input + MPS target
    mat_cpu_from_mps = cpu_model.ising_matrix(x_cpu[0].to("mps"), y_cpu[0].to("mps"), beta=1.2)
    np.testing.assert_allclose(mat_cpu_from_mps, expected, rtol=1e-5, atol=1e-5)

    # Full equilibrate on MPS model given CPU inputs & targets
    states = mps_model.equilibrate(x_cpu, _EnumerateSampler(), y_cpu, beta=1.2)
    assert all(state.device.type == "mps" for state in states)

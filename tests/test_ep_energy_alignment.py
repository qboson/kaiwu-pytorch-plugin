"""Regression tests for EquilibriumPropagation.energy and objective input alignment."""

import pytest
import torch

from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation


def _make_linear_ep(dtype=torch.float32, output_penalty=0.5, device=None):
    """Build a deterministic 4-3-2 linear EP model."""
    gen = torch.Generator().manual_seed(11)
    model = EquilibriumPropagation(
        layer_sizes=(4, 3, 2),
        output_penalty=output_penalty,
        dtype=dtype,
        device=device,
    )
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen, dtype=dtype))
    return model


def _make_conv_ep(dtype=torch.float32, output_penalty=0.75, device=None):
    """Build a deterministic EPConv2d -> EPLinear model."""
    gen = torch.Generator().manual_seed(19)
    layers = [
        EPConv2d(
            (1, 2, 2), out_channels=2, kernel_size=2, dtype=dtype, device=device
        ),
        EPLinear(2, 2, dtype=dtype, device=device),
    ]
    model = EquilibriumPropagation(layers, output_penalty=output_penalty)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen, dtype=dtype))
    return model


@pytest.mark.parametrize("spin_dtype", [torch.int8, torch.int64, torch.float64])
def test_linear_energy_and_objective_accept_integer_and_mismatched_float_spins(
    spin_dtype,
):
    """energy() and objective() handle int8/int64 +-1 spins and float64 inputs on float32 models."""
    model = _make_linear_ep(dtype=torch.float32, output_penalty=0.5)
    x_ref = torch.tensor(
        [[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, 1.0, -1.0]], dtype=torch.float32
    )
    free_ref = [
        torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]], dtype=torch.float32),
        torch.tensor([[-1.0, 1.0], [1.0, -1.0]], dtype=torch.float32),
    ]
    nudged_ref = [
        torch.tensor([[1.0, 1.0, -1.0], [1.0, -1.0, 1.0]], dtype=torch.float32),
        torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32),
    ]

    expected_energy = model.energy(x_ref, free_ref)
    model.zero_grad(set_to_none=True)
    expected_loss = model.objective(x_ref, free_ref, nudged_ref, beta=0.5)
    expected_loss.backward()
    expected_grads = [p.grad.detach().clone() for p in model.parameters()]

    x_cast = x_ref.to(dtype=spin_dtype)
    free_cast = [s.to(dtype=spin_dtype) for s in free_ref]
    nudged_cast = [s.to(dtype=spin_dtype) for s in nudged_ref]

    actual_energy = model.energy(x_cast, free_cast)
    assert actual_energy.dtype == torch.float32
    torch.testing.assert_close(actual_energy, expected_energy, rtol=0, atol=0)

    model.zero_grad(set_to_none=True)
    actual_loss = model.objective(x_cast, free_cast, nudged_cast, beta=0.5)
    assert actual_loss.dtype == torch.float32
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    actual_loss.backward()
    for param, exp_grad in zip(model.parameters(), expected_grads):
        torch.testing.assert_close(param.grad, exp_grad, rtol=0, atol=0)


@pytest.mark.parametrize("input_dtype", [torch.int8, torch.int64, torch.float64])
def test_conv_energy_aligns_integer_and_float64_inputs_and_states(input_dtype):
    """EPConv2d models accept integer and float64 inputs/states in energy() and objective()."""
    model = _make_conv_ep(dtype=torch.float32, output_penalty=0.75)
    x_ref = torch.tensor([[1.0, -1.0, -1.0, 1.0]], dtype=torch.float32)
    free_ref = [
        torch.tensor([[1.0, -1.0]], dtype=torch.float32),
        torch.tensor([[-1.0, 1.0]], dtype=torch.float32),
    ]
    nudged_ref = [
        torch.tensor([[-1.0, 1.0]], dtype=torch.float32),
        torch.tensor([[1.0, -1.0]], dtype=torch.float32),
    ]

    expected_energy = model.energy(x_ref, free_ref)
    actual_energy = model.energy(
        x_ref.to(dtype=input_dtype),
        [s.to(dtype=input_dtype) for s in free_ref],
    )
    assert actual_energy.dtype == torch.float32
    torch.testing.assert_close(actual_energy, expected_energy, rtol=0, atol=0)

    loss = model.objective(
        x_ref.to(dtype=input_dtype),
        [s.to(dtype=input_dtype) for s in free_ref],
        [s.to(dtype=input_dtype) for s in nudged_ref],
        beta=1.0,
    )
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_float64_model_accepts_default_float32_and_int8_states():
    """Float64 EP models accept float32 or int8 states without manual .double() casts."""
    model = _make_linear_ep(dtype=torch.float64, output_penalty=0.25)
    x_f64 = torch.tensor([[0.3, -0.7, 0.5, -0.2]], dtype=torch.float64)
    free_f32 = [
        torch.tensor([[1.0, -1.0, 1.0]], dtype=torch.float32),
        torch.tensor([[-1.0, 1.0]], dtype=torch.float32),
    ]
    nudged_i8 = [
        torch.tensor([[1, 1, -1]], dtype=torch.int8),
        torch.tensor([[1, -1]], dtype=torch.int8),
    ]

    energy = model.energy(x_f64, free_f32)
    assert energy.dtype == torch.float64
    expected = model.energy(x_f64, [s.double() for s in free_f32])
    torch.testing.assert_close(energy, expected, rtol=0, atol=0)

    loss = model.objective(x_f64, free_f32, nudged_i8, beta=0.5)
    assert loss.dtype == torch.float64
    loss.backward()
    expected_grad_l0 = -(
        torch.outer(x_f64[0], nudged_i8[0][0].double())
        - torch.outer(x_f64[0], free_f32[0][0].double())
    ) / 0.5
    torch.testing.assert_close(model.layers[0].weight.grad, expected_grad_l0)


def test_energy_preserves_gradients_through_differentiable_mismatched_inputs():
    """Aligning floating inputs preserves autograd gradients back to inputs and states."""
    model = _make_linear_ep(dtype=torch.float32, output_penalty=0.5)
    x = torch.tensor([[0.5, -0.25, 0.75, -0.5]], dtype=torch.float64, requires_grad=True)
    s0 = torch.tensor([[1.0, -1.0, 1.0]], dtype=torch.float64, requires_grad=True)
    s1 = torch.tensor([[-1.0, 1.0]], dtype=torch.float64, requires_grad=True)

    e = model.energy(x, [s0, s1])
    e.sum().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert s0.grad is not None and torch.isfinite(s0.grad).all()
    assert s1.grad is not None and torch.isfinite(s1.grad).all()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Apple Silicon MPS unavailable",
)
def test_energy_and_objective_align_cpu_inputs_and_states_to_mps_model():
    """CPU inputs and integer/float states align cleanly to an MPS EquilibriumPropagation model."""
    cpu_model = _make_linear_ep(dtype=torch.float32, output_penalty=0.5, device="cpu")
    mps_model = _make_linear_ep(dtype=torch.float32, output_penalty=0.5, device="mps")

    x_cpu = torch.tensor([[0.5, -0.5, 0.25, -0.25]], dtype=torch.float32)
    free_cpu = [
        torch.tensor([[1, -1, 1]], dtype=torch.int8),
        torch.tensor([[-1, 1]], dtype=torch.int8),
    ]
    nudged_cpu = [
        torch.tensor([[-1, 1, 1]], dtype=torch.int8),
        torch.tensor([[1, -1]], dtype=torch.int8),
    ]

    expected_energy = cpu_model.energy(x_cpu, free_cpu)
    mps_energy = mps_model.energy(x_cpu, free_cpu)
    assert mps_energy.device.type == "mps"
    assert mps_energy.dtype == torch.float32
    torch.testing.assert_close(mps_energy.cpu(), expected_energy, rtol=1e-5, atol=1e-5)

    cpu_loss = cpu_model.objective(x_cpu, free_cpu, nudged_cpu, beta=0.5)
    cpu_loss.backward()
    mps_loss = mps_model.objective(x_cpu, free_cpu, nudged_cpu, beta=0.5)
    mps_loss.backward()

    assert mps_loss.device.type == "mps"
    torch.testing.assert_close(mps_loss.cpu(), cpu_loss, rtol=1e-5, atol=1e-5)
    for cpu_p, mps_p in zip(cpu_model.parameters(), mps_model.parameters()):
        assert mps_p.grad is not None and mps_p.grad.device.type == "mps"
        torch.testing.assert_close(mps_p.grad.cpu(), cpu_p.grad, rtol=1e-5, atol=1e-5)

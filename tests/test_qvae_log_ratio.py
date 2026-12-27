"""CPU checks for reflected log densities in QVAE smoothing distributions."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module", name="distributions")
def load_distributions():
    """Load the standalone PyTorch utilities without initializing a solver."""
    source = Path(__file__).resolve().parents[1] / "src/kaiwu/torch_plugin/quantum_ai"
    spec = importlib.util.spec_from_file_location("qvae_dist_util", source / "qvae_dist_util.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "dtype,beta",
    [
        (torch.float16, 1e-5),
        (torch.bfloat16, 1e-2),
        (torch.float32, 1e-8),
        (torch.float64, 1e-8),
        (torch.float32, 10.0),
    ],
)
def test_exponential_log_ratio_and_gradient(distributions, dtype, beta):
    """Small positive rates must preserve the sign and slope on both sides of 0.5."""
    zeta = torch.tensor([[0.0, 0.25, 0.5], [0.75, 0.875, 1.0]], dtype=dtype, requires_grad=True)
    posterior = distributions.MixtureGeneric(torch.zeros_like(zeta), beta)
    ratio = posterior.log_ratio(zeta)

    # The normalizer cancels. Evaluate the ratio of the two kernels in double precision.
    samples = zeta.detach().double()
    expected = torch.log(torch.exp(-beta * (1 - samples)) / torch.exp(-beta * samples))
    tolerance = max(1e-7, 2 * torch.finfo(dtype).eps)
    torch.testing.assert_close(ratio, expected.to(dtype), rtol=tolerance, atol=0)
    (gradient,) = torch.autograd.grad(ratio.sum(), zeta)
    torch.testing.assert_close(
        gradient, torch.full_like(zeta, 2 * beta), rtol=tolerance, atol=0
    )


def test_custom_smoothing_uses_its_own_log_density(distributions):
    """A non-exponential distribution must still control both reflected densities."""

    class QuadraticDensity(distributions.SmoothingDist):
        """Density 3x² on the unit interval."""

        def pdf(self, zeta):
            """Return a density with no exponential rate parameter."""
            return 3 * zeta.square()

        def log_pdf(self, zeta):
            """Evaluate the log density at the positive test points."""
            return self.pdf(zeta).log()

    zeta = torch.tensor([0.25, 0.5, 0.75])
    posterior = distributions.MixtureGeneric(torch.zeros_like(zeta), 2.0)
    posterior.smoothing_dist = QuadraticDensity()
    expected = torch.log(torch.tensor([9.0, 1.0, 1.0 / 9.0]))
    torch.testing.assert_close(posterior.log_ratio(zeta), expected)


def test_exponential_subclass_keeps_its_log_density(distributions):
    """An increasing exponential has the opposite log ratio and derivative."""

    class IncreasingExponential(distributions.Exponential):
        """Reflect the base density for this log-density check."""

        def pdf(self, zeta):
            """Use the increasing density instead of the decreasing density."""
            return super().pdf(1.0 - zeta)

        def log_pdf(self, zeta):
            """Return the log density of the reflected distribution."""
            return super().log_pdf(1.0 - zeta)

    zeta = torch.tensor([0.25, 0.5, 0.75], requires_grad=True)
    posterior = distributions.MixtureGeneric(torch.zeros_like(zeta), 2.0)
    posterior.smoothing_dist = IncreasingExponential(2.0)
    ratio = posterior.log_ratio(zeta)
    (gradient,) = torch.autograd.grad(ratio.sum(), zeta)
    density = posterior.smoothing_dist.pdf
    expected = torch.log(density(1.0 - zeta) / density(zeta))
    torch.testing.assert_close(ratio, expected)
    torch.testing.assert_close(gradient, torch.full_like(zeta, -4.0))


def test_scalar_log_ratio_preserves_promoted_precision(distributions):
    """A BF16 scalar combined with a FP32 rate has an FP32 result."""
    zeta = torch.tensor(2.0**-12, dtype=torch.bfloat16)
    posterior = distributions.MixtureGeneric(torch.zeros_like(zeta), 1.0)
    expected = torch.tensor(-0.99951171875, dtype=torch.float32)
    torch.testing.assert_close(posterior.log_ratio(zeta), expected, atol=0, rtol=0)

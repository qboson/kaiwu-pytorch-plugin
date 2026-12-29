import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig
from kaiwu.torch_plugin import qdeq


@pytest.mark.parametrize("scheme, evaluations", [("forward", 2), ("central", 3)])
def test_solver_stencil_on_quadratic_residual(monkeypatch, scheme, evaluations):
    points = []
    matrices = []

    def layer(x):
        points.append(x.clone())
        return x + x.square()

    def capture(matrix, *args):
        matrices.append(matrix.clone())
        return None

    monkeypatch.setattr(qdeq, "_sample_coefficients", capture)
    config = QDEQConfig(num_basis=1, fd_eps=0.25, fd_scheme=scheme)
    z = torch.tensor([[2.]], dtype=torch.float64)
    qdeq._ising_fixed_point_solver(layer, z, object(), config, 1, 0.0)
    direction = (points[1] - z) / config.fd_eps
    exact = 2 * z * direction
    expected = exact if scheme == "central" else exact + config.fd_eps * direction.square()
    torch.testing.assert_close(matrices[0], expected)
    assert len(points) == evaluations


def test_unknown_stencil_fails_during_construction():
    with pytest.raises(ValueError, match="fd_scheme"):
        QDEQ(torch.nn.Identity(), None, QDEQConfig(fd_scheme="centered"))

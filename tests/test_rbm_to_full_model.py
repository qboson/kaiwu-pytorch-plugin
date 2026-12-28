import itertools

import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


def test_conversion_preserves_joint_energy_and_ising_objective():
    rbm = RestrictedBoltzmannMachine(2, 3).double()
    with torch.no_grad():
        rbm.linear_bias.copy_(torch.linspace(-1, 1, 5))
        rbm.quadratic_coef.copy_(torch.arange(6).reshape(2, 3) / 7)
    model = rbm.to_boltzmann_machine()
    states = torch.tensor(list(itertools.product((0., 1.), repeat=5))).double()
    torch.testing.assert_close(model(states), rbm(states))
    torch.testing.assert_close(torch.from_numpy(model.get_ising_matrix()).float(),
                               torch.from_numpy(rbm.get_ising_matrix()))
    assert model.linear_bias.dtype == torch.float64
    with torch.no_grad():
        model.linear_bias.zero_()
        model.quadratic_coef.zero_()
    assert rbm.linear_bias.abs().sum() > 0
    assert rbm.quadratic_coef.abs().sum() > 0

# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0


"""Abstract base class for Boltzmann Machines."""
import torch

from ..usage_stats import kpp_caller_context


def _ising_matrix_to_numpy(ising_matrix: torch.Tensor):
    """Export coefficients, promoting BF16 only at the unsupported NumPy boundary."""
    matrix = ising_matrix.detach().cpu()
    if matrix.dtype == torch.bfloat16:
        matrix = matrix.float()
    return matrix.numpy()


class AbstractBoltzmannMachine(torch.nn.Module):
    """Abstract base class for Boltzmann Machines.

    Args:
        device (torch.device, optional): Device for tensor construction.
    """

    def __init__(self, device=None) -> None:
        super().__init__()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

    def _apply(self, fn, recurse=True):
        """Applies ``fn`` to parameters and keeps ``self.device`` in sync.

        ``nn.Module`` moves child modules through ``_apply`` without calling a
        child's ``.to()`` override, so a Boltzmann machine nested inside
        another module would otherwise keep a stale plain-attribute device
        after its parameters were moved. Syncing here covers every move path:
        direct ``.to()``/``.cpu()`` calls and moves initiated by parent
        modules.

        Args:
            fn: Function applied to each parameter and buffer.
            recurse: Whether to recurse into child modules.

        Returns:
            AbstractBoltzmannMachine: The moved module.
        """
        module = super()._apply(fn, recurse)
        parameter = next(self.parameters(), None)
        if parameter is not None:
            self.device = parameter.device
        return module

    def forward(self, s_all: torch.Tensor) -> torch.Tensor:
        """Computes the Hamiltonian.

        Args:
            s_all (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Hamiltonian.
        """

    def get_ising_matrix(self):
        """Converts the model to Ising format.

        Returns:
            numpy.ndarray: Ising matrix, retaining NumPy-supported parameter dtypes.
                BF16 coefficients are exported as float32 because NumPy cannot
                represent BF16. This does not change the model parameter dtype.
        """
        return self._to_ising_matrix()

    def _to_ising_matrix(self):
        """Converts the model to Ising format.

        Returns:
            numpy.ndarray: Ising matrix, with BF16 coefficients exported as float32.

        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError("Subclasses must implement _ising method")

    def objective(
        self,
        s_positive: torch.Tensor,
        s_negative: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the difference between positive- and negative-phase mean energies.

        With the supplied states held fixed, the model-parameter gradient
        estimates the negative log-likelihood gradient when the positive
        states follow the data-conditioned distribution and the negative
        states follow the model distribution.

        Args:
            s_positive (torch.Tensor): Full states with observed units clamped
                to data and hidden units drawn conditionally. Shape
                (positive_batch_size, num_units).
            s_negative (torch.Tensor): Full states drawn from the model
                without clamping. Shape (negative_batch_size, num_units).

        Returns:
            torch.Tensor: Scalar difference between data and model average energy.
        """
        return self(s_positive).mean() - self(s_negative).mean()

    def sample(self, sampler) -> torch.Tensor:
        """Samples from the Boltzmann Machine.

        Args:
            sampler (kaiwu.core.OptimizerBase): Optimizer used for sampling from the model.
                The sampler can be kaiwuSDK's CIM or other solvers.

        Returns:
            torch.Tensor: Spins sampled from the model, using its parameter dtype.
                Parameterless subclasses retain the float32 sampling default.
        """
        ising_mat = self.get_ising_matrix()

        # kpp stats: set _caller_context so kaiwu @track_data decorator
        # prefixes alg_name ('sa' -> 'kpp_sa') and CIM tasks carry
        # task_source_detail.
        with kpp_caller_context():
            solution = sampler.solve(ising_mat)

        solution = (solution[:, :-1] * solution[:, [-1]] + 1) / 2
        parameter = next(self.parameters(), None)
        dtype = torch.float32 if parameter is None else parameter.dtype
        solution = torch.as_tensor(solution, dtype=dtype, device=self.device)

        return solution

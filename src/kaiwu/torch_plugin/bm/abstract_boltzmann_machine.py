# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0


"""Abstract base class for Boltzmann Machines."""
import numpy as np
import torch

from ..usage_stats import kpp_caller_context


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
            torch.Tensor: Ising matrix.
        """
        return self._to_ising_matrix()

    def _to_ising_matrix(self):
        """Converts the model to Ising format.

        Returns:
            torch.Tensor: Ising matrix.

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

    @staticmethod
    def _decode_ising_solutions(solution, expected_width: int) -> np.ndarray:
        """Normalize and validate sampler spin outputs before gauge decoding.

        Args:
            solution: Raw spin output returned by ``sampler.solve(ising_mat)``.
                May be a 1-D single solution of length ``expected_width`` or a
                2-D batch of shape ``(num_samples, expected_width)``.
            expected_width (int): Expected spin row width, equal to the Ising
                matrix dimension (model units plus one auxiliary spin).

        Returns:
            np.ndarray: Decoded states of shape
                ``(num_samples, expected_width - 1)``.

        Raises:
            RuntimeError: If ``solution`` is ``None``, non-numeric, empty,
                not 1-D/2-D, contains non-finite values, or does not match
                ``expected_width``.
        """
        if solution is None:
            raise RuntimeError("sampler returned None instead of spin solutions")
        try:
            spins = np.asarray(solution, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"sampler returned non-numeric or ragged spin output: {exc}"
            ) from exc

        if spins.ndim == 0 or spins.ndim > 2:
            raise RuntimeError(
                f"sampler must return a 1-D or 2-D spin array of width "
                f"{expected_width}, got shape {spins.shape}"
            )
        if spins.ndim == 1:
            spins = spins[np.newaxis, :]
        if spins.shape[0] == 0 or spins.shape[1] != expected_width:
            raise RuntimeError(
                f"sampler must return spin rows of length {expected_width}, "
                f"got shape {spins.shape}"
            )
        if not np.all(np.isfinite(spins)):
            raise RuntimeError("sampler spin solutions must contain only finite values")

        return (spins[:, :-1] * spins[:, [-1]] + 1.0) / 2.0

    def sample(self, sampler) -> torch.Tensor:
        """Samples from the Boltzmann Machine.

        Accepts 1-D single-solution or 2-D batched spin outputs (arrays or
        Python sequences) from ``sampler.solve(ising_mat)`` and decodes the
        trailing auxiliary spin into binary unit states.

        Args:
            sampler (kaiwu.core.OptimizerBase): Optimizer used for sampling from the model.
                The sampler can be kaiwuSDK's CIM or other solvers.

        Returns:
            torch.Tensor: Spins sampled from the model.

        Raises:
            RuntimeError: If ``sampler.solve`` returns ``None``, an empty or
                non-finite array, or spin rows that do not match the Ising
                matrix size.
        """
        ising_mat = self.get_ising_matrix()

        # kpp stats: set _caller_context so kaiwu @track_data decorator
        # prefixes alg_name ('sa' -> 'kpp_sa') and CIM tasks carry
        # task_source_detail.
        with kpp_caller_context():
            solution = sampler.solve(ising_mat)

        solution = self._decode_ising_solutions(solution, ising_mat.shape[0])
        return torch.tensor(solution, dtype=torch.float32, device=self.device)

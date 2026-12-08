# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Quantum-assisted sparse coding and dictionary learning layer.

Given an input vector ``x`` in ``R^D`` and a learnable dictionary ``W`` in
``R^{D x K}``, sparse coding seeks a discrete code ``z`` minimising the
energy

``E(z; x, W) = 1/2 ||(x - b) - W z||_2^2 + lambda * sum_k a(z_k)``
``             + gamma / 2 * (sum_k a(z_k) - k_0)^2 + 1/2 * z^T C z``

where ``a(z_k) = z_k`` for binary codes ``z_k in {0, 1}`` and
``a(z_k) = (z_k + 1) / 2`` for spin codes ``z_k in {-1, +1}``, ``b`` is an
optional bias vector, and ``C`` is an optional symmetric zero-diagonal
lateral coupling matrix.

Because the squared reconstruction residual couples correlated dictionary
atoms through the Gram matrix ``W^T W``, discrete inference is an exact
Ising ground-state problem. :class:`QSparseCoding` builds the symmetric
zero-diagonal Ising matrix directly and delegates inference to any
caller-supplied Kaiwu SDK optimizer (such as simulated annealing, CIM, or
brute force), while learning the dictionary with standard PyTorch
autograd.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from ..usage_stats import kpp_caller_context

__all__ = ["QSparseCoding", "QSparseCodingConfig"]


def _is_strict_int(value: Any) -> bool:
    """Return True when ``value`` is an integer and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_non_negative_finite(name: str, value: float) -> float:
    """Validate that a scalar hyperparameter is a finite non-negative float."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return numeric


@dataclass
class QSparseCodingConfig:
    """Configuration for :class:`QSparseCoding`.

    Attributes:
        sparsity_weight: Non-negative linear penalty ``lambda`` on active
            dictionary atoms.
        target_sparsity: Optional target number of active atoms ``k_0`` used
            when ``cardinality_penalty > 0``.
        cardinality_penalty: Non-negative quadratic penalty ``gamma`` pulling
            the active atom count toward ``target_sparsity``.
        mode: Discrete code alphabet, either ``"binary"`` (``{0, 1}``) or
            ``"spin"`` (``{-1, +1}``).
        use_bias: Whether to include a learnable input bias ``b`` of shape
            ``(input_dim,)``.
        normalize_dictionary: Whether to unit-normalise dictionary columns
            at construction time.
        straight_through: When ``True`` in training mode with gradients
            enabled, attach a straight-through surrogate gradient to discrete
            codes so gradients also reach upstream inputs ``x``.
        ste_temperature: Positive temperature scaling the soft surrogate used
            when ``straight_through`` is enabled.
    """

    sparsity_weight: float = 0.1
    target_sparsity: int | None = None
    cardinality_penalty: float = 0.0
    mode: str = "binary"
    use_bias: bool = False
    normalize_dictionary: bool = True
    straight_through: bool = False
    ste_temperature: float = 1.0

    def __post_init__(self) -> None:
        self.sparsity_weight = _validate_non_negative_finite(
            "sparsity_weight", self.sparsity_weight
        )
        self.cardinality_penalty = _validate_non_negative_finite(
            "cardinality_penalty", self.cardinality_penalty
        )
        if self.target_sparsity is not None:
            if not _is_strict_int(self.target_sparsity) or self.target_sparsity < 0:
                raise ValueError(
                    f"target_sparsity must be a non-negative integer, got {self.target_sparsity!r}"
                )
        if self.cardinality_penalty > 0.0 and self.target_sparsity is None:
            raise ValueError(
                "target_sparsity must be set when cardinality_penalty > 0"
            )
        if self.mode not in ("binary", "spin"):
            raise ValueError(f"mode must be 'binary' or 'spin', got {self.mode!r}")
        if isinstance(self.ste_temperature, bool):
            raise TypeError("ste_temperature must be a positive real number, not bool")
        self.ste_temperature = float(self.ste_temperature)
        if not math.isfinite(self.ste_temperature) or self.ste_temperature <= 0.0:
            raise ValueError(
                f"ste_temperature must be finite and positive, got {self.ste_temperature!r}"
            )


def _decode_best_spin_row(
    solution: Any,
    ising_mat: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, float]:
    """Validate solver output, pick the lowest-energy spin row, and decode it."""
    spins = np.atleast_2d(np.asarray(solution, dtype=np.float64))
    expected_width = ising_mat.shape[0]
    if spins.ndim != 2 or spins.shape[0] == 0 or spins.shape[1] != expected_width:
        raise RuntimeError(
            f"sampler must return spin rows of length {expected_width}, "
            f"got shape {spins.shape}"
        )
    if not np.all(np.isfinite(spins)) or not np.all((spins == -1.0) | (spins == 1.0)):
        raise RuntimeError("sampler must return spin values strictly in {-1, +1}")

    # Align the gauge so the auxiliary spin is +1 without changing s^T J s.
    aligned = spins * spins[:, -1:]
    hamiltonian = -np.einsum("bi,ij,bj->b", aligned, ising_mat, aligned)
    best_idx = int(np.argmin(hamiltonian))
    best_spins = aligned[best_idx, :-1]
    if mode == "binary":
        code = 0.5 * (best_spins + 1.0)
    else:
        code = best_spins
    return code, float(hamiltonian[best_idx])


class QSparseCoding(nn.Module):
    """Quantum-assisted sparse coding and dictionary learning layer.

    Each forward pass infers discrete sparse codes with a Kaiwu Ising
    optimizer and reconstructs the input via ``codes @ dictionary.T`` (plus
    an optional bias). Calling :meth:`loss` and backpropagating updates the
    learnable dictionary (and optional bias) with standard PyTorch
    optimizers.

    Args:
        input_dim: Feature dimension ``D`` of input vectors.
        num_atoms: Number of dictionary atoms ``K`` (discrete code width).
        sampler: Kaiwu SDK optimizer whose ``solve(ising_mat)`` returns
            ``+-1`` spin rows maximising ``s^T ising_mat s``. May be
            ``None`` if a sampler is supplied per call to :meth:`encode` or
            :meth:`forward`, or when only :meth:`ising_matrix` / :meth:`energy`
            are used.
        config: Solver and regularisation options. Defaults to
            :class:`QSparseCodingConfig`.
        dictionary: Optional initial dictionary tensor of shape
            ``(input_dim, num_atoms)``.
        coupling: Optional lateral coupling matrix of shape
            ``(num_atoms, num_atoms)``. Symmetrised with zero diagonal.
        device: Parameter device. Defaults to CPU unless inherited from
            ``dictionary``.
        dtype: Parameter dtype. Defaults to ``torch.float32``.

    Raises:
        ValueError: If dimensions, configuration bounds, or initial tensors
            are invalid.
    """

    def __init__(
        self,
        input_dim: int,
        num_atoms: int,
        sampler: Any = None,
        config: QSparseCodingConfig | None = None,
        *,
        dictionary: torch.Tensor | None = None,
        coupling: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if not _is_strict_int(input_dim) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim!r}")
        if not _is_strict_int(num_atoms) or num_atoms <= 0:
            raise ValueError(f"num_atoms must be a positive integer, got {num_atoms!r}")

        self.config = config or QSparseCodingConfig()
        if (
            self.config.target_sparsity is not None
            and self.config.target_sparsity > num_atoms
        ):
            raise ValueError(
                f"target_sparsity ({self.config.target_sparsity}) cannot exceed "
                f"num_atoms ({num_atoms})"
            )

        self.input_dim = input_dim
        self.num_atoms = num_atoms
        self.sampler = sampler

        if dictionary is not None:
            init_dict = torch.as_tensor(dictionary, dtype=dtype, device=device)
            if init_dict.shape != (input_dim, num_atoms):
                raise ValueError(
                    f"dictionary must have shape {(input_dim, num_atoms)}, "
                    f"got {tuple(init_dict.shape)}"
                )
            if not torch.all(torch.isfinite(init_dict)):
                raise ValueError("dictionary must contain only finite values")
            init_dict = init_dict.detach().clone()
        else:
            init_dict = torch.randn(
                (input_dim, num_atoms), dtype=dtype, device=device
            ) / math.sqrt(input_dim)

        self.dictionary = nn.Parameter(init_dict)
        if self.config.normalize_dictionary and dictionary is None:
            self.normalize_dictionary_()

        if self.config.use_bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(
                    input_dim,
                    dtype=self.dictionary.dtype,
                    device=self.dictionary.device,
                )
            )
        else:
            self.register_parameter("bias", None)

        if coupling is not None:
            coup = torch.as_tensor(
                coupling,
                dtype=self.dictionary.dtype,
                device=self.dictionary.device,
            )
            if coup.shape != (num_atoms, num_atoms):
                raise ValueError(
                    f"coupling must have shape {(num_atoms, num_atoms)}, "
                    f"got {tuple(coup.shape)}"
                )
            if not torch.all(torch.isfinite(coup)):
                raise ValueError("coupling must contain only finite values")
            coup = 0.5 * (coup + coup.T)
            coup = coup - torch.diag(torch.diag(coup))
            self.register_buffer("coupling", coup.detach().clone())
        else:
            self.register_buffer("coupling", None)

        self._last_stats: dict[str, float] = {}

    def normalize_dictionary_(self, eps: float = 1e-12) -> None:
        """Project each dictionary atom (column) onto the unit L2 sphere in-place.

        Args:
            eps: Lower clamp on column norms to avoid division by zero.
        """
        with torch.no_grad():
            norms = self.dictionary.norm(dim=0, keepdim=True).clamp_min(eps)
            self.dictionary.div_(norms)

    def _validate_inputs(self, inputs: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Validate 1D or 2D inputs and return ``(batched_2d, was_1d)``."""
        if inputs.ndim == 1:
            if inputs.shape[0] != self.input_dim:
                raise ValueError(
                    f"expected input width {self.input_dim}, got {inputs.shape[0]}"
                )
            batched = inputs.unsqueeze(0)
            was_1d = True
        elif inputs.ndim == 2:
            if inputs.shape[1] != self.input_dim:
                raise ValueError(
                    f"expected input width {self.input_dim}, got {inputs.shape[1]}"
                )
            batched = inputs
            was_1d = False
        else:
            raise ValueError(
                f"inputs must be a 1D or 2D tensor, got shape {tuple(inputs.shape)}"
            )
        if batched.numel() > 0 and not torch.all(torch.isfinite(batched)):
            raise ValueError("inputs must contain only finite values")
        return batched, was_1d

    def _center_inputs(self, inputs_2d: torch.Tensor) -> torch.Tensor:
        """Align inputs to parameter device/dtype and subtract optional bias."""
        aligned = inputs_2d.to(
            device=self.dictionary.device, dtype=self.dictionary.dtype
        )
        if self.bias is not None:
            return aligned - self.bias
        return aligned

    def _quadratic_and_base_linear_f64(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute float64 Gram/quadratic terms and sample-independent linear terms."""
        cfg = self.config
        dict_f64 = self.dictionary.detach().to(dtype=torch.float64).cpu().numpy()
        gram = dict_f64.T @ dict_f64
        num_atoms = self.num_atoms
        gamma = cfg.cardinality_penalty
        target_k = float(cfg.target_sparsity) if cfg.target_sparsity is not None else 0.0

        coupling_f64 = (
            self.coupling.detach().to(dtype=torch.float64).cpu().numpy()
            if self.coupling is not None
            else None
        )

        if cfg.mode == "binary":
            quad = gram.copy()
            if gamma > 0.0:
                quad += gamma
            if coupling_f64 is not None:
                quad += coupling_f64
            base_linear = np.full(
                num_atoms, cfg.sparsity_weight - gamma * target_k, dtype=np.float64
            )
        else:
            quad = gram.copy()
            if gamma > 0.0:
                quad += 0.25 * gamma
            if coupling_f64 is not None:
                quad += coupling_f64
            base_linear = np.full(
                num_atoms,
                0.5 * cfg.sparsity_weight
                + 0.5 * gamma * (0.5 * num_atoms - target_k),
                dtype=np.float64,
            )

        return dict_f64, quad, base_linear

    def _build_ising_from_precomputed(
        self,
        sample_centered_f64: np.ndarray,
        dict_f64: np.ndarray,
        quad: np.ndarray,
        base_linear: np.ndarray,
    ) -> np.ndarray:
        """Assemble the symmetric zero-diagonal ``(K + 1, K + 1)`` Ising matrix."""
        num_atoms = self.num_atoms
        linear = base_linear - dict_f64.T @ sample_centered_f64
        ising_mat = np.zeros((num_atoms + 1, num_atoms + 1), dtype=np.float64)

        if self.config.mode == "binary":
            ising_block = -0.125 * quad
            np.fill_diagonal(ising_block, 0.0)
            ising_mat[:num_atoms, :num_atoms] = ising_block
            local_field = -(0.25 * linear + 0.125 * np.sum(quad, axis=1))
        else:
            ising_block = -0.5 * quad
            np.fill_diagonal(ising_block, 0.0)
            ising_mat[:num_atoms, :num_atoms] = ising_block
            local_field = -0.5 * linear

        ising_mat[:num_atoms, num_atoms] = local_field
        ising_mat[num_atoms, :num_atoms] = local_field
        return ising_mat

    def ising_matrix(self, sample: torch.Tensor) -> np.ndarray:
        """Return the exact Ising matrix for one input sample, auxiliary spin last.

        For spin vector ``u = [s, 1]`` with ``s in {-1, +1}^K`` and decoded
        code ``z = (s + 1) / 2`` (binary mode) or ``z = s`` (spin mode),
        ``-u^T J u`` equals :meth:`energy` up to a code-independent constant.

        Args:
            sample: Single input vector of shape ``(input_dim,)``.

        Returns:
            Symmetric zero-diagonal ``float64`` array of shape
            ``(num_atoms + 1, num_atoms + 1)``.
        """
        if sample.ndim != 1 or sample.shape[0] != self.input_dim:
            raise ValueError(
                f"sample must be a 1D tensor of length {self.input_dim}, "
                f"got shape {tuple(sample.shape)}"
            )
        if not torch.all(torch.isfinite(sample)):
            raise ValueError("sample must contain only finite values")

        with torch.no_grad():
            centered = sample.detach().to(dtype=torch.float64).cpu().numpy()
            if self.bias is not None:
                centered = centered - self.bias.detach().to(dtype=torch.float64).cpu().numpy()
            dict_f64, quad, base_linear = self._quadratic_and_base_linear_f64()
            return self._build_ising_from_precomputed(
                centered, dict_f64, quad, base_linear
            )

    def energy(self, inputs: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Compute the exact sparse coding energy ``E(z; x, W)`` per sample.

        Args:
            inputs: Input tensor of shape ``(B, input_dim)`` or
                ``(input_dim,)``.
            codes: Code tensor of shape ``(B, num_atoms)`` or ``(num_atoms,)``.

        Returns:
            Tensor of energies with shape ``(B,)`` (or scalar for 1D inputs).
        """
        inputs_2d, was_1d = self._validate_inputs(inputs)
        codes_2d = codes.unsqueeze(0) if codes.ndim == 1 else codes
        if codes_2d.ndim != 2 or codes_2d.shape != (inputs_2d.shape[0], self.num_atoms):
            raise ValueError(
                f"codes must have shape {(inputs_2d.shape[0], self.num_atoms)}, "
                f"got {tuple(codes.shape)}"
            )

        centered = self._center_inputs(inputs_2d)
        codes_aligned = codes_2d.to(
            device=self.dictionary.device, dtype=self.dictionary.dtype
        )

        if inputs_2d.shape[0] == 0:
            empty = centered.new_zeros((0,))
            return empty[0] if was_1d else empty

        residual = centered - codes_aligned @ self.dictionary.T
        recon_term = 0.5 * torch.sum(residual * residual, dim=-1)

        if self.config.mode == "binary":
            active = codes_aligned
        else:
            active = 0.5 * (codes_aligned + 1.0)
        active_count = active.sum(dim=-1)

        total = recon_term + self.config.sparsity_weight * active_count
        if self.config.cardinality_penalty > 0.0:
            target_k = float(self.config.target_sparsity)
            total = total + 0.5 * self.config.cardinality_penalty * (
                active_count - target_k
            ).square()
        if self.coupling is not None:
            total = total + 0.5 * torch.sum(
                (codes_aligned @ self.coupling) * codes_aligned, dim=-1
            )
        return total.squeeze(0) if was_1d else total

    def encode(self, inputs: torch.Tensor, sampler: Any = None) -> torch.Tensor:
        """Infer minimum-energy discrete sparse codes using the Ising sampler.

        Args:
            inputs: Input tensor of shape ``(B, input_dim)`` or
                ``(input_dim,)``.
            sampler: Optional Kaiwu optimizer overriding ``self.sampler``.

        Returns:
            Discrete codes with shape ``(B, num_atoms)`` (or ``(num_atoms,)``
            for 1D input) on the dictionary's device and dtype.

        Raises:
            ValueError: If no sampler is available or inputs are invalid.
            RuntimeError: If the sampler returns invalid spin rows.
        """
        active_sampler = self.sampler if sampler is None else sampler
        if active_sampler is None:
            raise ValueError("QSparseCoding requires a sampler to encode inputs")

        inputs_2d, was_1d = self._validate_inputs(inputs)
        batch_size = inputs_2d.shape[0]
        if batch_size == 0:
            empty = torch.empty(
                (0, self.num_atoms),
                dtype=self.dictionary.dtype,
                device=self.dictionary.device,
            )
            self._last_stats = {
                "num_samples": 0.0,
                "mean_energy": 0.0,
                "mean_active_atoms": 0.0,
                "mean_sparsity": 0.0,
                "sampler_time": 0.0,
            }
            return empty

        with torch.no_grad():
            centered_f64 = (
                inputs_2d.detach().to(dtype=torch.float64).cpu().numpy()
            )
            if self.bias is not None:
                bias_f64 = self.bias.detach().to(dtype=torch.float64).cpu().numpy()
                centered_f64 = centered_f64 - bias_f64[None, :]
            dict_f64, quad, base_linear = self._quadratic_and_base_linear_f64()

            decoded_rows: list[np.ndarray] = []
            sampler_time = 0.0
            for index in range(batch_size):
                ising_mat = self._build_ising_from_precomputed(
                    centered_f64[index], dict_f64, quad, base_linear
                )
                start = time.perf_counter()
                with kpp_caller_context():
                    solution = active_sampler.solve(ising_mat)
                sampler_time += time.perf_counter() - start
                code_row, _ = _decode_best_spin_row(
                    solution, ising_mat, self.config.mode
                )
                decoded_rows.append(code_row)

            codes = torch.as_tensor(
                np.stack(decoded_rows),
                dtype=self.dictionary.dtype,
                device=self.dictionary.device,
            )
            energies = self.energy(inputs_2d, codes)
            active = codes if self.config.mode == "binary" else 0.5 * (codes + 1.0)
            active_mean = float(active.sum(dim=-1).mean().item())
            self._last_stats = {
                "num_samples": float(batch_size),
                "mean_energy": float(energies.mean().item()),
                "mean_active_atoms": active_mean,
                "mean_sparsity": active_mean / float(self.num_atoms),
                "sampler_time": sampler_time,
            }

        return codes.squeeze(0) if was_1d else codes

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Reconstruct inputs from sparse codes.

        Args:
            codes: Code tensor of shape ``(B, num_atoms)`` or ``(num_atoms,)``.

        Returns:
            Reconstructed tensor of shape ``(B, input_dim)`` or
            ``(input_dim,)``.
        """
        if codes.ndim not in (1, 2) or codes.shape[-1] != self.num_atoms:
            raise ValueError(
                f"codes must have last dimension {self.num_atoms}, "
                f"got shape {tuple(codes.shape)}"
            )
        codes_aligned = codes.to(
            device=self.dictionary.device, dtype=self.dictionary.dtype
        )
        recon = codes_aligned @ self.dictionary.T
        if self.bias is not None:
            recon = recon + self.bias
        return recon

    def _apply_straight_through(
        self, inputs_2d: torch.Tensor, codes_2d: torch.Tensor
    ) -> torch.Tensor:
        """Attach a smooth straight-through gradient surrogate to discrete codes."""
        centered = self._center_inputs(inputs_2d)
        projection = centered @ self.dictionary
        temp = self.config.ste_temperature
        if self.config.mode == "binary":
            soft = torch.sigmoid((projection - self.config.sparsity_weight) / temp)
        else:
            soft = torch.tanh(projection / temp)
        return codes_2d + (soft - soft.detach())

    def forward(
        self, inputs: torch.Tensor, sampler: Any = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode inputs into sparse codes and return ``(reconstruction, codes)``.

        Args:
            inputs: Input tensor of shape ``(B, input_dim)`` or
                ``(input_dim,)``.
            sampler: Optional Kaiwu optimizer overriding ``self.sampler``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Reconstructed inputs and
            inferred discrete codes.
        """
        inputs_2d, was_1d = self._validate_inputs(inputs)
        codes_2d = self.encode(inputs_2d, sampler=sampler)
        if (
            self.config.straight_through
            and self.training
            and torch.is_grad_enabled()
            and inputs_2d.shape[0] > 0
        ):
            codes_2d = self._apply_straight_through(inputs_2d, codes_2d)
        recon_2d = self.decode(codes_2d)
        if was_1d:
            return recon_2d.squeeze(0), codes_2d.squeeze(0)
        return recon_2d, codes_2d

    def loss(
        self,
        inputs: torch.Tensor,
        codes: torch.Tensor | None = None,
        sampler: Any = None,
    ) -> torch.Tensor:
        """Return the mean sparse coding energy over a batch.

        Differentiating this scalar with respect to ``self.dictionary`` (and
        ``self.bias`` when enabled) performs the dictionary-learning step.

        Args:
            inputs: Input tensor of shape ``(B, input_dim)`` or
                ``(input_dim,)``.
            codes: Optional precomputed codes. When ``None``, codes are
                inferred via :meth:`encode`.
            sampler: Optional Kaiwu optimizer used when ``codes`` is ``None``.

        Returns:
            Scalar mean energy tensor.
        """
        inputs_2d, _ = self._validate_inputs(inputs)
        if inputs_2d.shape[0] == 0:
            zero = self.dictionary.sum() * 0.0
            return zero
        if codes is None:
            codes_2d = self.encode(inputs_2d, sampler=sampler)
        else:
            codes_2d = codes.unsqueeze(0) if codes.ndim == 1 else codes
        if not (
            self.config.straight_through
            and self.training
            and torch.is_grad_enabled()
        ):
            codes_2d = codes_2d.detach()
        return self.energy(inputs_2d, codes_2d).mean()

    def get_last_stats(self) -> dict[str, float]:
        """Return inference statistics from the most recent :meth:`encode` call.

        Returns:
            dict[str, float]: Copy containing ``num_samples``,
            ``mean_energy``, ``mean_active_atoms``, ``mean_sparsity``, and
            ``sampler_time`` (seconds).
        """
        return dict(self._last_stats)

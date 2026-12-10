# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Continuous-feature missing-value imputation with a Gaussian-Bernoulli RBM.

This example demonstrates how to train a
:class:`~kaiwu.torch_plugin.bm.gbrbm.GaussianBernoulliRestrictedBoltzmannMachine`
on correlated continuous sensor observations and impute missing measurements via
iterative conditional inference (clamping observed coordinates while alternating
``infer_from_gaussian`` and ``infer_from_bernoulli``).

Run offline without a Kaiwu SDK license (default)::

    python example/gbrbm_imputation/imputation.py

Run with Kaiwu Simulated Annealing (requires Kaiwu SDK)::

    python example/gbrbm_imputation/imputation.py --sampler sa
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any

import numpy as np
import torch

_SRC_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../src")
)
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from kaiwu.torch_plugin.bm.gbrbm import (  # noqa: E402
    GaussianBernoulliRestrictedBoltzmannMachine,
)


class LocalMetropolisIsingSampler:
    """Lightweight NumPy Metropolis sampler following the Kaiwu Ising contract.

    Each call to :meth:`solve` returns ``+-1`` spin rows of shape
    ``(n_reads, n_spins)`` sampled from ``p(s) proportional to exp(beta * s^T J s)``
    so the example and its unit tests can run offline without a cloud license.

    Args:
        n_reads: Number of independent spin chains to return.
        n_sweeps: Number of full-lattice Metropolis sweeps per chain.
        beta: Inverse temperature controlling sharpness of sampling.
        seed: Random seed for reproducible draws.
    """

    def __init__(
        self,
        n_reads: int = 32,
        n_sweeps: int = 20,
        beta: float = 1.0,
        seed: int = 0,
    ) -> None:
        if n_reads <= 0:
            raise ValueError("n_reads must be positive")
        if n_sweeps <= 0:
            raise ValueError("n_sweeps must be positive")
        if beta <= 0:
            raise ValueError("beta must be positive")
        self.n_reads = int(n_reads)
        self.n_sweeps = int(n_sweeps)
        self.beta = float(beta)
        self._rng = np.random.default_rng(seed)

    def solve(self, ising_matrix: np.ndarray) -> np.ndarray:
        """Sample ``+-1`` spin configurations from ``ising_matrix``."""
        mat = np.asarray(ising_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
            raise ValueError(
                f"ising_matrix must be a square 2D array of size >= 2, got {mat.shape}"
            )
        n_spins = mat.shape[0]
        sym = 0.5 * (mat + mat.T)
        np.fill_diagonal(sym, 0.0)

        spins = self._rng.choice((-1.0, 1.0), size=(self.n_reads, n_spins))
        for _ in range(self.n_sweeps):
            order = self._rng.permutation(n_spins)
            for idx in order:
                local_field = spins @ sym[:, idx]
                delta = -4.0 * spins[:, idx] * local_field
                accept = delta >= 0.0
                if not np.all(accept):
                    prob = np.exp(np.clip(self.beta * delta, -60.0, 0.0))
                    accept = accept | (self._rng.random(self.n_reads) < prob)
                spins[accept, idx] *= -1.0
        return spins.astype(np.float32)


def generate_correlated_sensor_data(
    n_train: int = 400,
    n_test: int = 120,
    n_features: int = 8,
    n_modes: int = 4,
    noise_std: float = 0.25,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate standardized multi-modal correlated continuous sensor readings.

    Train and test splits are generated from the same latent operating regimes
    and standardized using training-split statistics only to prevent leakage.

    Returns:
        Tuple of ``(train_data, test_data, train_mean, train_std)``.
    """
    if n_train <= 0 or n_test <= 0:
        raise ValueError("n_train and n_test must be positive")
    if n_features < 2:
        raise ValueError("n_features must be at least 2")
    if n_modes <= 0:
        raise ValueError("n_modes must be positive")
    if noise_std <= 0:
        raise ValueError("noise_std must be positive")

    rng = np.random.default_rng(seed)
    prototypes = rng.choice((-1.6, 1.6), size=(n_modes, n_features)).astype(np.float64)
    phase = np.linspace(0.0, 2.0 * math.pi, n_features, endpoint=False)
    for mode_idx in range(n_modes):
        prototypes[mode_idx] += 0.8 * np.sin(phase + mode_idx * math.pi / max(n_modes, 1))

    total = n_train + n_test
    mode_ids = rng.integers(0, n_modes, size=total)
    raw = prototypes[mode_ids] + rng.normal(0.0, noise_std, size=(total, n_features))

    train_raw = raw[:n_train]
    test_raw = raw[n_train:]
    mean = train_raw.mean(axis=0, keepdims=True)
    std = np.clip(train_raw.std(axis=0, keepdims=True), 1e-6, None)

    train_norm = torch.tensor((train_raw - mean) / std, dtype=torch.float32)
    test_norm = torch.tensor((test_raw - mean) / std, dtype=torch.float32)
    return (
        train_norm,
        test_norm,
        torch.tensor(mean.squeeze(0), dtype=torch.float32),
        torch.tensor(std.squeeze(0), dtype=torch.float32),
    )


def apply_missing_mask(
    data: torch.Tensor,
    missing_rate: float = 0.25,
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a reproducible boolean missingness mask (True = missing).

    Every row is guaranteed to retain at least one observed coordinate and at
    least one missing coordinate so imputation metrics are always well-defined.
    """
    if not 0.0 < missing_rate < 1.0:
        raise ValueError("missing_rate must be strictly between 0 and 1")
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("data must be 2D with at least 2 features")

    n_rows, n_cols = data.shape
    rng = np.random.default_rng(seed)
    mask_np = rng.random((n_rows, n_cols)) < missing_rate
    for row in range(n_rows):
        if mask_np[row].all():
            mask_np[row, rng.integers(0, n_cols)] = False
        elif not mask_np[row].any():
            mask_np[row, rng.integers(0, n_cols)] = True

    mask = torch.tensor(mask_np, dtype=torch.bool, device=data.device)
    masked = data.clone()
    masked[mask] = 0.0
    return masked, mask


def build_sampler(sampler_name: str, seed: int = 0) -> Any:
    """Construct the requested Ising sampler backend."""
    name = sampler_name.lower()
    if name == "local":
        return LocalMetropolisIsingSampler(n_reads=32, n_sweeps=20, seed=seed)
    if name == "sa":
        from kaiwu.classical import SimulatedAnnealingOptimizer  # pylint: disable=import-outside-toplevel

        return SimulatedAnnealingOptimizer(
            initial_temperature=100.0,
            alpha=0.95,
            cutoff_temperature=0.01,
            iterations_per_t=20,
            size_limit=32,
        )
    if name == "cim":
        from kaiwu.cim import CIMOptimizer  # pylint: disable=import-outside-toplevel

        return CIMOptimizer(task_name="kpp_gbrbm_imputation", wait=True)
    raise ValueError(f"Unsupported sampler '{sampler_name}'; choose from local, sa, cim")


def train_gbrbm(
    train_data: torch.Tensor,
    num_hidden: int = 8,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.05,
    sampler: Any = None,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> tuple[GaussianBernoulliRestrictedBoltzmannMachine, list[float]]:
    """Train a GBRBM on continuous observations via contrastive energy minimization."""
    if num_hidden <= 0:
        raise ValueError("num_hidden must be positive")
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    torch.manual_seed(seed)
    dev = torch.device(device) if device is not None else train_data.device
    train_tensor = train_data.to(device=dev, dtype=torch.float32)
    n_samples, n_features = train_tensor.shape

    model = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=n_features,
        num_hidden=num_hidden,
        is_visible_gaussian=True,
        dtype=torch.float32,
        device=dev,
    )
    with torch.no_grad():
        model.mu.copy_(train_tensor.mean(dim=0))
        model.log_var.zero_()
        model.quadratic_coef.normal_(0.0, 0.2)
    # Standardized features have unit variance; keeping log_var fixed follows
    # standard GBRBM training practice (Hinton, 2012) and prevents variance drift.
    model.log_var.requires_grad_(False)

    active_sampler = sampler if sampler is not None else LocalMetropolisIsingSampler(seed=seed)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    energy_history: list[float] = []

    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=dev)
        for start in range(0, n_samples, batch_size):
            batch = train_tensor[perm[start : start + batch_size]]
            optimizer.zero_grad()
            pos_energy = model.positive_phase_energy_expectation(batch).mean()
            neg_states = model.gibbs_sample(n_step=1, sampler=active_sampler).detach()
            neg_energy = model(neg_states).mean()
            loss = pos_energy - neg_energy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            with torch.no_grad():
                model.quadratic_coef.clamp_(-3.0, 3.0)
                model.linear_bias.clamp_(-3.0, 3.0)
        energy_history.append(float(model.marginal_energy(train_tensor).mean().item()))

    return model, energy_history


def impute_missing_values(
    model: GaussianBernoulliRestrictedBoltzmannMachine,
    masked_data: torch.Tensor,
    missing_mask: torch.Tensor,
    n_steps: int = 12,
) -> torch.Tensor:
    """Impute masked continuous features via clamped conditional inference.

    Observed coordinates remain bit-for-bit unchanged while missing coordinates
    are initialized to ``model.mu`` and iteratively updated with
    ``E[v | h = E[h | v]]``.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if masked_data.shape != missing_mask.shape:
        raise ValueError("masked_data and missing_mask must have the same shape")

    with torch.no_grad():
        current = masked_data.to(device=model.device, dtype=model.dtype).clone()
        mask = missing_mask.to(device=model.device, dtype=torch.bool)
        observed = current.clone()

        init_mean = model.mu.unsqueeze(0).expand_as(current)
        current = torch.where(mask, init_mean, observed)

        for _ in range(n_steps):
            s_all = model.infer_from_gaussian(current, binarize=False)
            h_prob = s_all[:, model.num_gaussian :]
            recon = model.infer_from_bernoulli(h_prob, no_random=True)[
                :, : model.num_gaussian
            ]
            current = torch.where(mask, recon, observed)

        return current


def evaluate_imputation(
    true_data: torch.Tensor,
    imputed_data: torch.Tensor,
    missing_mask: torch.Tensor,
) -> dict[str, float]:
    """Compute RMSE and MAE strictly on the masked (missing) entries."""
    mask = missing_mask.to(device=true_data.device, dtype=torch.bool)
    if not mask.any():
        raise ValueError("missing_mask must contain at least one True entry")
    diff = imputed_data.to(device=true_data.device, dtype=true_data.dtype)[mask] - true_data[mask]
    rmse = float(torch.sqrt(torch.mean(diff.square())).item())
    mae = float(torch.mean(diff.abs()).item())
    return {"rmse": rmse, "mae": mae}


def run_experiment(
    n_train: int = 400,
    n_test: int = 120,
    n_features: int = 8,
    num_hidden: int = 8,
    missing_rate: float = 0.25,
    epochs: int = 50,
    sampler_name: str = "local",
    seed: int = 42,
) -> dict[str, float]:
    """Run the full GBRBM training, imputation, and baseline comparison workflow."""
    train_data, test_data, _, _ = generate_correlated_sensor_data(
        n_train=n_train,
        n_test=n_test,
        n_features=n_features,
        seed=seed,
    )
    masked_test, missing_mask = apply_missing_mask(
        test_data, missing_rate=missing_rate, seed=seed + 1
    )

    sampler = build_sampler(sampler_name, seed=seed)
    model, energy_history = train_gbrbm(
        train_data,
        num_hidden=num_hidden,
        epochs=epochs,
        sampler=sampler,
        seed=seed,
    )

    imputed = impute_missing_values(model, masked_test, missing_mask, n_steps=12)
    gbrbm_metrics = evaluate_imputation(test_data, imputed, missing_mask)

    train_mean = train_data.mean(dim=0, keepdim=True).expand_as(test_data)
    mean_imputed = torch.where(missing_mask, train_mean, masked_test)
    baseline_metrics = evaluate_imputation(test_data, mean_imputed, missing_mask)

    return {
        "initial_free_energy": energy_history[0],
        "final_free_energy": energy_history[-1],
        "gbrbm_rmse": gbrbm_metrics["rmse"],
        "gbrbm_mae": gbrbm_metrics["mae"],
        "baseline_rmse": baseline_metrics["rmse"],
        "baseline_mae": baseline_metrics["mae"],
    }


def main() -> None:
    """CLI entrypoint for the GBRBM missing-value imputation example."""
    parser = argparse.ArgumentParser(
        description="Continuous-feature missing-value imputation with GBRBM."
    )
    parser.add_argument("--n-train", type=int, default=400)
    parser.add_argument("--n-test", type=int, default=120)
    parser.add_argument("--n-features", type=int, default=8)
    parser.add_argument("--num-hidden", type=int, default=8)
    parser.add_argument("--missing-rate", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--sampler", type=str, default="local", choices=("local", "sa", "cim")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results = run_experiment(
        n_train=args.n_train,
        n_test=args.n_test,
        n_features=args.n_features,
        num_hidden=args.num_hidden,
        missing_rate=args.missing_rate,
        epochs=args.epochs,
        sampler_name=args.sampler,
        seed=args.seed,
    )
    print(
        f"Free energy: {results['initial_free_energy']:.3f} -> "
        f"{results['final_free_energy']:.3f}"
    )
    print(
        f"Mean-imputation baseline | RMSE: {results['baseline_rmse']:.4f} | "
        f"MAE: {results['baseline_mae']:.4f}"
    )
    print(
        f"GBRBM conditional impute | RMSE: {results['gbrbm_rmse']:.4f} | "
        f"MAE: {results['gbrbm_mae']:.4f}"
    )


if __name__ == "__main__":
    main()

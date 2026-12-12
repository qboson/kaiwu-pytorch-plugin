# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Offline, pure-CPU Equilibrium Propagation on synthetic binary prototypes.

The MNIST walkthrough in ``example/ep_mnist`` needs a dataset download and a
GPU to be pleasant. This script keeps the same free/nudged loop but replaces
the sampler with an exact Ising enumerator, so the whole run needs no network,
no Kaiwu license and no accelerator:

* the data are noisy copies of a few fixed ``+-1`` prototypes,
* every equilibrium is the exact ground state of a tiny Ising problem,
* the EP update is the usual PyTorch backward pass on
  ``EquilibriumPropagation.objective``.

Run it with ``python example/ep_synthetic_patterns/run_ep_patterns.py``.
"""
import argparse
import time

import numpy as np
import torch
from torch.optim import Adam

from kaiwu.torch_plugin import EquilibriumPropagation


class ExactIsingSampler:
    """Exact ground-state solver for the small Ising matrices used here.

    It mimics the part of the Kaiwu optimizer contract that
    :meth:`EquilibriumPropagation.equilibrate` relies on: ``solve(matrix)``
    returns ``+-1`` spin rows whose last column is the auxiliary spin.

    Args:
        pool_size: Number of lowest-energy states returned per solve. The
            equilibrium code picks the best row itself, so returning a small
            pool exercises the same selection path as a real solver pool.
    """

    def __init__(self, pool_size: int = 8) -> None:
        self.pool_size = int(pool_size)

    def solve(self, ising_matrix) -> np.ndarray:
        """Return the lowest-energy spin assignments of ``ising_matrix``.

        Args:
            ising_matrix: Symmetric ``(n + 1, n + 1)`` matrix, auxiliary spin
                last.

        Returns:
            ``(pool_size, n + 1)`` array of ``+-1`` spins, best energy first.
        """
        matrix = np.asarray(ising_matrix, dtype=np.float64)
        padded = _padded_spins(matrix.shape[0] - 1)
        energy = -((padded @ matrix) * padded).sum(axis=1)
        size = min(self.pool_size, energy.shape[0])
        if size == energy.shape[0]:
            best = np.argsort(energy, kind="stable")
        else:
            best = np.argpartition(energy, size - 1)[:size]
            best = best[np.argsort(energy[best], kind="stable")]
        return padded[best]

    def ground_state(self, ising_matrix) -> np.ndarray:
        """Return the single lowest-energy assignment of ``ising_matrix``.

        Args:
            ising_matrix: Symmetric ``(n + 1, n + 1)`` matrix, auxiliary spin
                last.

        Returns:
            One row of ``n + 1`` spins in ``+-1``.
        """
        return self.solve(ising_matrix)[0]


_SPIN_CACHE: dict[int, np.ndarray] = {}


def _all_spins(num_spins: int) -> np.ndarray:
    """Return every ``+-1`` assignment of ``num_spins`` spins as rows."""
    if num_spins not in _SPIN_CACHE:
        codes = np.arange(2**num_spins, dtype=np.int64)[:, None]
        bits = (codes >> np.arange(num_spins, dtype=np.int64)) & 1
        _SPIN_CACHE[num_spins] = 1.0 - 2.0 * bits
    return _SPIN_CACHE[num_spins]


def _padded_spins(num_spins: int) -> np.ndarray:
    """Return every assignment with the auxiliary ``+1`` column appended."""
    key = -num_spins
    if key not in _SPIN_CACHE:
        spins = _all_spins(num_spins)
        _SPIN_CACHE[key] = np.concatenate(
            [spins, np.ones((spins.shape[0], 1))], axis=1
        )
    return _SPIN_CACHE[key]


def build_prototypes(num_classes: int, num_inputs: int, seed: int) -> np.ndarray:
    """Return pairwise-orthogonal balanced ``+-1`` prototypes.

    A Sylvester Hadamard matrix gives rows that are balanced and mutually
    orthogonal, so every pair of classes is exactly ``num_inputs / 2`` bits
    apart and the task cannot be solved by memorising a class mean.

    Args:
        num_classes: Number of prototypes to keep.
        num_inputs: Prototype length, must be a power of two.
        seed: Seed of the shuffle that picks the retained rows.

    Returns:
        ``(num_classes, num_inputs)`` array of ``+-1`` rows.

    Raises:
        ValueError: If ``num_inputs`` is not a power of two or too small.
    """
    if num_inputs < 4 or num_inputs & (num_inputs - 1):
        raise ValueError(f"num_inputs must be a power of two >= 4, got {num_inputs}")
    if num_classes > num_inputs - 1:
        raise ValueError(
            f"a Hadamard matrix of order {num_inputs} has {num_inputs - 1} usable rows"
        )
    matrix = np.ones((1, 1))
    while matrix.shape[0] < num_inputs:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    generator = np.random.default_rng(seed)
    # Drop the all-ones row so no prototype is trivially "mostly +1".
    rows = generator.permutation(np.arange(1, num_inputs))[:num_classes]
    return matrix[rows].astype(np.float64)


def make_dataset(
    prototypes: np.ndarray,
    samples_per_class: int,
    flips: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return noisy prototype copies and their ``+-1`` one-hot labels.

    Args:
        prototypes: ``(num_classes, num_inputs)`` balanced prototypes.
        samples_per_class: Samples drawn per prototype.
        flips: Number of input bits flipped in every sample.
        seed: Seed of the sampling generator.

    Returns:
        ``(inputs, labels)`` with shapes ``(N, num_inputs)`` and
        ``(N, num_classes)``.
    """
    generator = np.random.default_rng(seed)
    num_classes, num_inputs = prototypes.shape
    inputs = []
    labels = []
    for label, prototype in enumerate(prototypes):
        for _ in range(samples_per_class):
            sample = prototype.copy()
            positions = generator.choice(num_inputs, size=flips, replace=False)
            sample[positions] *= -1.0
            inputs.append(sample)
            labels.append(np.eye(num_classes)[label] * 2.0 - 1.0)
    return (
        torch.as_tensor(np.stack(inputs), dtype=torch.float32),
        torch.as_tensor(np.stack(labels), dtype=torch.float32),
    )


def accuracy(
    model: EquilibriumPropagation,
    sampler: ExactIsingSampler,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """Return the fraction of rows whose output spins match the label."""
    with torch.no_grad():
        states = model.equilibrate(inputs, sampler)
    predictions = states[-1]
    return float((predictions * labels > 0).all(dim=1).float().mean())


def train(
    model: EquilibriumPropagation,
    sampler: ExactIsingSampler,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    epochs: int,
    beta: float,
    learning_rate: float,
    batch_size: int,
    seed: int,
) -> list[float]:
    """Run the EP free/nudged loop and return the per-epoch mean loss."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    history = []
    for _ in range(epochs):
        order = torch.randperm(inputs.shape[0], generator=generator)
        epoch_loss = 0.0
        for start in range(0, inputs.shape[0], batch_size):
            index = order[start : start + batch_size]
            batch_inputs = inputs[index]
            batch_labels = labels[index]
            free_states = model.equilibrate(batch_inputs, sampler)
            nudged_states = model.equilibrate(
                batch_inputs, sampler, target=batch_labels, beta=beta
            )
            loss = model.objective(batch_inputs, free_states, nudged_states, beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach().item() * index.shape[0]
        history.append(epoch_loss / inputs.shape[0])
    return history


def main() -> None:
    """Train on synthetic prototypes and report the held-out accuracy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--num-inputs", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=6)
    parser.add_argument("--train-per-class", type=int, default=12)
    parser.add_argument("--test-per-class", type=int, default=20)
    parser.add_argument("--flips", type=int, default=1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    prototypes = build_prototypes(args.num_classes, args.num_inputs, args.seed)
    train_inputs, train_labels = make_dataset(
        prototypes, args.train_per_class, args.flips, args.seed + 1
    )
    test_inputs, test_labels = make_dataset(
        prototypes, args.test_per_class, args.flips, args.seed + 2
    )

    model = EquilibriumPropagation(
        layer_sizes=[args.num_inputs, args.hidden, args.num_classes]
    )
    sampler = ExactIsingSampler()

    started = time.perf_counter()
    history = train(
        model,
        sampler,
        train_inputs,
        train_labels,
        epochs=args.epochs,
        beta=args.beta,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    elapsed = time.perf_counter() - started

    train_accuracy = accuracy(model, sampler, train_inputs, train_labels)
    test_accuracy = accuracy(model, sampler, test_inputs, test_labels)
    print(f"train rows: {len(train_inputs)}  test rows: {len(test_inputs)}")
    print(f"epochs: {args.epochs}  beta: {args.beta}  hidden: {args.hidden}")
    print(f"first-epoch loss: {history[0]:.4f}  last-epoch loss: {history[-1]:.4f}")
    print(f"train accuracy: {train_accuracy:.3f}")
    print(f"test accuracy:  {test_accuracy:.3f}")
    print(f"elapsed: {elapsed:.2f}s")
    if test_accuracy < 0.95:
        raise SystemExit(f"test accuracy {test_accuracy:.3f} is below 0.95")
    print("OK: synthetic patterns classified with exact Ising equilibria")


if __name__ == "__main__":
    main()

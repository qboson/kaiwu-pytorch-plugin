"""Offline dictionary learning and sparse coding on 8x8 Digits with QSparseCoding.

Run from the repository root:

    python example/qsparse_coding/digits_sparse_coding.py
    python example/qsparse_coding/digits_sparse_coding.py --solver sa

The default ``--solver local`` mode uses a deterministic local-search Ising
maximiser so the script runs fully offline on CPU without a Kaiwu license.
Pass ``--solver sa`` to run the same dictionary learning loop with Kaiwu's
``SimulatedAnnealingOptimizer`` (activated via ``example/license_activate.py``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch

from kaiwu.torch_plugin import QSparseCoding, QSparseCodingConfig


class LocalIsingSampler:
    """Deterministic multi-start single-spin-flip maximiser of ``u^T J u``."""

    def __init__(self, restarts: int = 4, seed: int = 0) -> None:
        self.restarts = restarts
        self.seed = seed

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return one locally optimal spin row per restart."""
        rng = np.random.default_rng(self.seed)
        coupling = 0.5 * (ising_mat + ising_mat.T)
        np.fill_diagonal(coupling, 0.0)
        rows = []
        for _ in range(self.restarts):
            spins = rng.choice([-1.0, 1.0], size=coupling.shape[0])
            field = coupling @ spins
            while True:
                gain = -4.0 * spins * field
                idx = int(np.argmax(gain))
                if gain[idx] <= 1e-12:
                    break
                spins[idx] = -spins[idx]
                field += 2.0 * spins[idx] * coupling[:, idx]
            rows.append(spins.copy())
        return np.stack(rows)


def build_sampler(solver: str, seed: int):
    """Build either the offline local-search solver or Kaiwu SA."""
    if solver == "local":
        return LocalIsingSampler(restarts=4, seed=seed)
    if solver == "sa":
        example_root = Path(__file__).resolve().parents[1]
        if str(example_root) not in sys.path:
            sys.path.insert(0, str(example_root))
        from license_activate import ensure_license  # pylint: disable=import-outside-toplevel
        import kaiwu as kw  # pylint: disable=import-outside-toplevel

        ensure_license()
        return kw.classical.SimulatedAnnealingOptimizer(
            initial_temperature=20,
            alpha=0.95,
            cutoff_temperature=1e-2,
            iterations_per_t=20,
            size_limit=5,
        )
    raise ValueError(f"Unsupported solver: {solver}")


def load_digits_splits(
    limit_train: int,
    limit_test: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load sklearn 8x8 digits, scale to [0, 1], and center using train mean."""
    digits = load_digits()
    images = digits.data.astype(np.float32) / 16.0
    labels = digits.target
    x_train, x_test, _, _ = train_test_split(
        images, labels, test_size=0.2, random_state=seed, stratify=labels
    )
    if limit_train > 0:
        x_train = x_train[:limit_train]
    if limit_test > 0:
        x_test = x_test[:limit_test]
    mean = x_train.mean(axis=0, keepdims=True)
    x_train = x_train - mean
    x_test = x_test - mean
    return torch.from_numpy(x_train), torch.from_numpy(x_test)


def run_experiment(args: argparse.Namespace) -> dict[str, float]:
    """Train QSparseCoding on digits and compare with independent thresholding."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x_train, x_test = load_digits_splits(args.limit_train, args.limit_test, args.seed)
    sampler = build_sampler(args.solver, args.seed)
    config = QSparseCodingConfig(
        sparsity_weight=args.sparsity_weight,
        mode=args.mode,
        use_bias=False,
    )
    model = QSparseCoding(
        input_dim=x_train.shape[1],
        num_atoms=args.num_atoms,
        sampler=sampler,
        config=config,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_time = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(x_train.shape[0])
        epoch_losses = []
        for start in range(0, x_train.shape[0], args.batch_size):
            batch = x_train[perm[start : start + args.batch_size]]
            optimizer.zero_grad()
            loss = model.loss(batch)
            loss.backward()
            optimizer.step()
            model.normalize_dictionary_()
            epoch_losses.append(float(loss.item()))
        stats = model.get_last_stats()
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"energy={np.mean(epoch_losses):.4f} | "
            f"active={stats['mean_active_atoms']:.2f}/{args.num_atoms} "
            f"({stats['mean_sparsity'] * 100:.1f}%)"
        )
    elapsed = time.perf_counter() - start_time

    model.eval()
    with torch.no_grad():
        recon_ising, codes_ising = model(x_test)
        ising_mse = float(torch.mean((x_test - recon_ising) ** 2).item())
        ising_energy = float(model.energy(x_test, codes_ising).mean().item())

        # Independent matched-filter thresholding baseline (ignores atom coupling W^T W).
        projections = x_test @ model.dictionary
        if args.mode == "binary":
            atom_half_sq_norm = 0.5 * model.dictionary.square().sum(dim=0, keepdim=True)
            codes_greedy = (
                projections > args.sparsity_weight + atom_half_sq_norm
            ).to(x_test.dtype)
        else:
            codes_greedy = torch.where(
                projections >= 0.5 * args.sparsity_weight,
                torch.ones_like(projections),
                -torch.ones_like(projections),
            )
        recon_greedy = model.decode(codes_greedy)
        greedy_mse = float(torch.mean((x_test - recon_greedy) ** 2).item())
        greedy_energy = float(model.energy(x_test, codes_greedy).mean().item())

    print("-" * 64)
    print(f"Elapsed: {elapsed:.2f}s | Solver: {args.solver} | Mode: {args.mode}")
    print(f"Test Ising Sparse Coding     -> MSE: {ising_mse:.5f} | Energy: {ising_energy:.4f}")
    print(f"Test Independent Thresholding -> MSE: {greedy_mse:.5f} | Energy: {greedy_energy:.4f}")
    return {
        "ising_mse": ising_mse,
        "ising_energy": ising_energy,
        "greedy_mse": greedy_mse,
        "greedy_energy": greedy_energy,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Train QSparseCoding on sklearn 8x8 digits."
    )
    parser.add_argument("--solver", choices=["local", "sa"], default="local")
    parser.add_argument("--mode", choices=["binary", "spin"], default="binary")
    parser.add_argument("--num-atoms", type=int, default=16)
    parser.add_argument("--sparsity-weight", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--limit-train", type=int, default=128)
    parser.add_argument("--limit-test", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()

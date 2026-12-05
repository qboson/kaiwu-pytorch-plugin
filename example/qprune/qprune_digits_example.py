"""Compare physical hidden-unit pruning on scikit-learn's bundled digits."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
from torch import nn

from kaiwu.torch_plugin import IsingStructuredPruner, QPruneConfig


class LocalIsingSampler:
    """Seeded one- and two-spin local search maximizing s.T @ J @ s."""

    def __init__(self, seed):
        self.seed = seed

    def solve(self, ising_mat):
        rng = np.random.default_rng(self.seed)
        coupling = (ising_mat + ising_mat.T) / 2
        np.fill_diagonal(coupling, 0)
        rows = []
        for _ in range(8):
            spins = rng.choice([-1, 1], size=len(coupling))
            while True:
                single_gain = -4 * spins * (coupling @ spins)
                # Two simultaneous flips leave their mutual interaction unchanged.
                gains = (single_gain[:, None] + single_gain[None, :]
                         + 8 * coupling * np.outer(spins, spins))
                np.fill_diagonal(gains, single_gain)
                i, j = np.unravel_index(gains.argmax(), gains.shape)
                if gains[i, j] <= 1e-10:
                    break
                spins[i] *= -1
                if i != j:
                    spins[j] *= -1
            rows.append(spins)
        return np.stack(rows)


@contextmanager
def pruning_sampler(name, seed):
    if name == "greedy":
        yield None
    elif name == "local":
        yield LocalIsingSampler(seed)
    elif name == "sa":
        from kaiwu.classical import SimulatedAnnealingOptimizer

        yield SimulatedAnnealingOptimizer(alpha=0.95, cutoff_temperature=0.1,
                                          iterations_per_t=5, size_limit=20, rand_seed=seed)
    elif name == "cim":
        from kaiwu.cim import CIMOptimizer
        from kaiwu.common import CheckpointManager
        from kaiwu.torch_plugin._kaiwu_compat import PrecisionReducer

        with TemporaryDirectory(prefix="qprune_") as cache:
            previous_dir = CheckpointManager.save_dir
            CheckpointManager.save_dir = cache
            try:
                optimizer = CIMOptimizer(task_name="qprune_digits", wait=True)
                yield PrecisionReducer(optimizer, precision=8, truncated_precision=10,
                                       target_bits=550)
            finally:
                CheckpointManager.save_dir = previous_dir
    else:
        raise ValueError(f"Unknown pruning sampler {name}")


def digits_split(seed, device):
    pixels, labels = load_digits(return_X_y=True)
    train_x, test_x, train_y, test_y = train_test_split(
        pixels.astype(np.float32) / 16, labels, test_size=0.2, stratify=labels, random_state=seed
    )
    return ((torch.as_tensor(train_x, device=device),
             torch.as_tensor(train_y, dtype=torch.long, device=device)),
            (torch.as_tensor(test_x, device=device),
             torch.as_tensor(test_y, dtype=torch.long, device=device)))


def digits_mlp():
    hidden = nn.Linear(64, 48)
    # Start 16 units near existing features. Each has independent trainable weights.
    with torch.no_grad():
        hidden.weight[-16:].copy_(hidden.weight[:16] + 0.01 * torch.randn_like(hidden.weight[:16]))
        hidden.bias[-16:].copy_(hidden.bias[:16])
    return nn.Sequential(hidden, nn.ReLU(), nn.Linear(48, 10))


def train(model, data, epochs, lr, seed):
    features, labels = data
    order = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        indices = torch.randperm(len(labels), generator=order).to(features.device)
        for batch in indices.split(64):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(features[batch]), labels[batch])
            loss.backward()
            optimizer.step()


@torch.no_grad()
def accuracy(model, data):
    features, labels = data
    model.eval()
    return (model(features).argmax(dim=1) == labels).sum().item() / len(labels)


def model_size(model):
    """Count actual parameters and linear-layer FLOPs per image (two per MAC)."""
    return {
        "width": model[0].out_features,
        "parameters": sum(p.numel() for p in model.parameters()),
        "flops": 2 * sum(m.weight.numel() for m in model if isinstance(m, nn.Linear)),
    }


def benchmark(args, device):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    training, testing = digits_split(args.seed, device)
    dense = digits_mlp().to(device)
    train(dense, training, args.train_epochs, lr=0.003, seed=args.seed)
    dense_size = model_size(dense)
    report = {
        "seed": args.seed, "device": device, "keep_ratio": args.keep_ratio,
        "redundancy_weight": args.redundancy_weight, "train_epochs": args.train_epochs,
        "finetune_epochs": args.finetune_epochs,
        "train_images": len(training[0]), "test_images": len(testing[0]),
        "dense": {**dense_size, "accuracy": accuracy(dense, testing)}, "methods": {},
    }
    for name in (("greedy", "local") if args.sampler == "compare" else (args.sampler,)):
        # prune_layer masks its producer in place, so give each method its own copy.
        model = deepcopy(dense)
        config = QPruneConfig(keep_ratio=args.keep_ratio, redundancy_weight=args.redundancy_weight,
                              use_ising=name != "greedy")
        with pruning_sampler(name, args.seed) as sampler:
            pruner = IsingStructuredPruner(sampler, config)
            selection = pruner.prune_layer(model, model[0], training[0], layer_name="hidden")
        model[0], model[2] = pruner.prune_sequential_pair(model[0], model[2], selection.keep_mask)
        size = model_size(model)
        zero_shot = accuracy(model, testing)
        train(model, training, args.finetune_epochs, lr=0.001, seed=args.seed + 1)
        report["methods"]["qprune" if config.use_ising else "greedy"] = {
            "sampler": name, **size,
            **{f"{key}_reduction_pct": 100 * (1 - value / dense_size[key])
               for key, value in size.items()},
            "zero_shot_accuracy": zero_shot, "finetuned_accuracy": accuracy(model, testing),
            "mean_kept_redundancy": selection.mean_kept_redundancy,
            "kept_indices": selection.kept_indices,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler", choices=("local", "sa", "cim", "greedy", "compare"),
                        default="compare", help="compare runs greedy and local Ising selection")
    parser.add_argument("--keep-ratio", type=float, default=0.5)
    parser.add_argument("--redundancy-weight", type=float, default=0.6)
    parser.add_argument("--train-epochs", type=int, default=15)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--out-json", type=Path, help="also save the printed report to this file")
    args = parser.parse_args()
    if not 0 < args.keep_ratio < 1:
        parser.error("--keep-ratio must be strictly between 0 and 1")
    if not math.isfinite(args.redundancy_weight) or args.redundancy_weight < 0:
        parser.error("--redundancy-weight must be finite and nonnegative")
    if args.train_epochs < 1 or args.finetune_epochs < 0:
        parser.error("--train-epochs must be positive and --finetune-epochs nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires a CUDA-enabled PyTorch installation and GPU")
    try:
        metrics = benchmark(args, device)
    except (EOFError, ValueError) as error:
        # Some SDK versions signal a license prompt on closed stdin as ValueError.
        if args.sampler in ("sa", "cim") and (isinstance(error, EOFError)
                                               or str(error) == "EOF when reading a line"):
            parser.exit(1, "Activate the Kaiwu SDK with python example/license_activate.py "
                        "before using --sampler sa or cim.\n")
        raise
    report = json.dumps(metrics, indent=2, allow_nan=False)
    print(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

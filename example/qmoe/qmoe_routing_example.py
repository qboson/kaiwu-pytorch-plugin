"""Compare greedy and joint Ising routing on a synthetic multi-regime classifier."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kaiwu.torch_plugin import QMoEConfig, QMoELayer


class LocalSearchSampler:
    """Maximize s.T @ J @ s by best improving spin flips from four seeded starts."""

    def __init__(self, seed):
        self.seed = seed

    def solve(self, ising_mat):
        rng = np.random.default_rng(self.seed)
        coupling = (ising_mat + ising_mat.T) / 2
        np.fill_diagonal(coupling, 0)
        rows = rng.choice([-1.0, 1.0], size=(4, len(coupling)))
        for spins in rows:
            field = coupling @ spins
            while True:
                gains = -4 * spins * field
                i = gains.argmax()
                if gains[i] <= 1e-12:
                    break
                spins[i] *= -1
                field += 2 * spins[i] * coupling[:, i]
        return rows


def build_sampler(mode, seed):
    if mode == "greedy":
        return None
    if mode == "local":
        return LocalSearchSampler(seed)
    if mode == "sa":
        from kaiwu.classical import SimulatedAnnealingOptimizer

        return SimulatedAnnealingOptimizer(initial_temperature=100, alpha=0.95,
                                           cutoff_temperature=0.1, iterations_per_t=5,
                                           size_limit=20, rand_seed=seed)
    from kaiwu.cim import CIMOptimizer
    from kaiwu.common import CheckpointManager
    from kaiwu.torch_plugin._kaiwu_compat import PrecisionReducer

    CheckpointManager.save_dir = "qmoe_cim_checkpoints"
    return PrecisionReducer(CIMOptimizer(task_name="qmoe_routing", wait=True), precision=8)


def make_split(size, generator):
    """Draw noisy sensor readings for three directions and four mounting angles."""
    regimes = torch.tensor([0, 0, 0, 0, 0, 1, 2, 3]).repeat(size // 8)
    regimes = regimes[torch.randperm(size, generator=generator)]
    offset = torch.deg2rad(torch.tensor([-40., -15., 20., 40.]))[regimes]
    labels = torch.randint(3, (size,), generator=generator)
    direction = labels * (2 * math.pi / 3) + offset
    features = torch.stack((2 * direction.cos(), 2 * direction.sin(),
                            offset.cos(), offset.sin()), dim=1)
    features += 0.2 * torch.randn(size, 4, generator=generator)
    return features, labels


@torch.no_grad()
def evaluate(model, layer, data, batch_size):
    """Evaluate the final weights and sum dispatch counts across the split."""
    model.eval()
    features, labels = data
    loss_sum = correct = solver_time = 0
    loads = np.zeros(len(layer.experts), dtype=np.int64)
    for x, y in zip(features.split(batch_size), labels.split(batch_size)):
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += logits.argmax(1).eq(y).sum().item()
        stats = layer.get_last_stats()
        loads += stats["expert_loads"]
        solver_time += stats["solver_time_s"]
    return loss_sum / len(labels), correct / len(labels), loads, solver_time


def run(mode, args, train, val, device):
    sampler = build_sampler(mode, args.seed)
    config = QMoEConfig(num_experts=args.num_experts, top_k=args.top_k,
                        balance_penalty=args.balance_penalty,
                        coupling_strength=args.coupling_strength, use_ising=mode != "greedy")
    torch.manual_seed(args.seed)
    layer = QMoELayer(4, sampler, config)
    model = nn.Sequential(layer, nn.Linear(4, 3)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
    shuffle = torch.Generator().manual_seed(args.seed + 1)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    solver_time = 0.0
    x, y = train
    for _ in range(args.epochs):
        order = torch.randperm(len(y), generator=shuffle).to(device)
        for batch in order.split(args.batch_size):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x[batch]), y[batch])
            solver_time += layer.get_last_stats()["solver_time_s"]
            loss.backward()
            optimizer.step()

    train_loss, train_acc, _, train_solve = evaluate(model, layer, train, args.batch_size)
    val_loss, val_acc, loads, val_solve = evaluate(model, layer, val, args.batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_time = time.perf_counter() - start
    shares = loads[loads > 0] / loads.sum()
    return {
        "sampler": mode, "train_loss": train_loss, "val_loss": val_loss,
        "train_accuracy": train_acc, "val_accuracy": val_acc,
        "expert_loads": loads.tolist(), "load_cv": float(loads.std() / loads.mean()),
        "normalized_routing_entropy": float(-np.dot(shares, np.log(shares)) / math.log(len(loads))),
        "active_experts_ratio": len(shares) / len(loads),
        "wall_time_s": wall_time, "solver_time_s": solver_time + train_solve + val_solve,
    }


def print_results(results):
    headers = ["Greedy Top-k" if name == "greedy" else f"Ising ({r['sampler']})"
               for name, r in results.items()]
    print(f"{'Metric':28}" + "".join(f"{header:>24}" for header in headers))
    for key in next(iter(results.values())):
        if key == "sampler":
            continue
        values = [r[key] for r in results.values()]
        cells = [f"{v:.5f}" if isinstance(v, float) else str(v) for v in values]
        print(f"{key:28}" + "".join(f"{cell:>24}" for cell in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler", choices=("local", "sa", "cim", "greedy", "compare"),
                        default="compare")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--balance-penalty", type=float, default=1.0)
    parser.add_argument("--coupling-strength", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.seed < 0:
        parser.error("epochs and batch-size must be positive and seed must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(args.seed)
    train = tuple(t.to(device) for t in make_split(384, generator))
    val = tuple(t.to(device) for t in make_split(128, generator))
    print(f"Device {device} | seed {args.seed} | {args.epochs} epochs | "
          f"{len(train[1])} train / {len(val[1])} validation", flush=True)

    results = {}
    for mode in (("greedy", "local") if args.sampler == "compare" else (args.sampler,)):
        results["greedy" if mode == "greedy" else "ising"] = run(mode, args, train, val, device)
    print_results(results)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")


if __name__ == "__main__":
    main()

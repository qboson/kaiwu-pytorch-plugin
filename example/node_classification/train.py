"""Run a CPU node-classification comparison with validation-only selection."""

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

import torch
from torch.nn import functional
from kaiwu.classical import SimulatedAnnealingOptimizer
from kaiwu.license import init as init_license

from .data import load_cora, make_sbm
from .models import NodeClassifier, sampled_energy_loss


METHODS = ("gcn", "gcn-rbm-no-cd", "gcn-rbm")


@dataclass
class TrainConfig:
    """Shared training settings; split_seed is independent of model seeds."""

    epochs: int = 200
    patience: int = 50
    hidden: int = 64
    embedding: int = 16
    rbm_hidden: int = 16
    dropout: float = 0.5
    learning_rate: float = 0.01
    weight_decay: float = 0.0005
    cd_weight: float = 0.01
    cd_steps: int = 1
    sampler: str = "gibbs"
    sa_reads: int = 64

    def __post_init__(self):
        for name in ("epochs", "patience", "hidden", "embedding", "rbm_hidden",
                     "cd_steps", "sa_reads"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("dropout", "learning_rate", "weight_decay", "cd_weight"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.cd_weight < 0:
            raise ValueError("learning_rate must be positive; loss/decay weights nonnegative")
        if self.sampler not in ("gibbs", "sa"):
            raise ValueError("sampler must be gibbs or sa")


def _accuracy(logits, labels, mask):
    return (logits[mask].argmax(dim=1) == labels[mask]).float().mean().item()


def _sa_sampler(config, seed):
    # Activation is opt-in; importing or using Gibbs needs no SDK license.
    user_id, sdk_code = os.getenv("KAIWU_USER_ID"), os.getenv("KAIWU_SDK_CODE")
    if not user_id or not sdk_code:
        raise ValueError("SA requires KAIWU_USER_ID and KAIWU_SDK_CODE")
    init_license(user_id, sdk_code)
    return SimulatedAnnealingOptimizer(
        initial_temperature=10, alpha=0.9, cutoff_temperature=0.1,
        iterations_per_t=10, size_limit=config.sa_reads, rand_seed=seed, process_num=1,
    )


def train_one(graph, method, seed, config):
    """Train one model; read test labels only after restoring the best checkpoint."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    for mask in (graph.train_mask, graph.val_mask, graph.test_mask):
        if mask.dtype != torch.bool or mask.shape != graph.labels.shape or not mask.any():
            raise ValueError("Each split must have a nonempty boolean node mask")
    if ((graph.train_mask & graph.val_mask) | (graph.train_mask & graph.test_mask)
            | (graph.val_mask & graph.test_mask)).any():
        raise ValueError("Train, validation and test nodes must be disjoint")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1_000_000)
    model = NodeClassifier(
        graph.features.shape[1], graph.num_classes, config.hidden, config.embedding,
        config.rbm_hidden, config.dropout, use_rbm=method != "gcn",
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    use_energy = method == "gcn-rbm" and config.cd_weight > 0
    sampler = _sa_sampler(config, seed) if use_energy and config.sampler == "sa" else None
    best_loss, best_state, best_epoch = float("inf"), None, 0
    history, negative_samples = [], 0
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits, visible = model(graph.features, graph.adjacency)
        classification_loss = functional.cross_entropy(
            logits[graph.train_mask], graph.labels[graph.train_mask],
        )
        energy_loss = torch.zeros(())
        if use_energy:
            energy_loss, count = sampled_energy_loss(
                model.rbm, visible[graph.train_mask], generator, config.cd_steps, sampler,
            )
            negative_samples += count
        loss = classification_loss + config.cd_weight * energy_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss for {method}, epoch {epoch}")
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits, _ = model(graph.features, graph.adjacency)
            val_loss = functional.cross_entropy(
                val_logits[graph.val_mask], graph.labels[graph.val_mask],
            ).item()
            val_accuracy = _accuracy(val_logits, graph.labels, graph.val_mask)
        history.append({
            "epoch": epoch, "train_cross_entropy": classification_loss.item(),
            "sampled_energy_loss": energy_loss.item(), "val_cross_entropy": val_loss,
            "val_accuracy": val_accuracy,
        })
        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        if epoch - best_epoch >= config.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, _ = model(graph.features, graph.adjacency)
        scores = {
            "train_accuracy": _accuracy(logits, graph.labels, graph.train_mask),
            "val_accuracy": _accuracy(logits, graph.labels, graph.val_mask),
            "test_accuracy": _accuracy(logits, graph.labels, graph.test_mask),
        }
    return {
        "method": method, "seed": seed, "selected_epoch": best_epoch,
        "epochs_run": len(history), "selected_val_cross_entropy": best_loss,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "negative_samples": negative_samples, "seconds": time.perf_counter() - started,
        "sampler": config.sampler if use_energy else None,
        **scores, "history": history,
    }


def benchmark(graph, methods, seeds, config):
    """Use identical splits/settings and aggregate independent model seeds."""
    runs = []
    for method in methods:
        for seed in seeds:
            run = train_one(graph, method, seed, config)
            runs.append(run)
            print(f"{method:17s} seed={seed} val={run['val_accuracy']:.3f} "
                  f"test={run['test_accuracy']:.3f} epoch={run['selected_epoch']} "
                  f"seconds={run['seconds']:.2f}", flush=True)
    summary = {}
    for method in methods:
        scores = [run["test_accuracy"] for run in runs if run["method"] == method]
        summary[method] = {
            "test_accuracy_mean": statistics.mean(scores),
            "test_accuracy_std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "mean_seconds": statistics.mean(run["seconds"] for run in runs
                                            if run["method"] == method),
        }
    split_hashes = {
        name: hashlib.sha256(mask.numpy().tobytes()).hexdigest()
        for name, mask in (("train", graph.train_mask), ("validation", graph.val_mask),
                           ("test", graph.test_mask))
    }
    return {
        "dataset": graph.source, "nodes": graph.labels.numel(),
        "features": graph.features.shape[1], "classes": list(graph.class_names),
        "adjacency_nonzeros": graph.adjacency.values().numel(),
        "split_sizes": {"train": graph.train_mask.sum().item(),
                        "validation": graph.val_mask.sum().item(),
                        "test": graph.test_mask.sum().item()},
        "split_sha256": split_hashes, "config": asdict(config),
        "environment": {"python": platform.python_version(),
                        **{name: version(name)
                           for name in ("torch", "kaiwu", "kaiwu-torch-plugin")}},
        "device": "cpu", "threads": torch.get_num_threads(), "runs": runs, "summary": summary,
    }


def main(argv=None):
    """CLI entry point; default synthetic runs need neither network nor a license."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sbm", "cora"), default="sbm")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--download", action="store_true", help="Download pinned Cora text files")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results/benchmark.json")
    for name in ("epochs", "patience", "hidden", "embedding", "rbm_hidden", "cd_steps", "sa_reads"):
        parser.add_argument("--" + name.replace("_", "-"), type=int,
                            default=getattr(TrainConfig(), name))
    for name in ("dropout", "learning_rate", "weight_decay", "cd_weight"):
        parser.add_argument("--" + name.replace("_", "-"), type=float,
                            default=getattr(TrainConfig(), name))
    parser.add_argument("--sampler", choices=("gibbs", "sa"), default="gibbs",
                        help="SA requires KAIWU_USER_ID and KAIWU_SDK_CODE")
    args = parser.parse_args(argv)
    if args.threads <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("threads must be positive and model seeds must be distinct")
    if len(set(args.methods)) != len(args.methods):
        parser.error("methods must be distinct")
    config = TrainConfig(**{name: getattr(args, name) for name in asdict(TrainConfig())})
    if (args.sampler == "sa" and "gcn-rbm" in args.methods and config.cd_weight > 0
            and not (os.getenv("KAIWU_USER_ID") and os.getenv("KAIWU_SDK_CODE"))):
        parser.error("SA requires KAIWU_USER_ID and KAIWU_SDK_CODE; use Gibbs offline")
    torch.set_num_threads(args.threads)
    graph = (load_cora(args.data_dir, args.download, args.split_seed)
             if args.dataset == "cora" else make_sbm(args.split_seed))
    result = benchmark(graph, args.methods, args.seeds, config)
    result["split_seed"] = args.split_seed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report: {args.output}")
    return result


if __name__ == "__main__":
    main()

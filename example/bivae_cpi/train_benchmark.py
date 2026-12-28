# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Benchmark runner comparing Gaussian BiVAE vs Bilateral QBM-VAE on BiVAE-CPI.

Supports two evaluation modes:
- ``bilateral``: Direct matched-budget comparison of ``BilateralGaussianVAE``
  (paper baseline), ``BilateralQBMVAE(coupled=False)`` (uncoupled Bernoulli
  ablation), and ``BilateralQBMVAE(coupled=True)`` (coupled KPP Boltzmann
  Machine prior).
- ``end_to_end``: Extracts frozen bilateral latent representations from Stage 1
  and feeds them into the full multimodal ``BilateralCPIClassifier`` (pure
  PyTorch 3-layer GIN + 3-layer Gated 1D-CNN + Morgan fingerprint MLP).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn.functional as F

from data import (
    CPIDatasetBundle,
    collate_graph_batch,
    generate_synthetic_cpi_dataset,
    load_bivae_cpi_dataset,
    split_cpi_indices,
)
from models import (
    BilateralCPIClassifier,
    BilateralGaussianVAE,
    BilateralModelConfig,
    BilateralQBMVAE,
)
from samplers import create_sampler


def _ensure_kaiwu_license_if_needed(sampler_backend: str) -> None:
    """Activate Kaiwu license via example/license_activate.py for SDK backends."""
    if sampler_backend not in ("sa", "cim"):
        return
    helper_path = Path(__file__).resolve().parents[1] / "license_activate.py"
    if not helper_path.exists():
        return
    spec = importlib.util.spec_from_file_location("kpp_license_activate", helper_path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ensure_license()


def find_best_f1_threshold(
    labels: np.ndarray, probabilities: np.ndarray
) -> float:
    """Select the F1-maximizing probability threshold strictly on validation data."""
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    y_prob = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.1, 0.9, 81):
        score = float(f1_score(y_true, (y_prob >= thr).astype(np.int64), zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def compute_classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute ROC-AUC, AUPRC, F1, Precision, Recall, and Accuracy."""
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    y_prob = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    y_pred = (y_prob >= threshold).astype(np.int64)
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def _train_bilateral_model(
    model_name: str,
    bundle: CPIDatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Train one bilateral model (bivae / bernvae / qbmvae) for one seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = BilateralModelConfig(
        compound_input_dim=int(bundle.fingerprints.shape[1]),
        protein_input_dim=int(bundle.protein_features.shape[1]),
        hidden_dim=int(args.hidden_dim),
        latent_dim=int(args.latent_dim),
        dropout=float(args.dropout),
        dist_beta=float(args.dist_beta),
        prior_type=str(args.prior_type),
        coupled=(model_name == "qbmvae"),
        bm_weight_decay=float(args.bm_weight_decay),
        bm_clip_bound=float(args.bm_clip_bound),
    )

    xc_all = torch.from_numpy(bundle.fingerprints).to(device)
    xp_all = torch.from_numpy(bundle.protein_features).to(device)
    y_all = torch.from_numpy(bundle.labels.astype(np.float32)).to(device)

    tr_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    va_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
    te_t = torch.as_tensor(test_idx, dtype=torch.long, device=device)

    xc_tr, xp_tr, y_tr = xc_all[tr_t], xp_all[tr_t], y_all[tr_t]
    xc_va, xp_va = xc_all[va_t], xp_all[va_t]
    xc_te, xp_te = xc_all[te_t], xp_all[te_t]
    y_va_np = bundle.labels[val_idx]
    y_te_np = bundle.labels[test_idx]

    started = time.perf_counter()
    val_curve: list[float] = []
    best_val_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_test_metrics: dict[str, float] = {}
    bm_stats: dict[str, float] = {}

    if model_name == "bivae":
        model: BilateralGaussianVAE | BilateralQBMVAE = BilateralGaussianVAE(cfg).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        sampler = None
        bm_optimizer = None
    else:
        model = BilateralQBMVAE(cfg, device=device).to(device)
        optimizer = torch.optim.Adam(
            model.encoder_decoder_parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        bm_optimizer = torch.optim.Adam(model.bm_parameters(), lr=args.bm_lr)
        sampler = create_sampler(
            args.sampler,
            num_reads=args.num_reads,
            num_sweeps=args.num_sweeps,
            seed=seed,
            task_name=f"bivae_cpi_{bundle.name}_{model_name}_s{seed}",
            save_dir=Path(args.output_dir) / "cim_checkpoints",
        )

    batch_size = max(1, int(args.batch_size))
    num_train = len(train_idx)

    for _ in range(int(args.epochs)):
        model.train()
        perm = torch.randperm(num_train, device=device)
        neg_c = None
        neg_p = None
        if isinstance(model, BilateralQBMVAE):
            neg_c, neg_p = model.sample_priors(sampler)

        for start in range(0, num_train, batch_size):
            batch_idx = perm[start : start + batch_size]
            xb_c, xb_p, yb = xc_tr[batch_idx], xp_tr[batch_idx], y_tr[batch_idx]

            if isinstance(model, BilateralGaussianVAE):
                out = model(xb_c, xb_p)
                loss = (
                    F.binary_cross_entropy_with_logits(out["logits"], yb)
                    + args.gaussian_kl_beta * out["kl_loss"]
                    + args.recon_weight * out["recon_loss"]
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            else:
                out = model(xb_c, xb_p, neg_c, neg_p)
                ae_loss = (
                    F.binary_cross_entropy_with_logits(out["logits"], yb)
                    + args.qbm_kl_beta * out["kl_loss"]
                    + args.recon_weight * out["recon_loss"]
                )
                optimizer.zero_grad()
                ae_loss.backward()
                optimizer.step()

                assert bm_optimizer is not None
                bm_optimizer.zero_grad()
                out["bm_loss"].backward()
                bm_optimizer.step()
                model.clip_bm_parameters()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(xc_va, xp_va)["logits"]).cpu().numpy()
            va_auc = float(roc_auc_score(y_va_np, va_probs))
            val_curve.append(va_auc)
            if va_auc > best_val_auc:
                best_val_auc = va_auc
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                val_thr = find_best_f1_threshold(y_va_np, va_probs)
                te_probs = torch.sigmoid(model(xc_te, xp_te)["logits"]).cpu().numpy()
                best_test_metrics = compute_classification_metrics(
                    y_te_np, te_probs, threshold=val_thr
                )

    elapsed = time.perf_counter() - started
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    if isinstance(model, BilateralQBMVAE):
        bm_stats = model.bm_coupling_stats()

    with torch.no_grad():
        comp_latents, prot_latents = model.encode_representations(xc_all, xp_all)

    record = {
        "seed": seed,
        "best_val_auc": best_val_auc,
        "test_metrics": best_test_metrics,
        "val_auc_curve": [round(v, 5) for v in val_curve],
        "elapsed_seconds": round(elapsed, 3),
        "bm_stats": bm_stats,
    }
    return record, comp_latents.detach().cpu(), prot_latents.detach().cpu()


def _train_end_to_end_classifier(
    bundle: CPIDatasetBundle,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    comp_latents: torch.Tensor,
    prot_latents: torch.Tensor,
    *,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train the pure-PyTorch GIN + GatedCNN + FP + Bilateral fusion model."""
    torch.manual_seed(seed + 100)
    np.random.seed(seed + 100)
    clf = BilateralCPIClassifier(
        num_atoms=bundle.num_atoms,
        num_aminos=bundle.num_aminos,
        latent_dim=int(comp_latents.shape[1]),
        embed_dim=int(args.e2e_embed_dim),
        fingerprint_dim=int(bundle.fingerprints.shape[1]),
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.Adam(
        clf.parameters(), lr=args.e2e_lr, weight_decay=args.weight_decay
    )
    batch_size = max(1, int(args.e2e_batch_size))
    rng = np.random.default_rng(seed + 100)
    started = time.perf_counter()
    best_val_auc = -1.0
    best_test_metrics: dict[str, float] = {}

    def _predict(indices: np.ndarray) -> np.ndarray:
        clf.eval()
        probs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                batch = collate_graph_batch(
                    bundle,
                    indices[start : start + batch_size],
                    comp_latents,
                    prot_latents,
                    device,
                )
                logits = clf(
                    batch["atoms"],
                    batch["adjacencies"],
                    batch["atom_mask"],
                    batch["aminos"],
                    batch["amino_mask"],
                    batch["fingerprints"],
                    batch["compound_latent"],
                    batch["protein_latent"],
                )
                probs.append(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(probs, axis=0)

    for _ in range(int(args.e2e_epochs)):
        clf.train()
        order = rng.permutation(train_idx)
        for start in range(0, len(order), batch_size):
            batch = collate_graph_batch(
                bundle,
                order[start : start + batch_size],
                comp_latents,
                prot_latents,
                device,
            )
            logits = clf(
                batch["atoms"],
                batch["adjacencies"],
                batch["atom_mask"],
                batch["aminos"],
                batch["amino_mask"],
                batch["fingerprints"],
                batch["compound_latent"],
                batch["protein_latent"],
            )
            loss = F.cross_entropy(logits, batch["labels"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        va_probs = _predict(val_idx)
        va_auc = float(roc_auc_score(bundle.labels[val_idx], va_probs))
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            val_thr = find_best_f1_threshold(bundle.labels[val_idx], va_probs)
            te_probs = _predict(test_idx)
            best_test_metrics = compute_classification_metrics(
                bundle.labels[test_idx], te_probs, threshold=val_thr
            )

    return {
        "seed": seed,
        "best_val_auc": best_val_auc,
        "test_metrics": best_test_metrics,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def _aggregate_metrics(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Compute mean and standard deviation across seeds for each metric."""
    metric_keys = ("auc", "auprc", "f1", "precision", "recall", "accuracy")
    summary: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        values = [run["test_metrics"][key] for run in runs]
        summary[key] = {
            "mean": round(float(np.mean(values)), 6),
            "std": round(float(np.std(values)), 6),
        }
    return summary


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the configured BiVAE vs BiQBMVAE benchmark and save summary JSON."""
    _ensure_kaiwu_license_if_needed(args.sampler)
    device = torch.device(args.device)
    include_graphs = args.mode == "end_to_end"

    if args.dataset == "synthetic":
        bundle = generate_synthetic_cpi_dataset(
            num_pairs=args.synthetic_pairs, seed=args.seeds[0]
        )
    else:
        bundle = load_bivae_cpi_dataset(
            args.data_dir,
            dataset_name=args.dataset,
            protein_feature_dim=args.protein_feature_dim,
            include_graphs=include_graphs,
        )

    models_to_run = (
        ["bivae", "bernvae", "qbmvae"] if args.model == "all" else [args.model]
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "dataset": bundle.name,
        "num_pairs": int(len(bundle.labels)),
        "num_positives": int(bundle.labels.sum()),
        "num_negatives": int(len(bundle.labels) - bundle.labels.sum()),
        "split_mode": args.split,
        "mode": args.mode,
        "sampler": args.sampler,
        "prior_type": args.prior_type,
        "seeds": [int(s) for s in args.seeds],
        "hyperparameters": {
            "hidden_dim": args.hidden_dim,
            "latent_dim": args.latent_dim,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "bm_lr": args.bm_lr,
            "weight_decay": args.weight_decay,
            "gaussian_kl_beta": args.gaussian_kl_beta,
            "qbm_kl_beta": args.qbm_kl_beta,
            "recon_weight": args.recon_weight,
            "dist_beta": args.dist_beta,
            "num_reads": args.num_reads,
            "num_sweeps": args.num_sweeps,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
        },
        "models": {},
    }

    for model_name in models_to_run:
        stage1_runs: list[dict[str, Any]] = []
        e2e_runs: list[dict[str, Any]] = []
        for seed in args.seeds:
            tr_idx, va_idx, te_idx = split_cpi_indices(
                bundle, split_mode=args.split, seed=int(seed)
            )
            record, comp_lat, prot_lat = _train_bilateral_model(
                model_name,
                bundle,
                tr_idx,
                va_idx,
                te_idx,
                args=args,
                seed=int(seed),
                device=device,
            )
            stage1_runs.append(record)
            tm = record["test_metrics"]
            print(
                f"[{bundle.name}/{args.split}] {model_name:7s} seed={seed} | "
                f"AUC={tm['auc']:.4f} AUPRC={tm['auprc']:.4f} F1={tm['f1']:.4f} "
                f"({record['elapsed_seconds']:.1f}s)",
                flush=True,
            )
            if args.mode == "end_to_end":
                e2e_rec = _train_end_to_end_classifier(
                    bundle,
                    tr_idx,
                    va_idx,
                    te_idx,
                    comp_lat,
                    prot_lat,
                    args=args,
                    seed=int(seed),
                    device=device,
                )
                e2e_runs.append(e2e_rec)
                em = e2e_rec["test_metrics"]
                print(
                    f"  -> end-to-end {model_name:7s} seed={seed} | "
                    f"AUC={em['auc']:.4f} AUPRC={em['auprc']:.4f} F1={em['f1']:.4f} "
                    f"({e2e_rec['elapsed_seconds']:.1f}s)",
                    flush=True,
                )

        model_entry: dict[str, Any] = {
            "summary": _aggregate_metrics(stage1_runs),
            "runs": stage1_runs,
        }
        if e2e_runs:
            model_entry["end_to_end_summary"] = _aggregate_metrics(e2e_runs)
            model_entry["end_to_end_runs"] = e2e_runs
        results["models"][model_name] = model_entry

    summary_path = output_dir / f"summary_{bundle.name}_{args.split}.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved benchmark summary to {summary_path}", flush=True)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the BiVAE-CPI benchmark."""
    parser = argparse.ArgumentParser(
        description="Compare Gaussian BiVAE vs KPP Bilateral QBM-VAE on CPI prediction."
    )
    parser.add_argument(
        "--dataset", choices=("human", "celegans", "synthetic"), default="synthetic"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Path to cloned YuBinLab-QUST/BiVAE-CPI repository.",
    )
    parser.add_argument(
        "--split", choices=("random_pair", "cold_compound"), default="random_pair"
    )
    parser.add_argument(
        "--model", choices=("bivae", "bernvae", "qbmvae", "all"), default="all"
    )
    parser.add_argument(
        "--mode", choices=("bilateral", "end_to_end"), default="bilateral"
    )
    parser.add_argument(
        "--sampler", choices=("local_sa", "sa", "cim"), default="local_sa"
    )
    parser.add_argument("--prior-type", choices=("bm", "rbm"), default="bm")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=24)
    parser.add_argument("--protein-feature-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bm-lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gaussian-kl-beta", type=float, default=0.05)
    parser.add_argument("--qbm-kl-beta", type=float, default=0.02)
    parser.add_argument("--recon-weight", type=float, default=0.5)
    parser.add_argument("--dist-beta", type=float, default=2.0)
    parser.add_argument("--bm-weight-decay", type=float, default=1e-3)
    parser.add_argument("--bm-clip-bound", type=float, default=1.5)
    parser.add_argument("--num-reads", type=int, default=32)
    parser.add_argument("--num-sweeps", type=int, default=8)
    parser.add_argument("--e2e-epochs", type=int, default=12)
    parser.add_argument("--e2e-batch-size", type=int, default=64)
    parser.add_argument("--e2e-embed-dim", type=int, default=64)
    parser.add_argument("--e2e-lr", type=float, default=5e-4)
    parser.add_argument("--synthetic-pairs", type=int, default=400)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = parse_args(argv)
    run_benchmark(args)


if __name__ == "__main__":
    main()

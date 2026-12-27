# -*- coding: utf-8 -*-
"""Unsupervised rotating-machinery fault detection with GBRBM free energy.

Trains a ``GaussianBernoulliRestrictedBoltzmannMachine`` (GBRBM) exclusively on
healthy vibration log-power spectra using Contrastive Divergence (CD-k) via
Gibbs sampling, with an optional Kaiwu Simulated Annealing (SA) Ising hook.

At test time, faults are scored by the exact analytical **free energy**
(``model.marginal_energy(v)``), where the binary hidden units are marginalized
out in closed form. Results are benchmarked on a strictly held-out test set
against a classical PCA reconstruction-error baseline fitted on the same
healthy training split.

Usage:
    # Fast smoke test (~2-4 seconds on CPU)
    python example/gbrbm_vibration_fault/train_vibration_gbrbm.py --quick --output-dir tmp_vib

    # Full experiment (auto-selects CUDA GPU if available, otherwise CPU)
    python example/gbrbm_vibration_fault/train_vibration_gbrbm.py --epochs 80 --output-dir output
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset

# Allow running both as a standalone script and via import from another cwd.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from generate_data import DEFAULT_N_BINS, VibrationDataset, build_vibration_dataset

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    """Resolve CLI device specifier to a concrete ``torch.device``."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def compute_gbrbm_free_energy(
    model: GaussianBernoulliRestrictedBoltzmannMachine,
    features: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute exact GBRBM free energy ``F(v) = marginal_energy(v)``."""
    model.eval()
    scores: list[np.ndarray] = []
    for start in range(0, len(features), batch_size):
        batch = torch.from_numpy(features[start : start + batch_size]).to(
            device=model.device, dtype=model.dtype
        )
        energy = model.marginal_energy(batch)
        scores.append(energy.detach().cpu().numpy())
    return np.concatenate(scores, axis=0)


@torch.no_grad()
def compute_gbrbm_recon_mse(
    model: GaussianBernoulliRestrictedBoltzmannMachine,
    features: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute deterministic one-step GBRBM reconstruction MSE per sample."""
    model.eval()
    errors: list[np.ndarray] = []
    for start in range(0, len(features), batch_size):
        batch = torch.from_numpy(features[start : start + batch_size]).to(
            device=model.device, dtype=model.dtype
        )
        h_prob = model.infer_from_gaussian(batch, binarize=False)[:, model.num_gaussian :]
        v_recon = model.infer_from_bernoulli(h_prob, no_random=True)[:, : model.num_gaussian]
        mse = torch.mean((batch - v_recon).square(), dim=-1)
        errors.append(mse.detach().cpu().numpy())
    return np.concatenate(errors, axis=0)


def select_best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick anomaly score threshold that maximizes F1 on the validation split."""
    quantiles = np.linspace(0.01, 0.99, 197)
    candidates = np.unique(np.quantile(scores, quantiles))
    best_thresh = float(candidates[0])
    best_f1 = -1.0
    for thresh in candidates:
        preds = (scores >= thresh).astype(np.int64)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thresh = float(thresh)
    return best_thresh


def evaluate_anomaly_scores(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    severity_test: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute leak-free anomaly detection metrics (threshold tuned on val only)."""
    threshold = select_best_f1_threshold(y_val, val_scores)
    y_pred = (test_scores >= threshold).astype(np.int64)

    healthy_mask = y_test == 0
    fault_mask = y_test == 1
    h_mean = float(np.mean(test_scores[healthy_mask]))
    h_std = float(np.std(test_scores[healthy_mask]))
    f_mean = float(np.mean(test_scores[fault_mask]))
    f_std = float(np.std(test_scores[fault_mask]))
    pooled_std = float(np.sqrt(0.5 * (h_std**2 + f_std**2) + 1e-12))
    cohens_d = float((f_mean - h_mean) / pooled_std)

    metrics: dict[str, Any] = {
        "roc_auc": float(roc_auc_score(y_test, test_scores)),
        "pr_auc": float(average_precision_score(y_test, test_scores)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "threshold": threshold,
        "healthy_score_mean": h_mean,
        "healthy_score_std": h_std,
        "fault_score_mean": f_mean,
        "fault_score_std": f_std,
        "cohens_d": cohens_d,
    }

    if severity_test is not None:
        by_severity: dict[str, dict[str, float]] = {}
        for sev in ("incipient", "developed"):
            mask = (severity_test == "healthy") | (severity_test == sev)
            sev_only = severity_test == sev
            if np.any(sev_only) and len(np.unique(y_test[mask])) == 2:
                by_severity[sev] = {
                    "roc_auc": float(roc_auc_score(y_test[mask], test_scores[mask])),
                    "recall_at_val_threshold": float(np.mean(y_pred[sev_only])),
                }
        if by_severity:
            metrics["by_severity"] = by_severity

    return metrics


def train_gbrbm(
    dataset: VibrationDataset,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 5e-3,
    n_hidden: int = 48,
    cd_k: int = 3,
    weight_decay: float = 1e-4,
    log_var_min: float = -2.5,
    log_var_max: float = 1.5,
    verbose: bool = True,
) -> tuple[GaussianBernoulliRestrictedBoltzmannMachine, dict[str, list[float]]]:
    """Train a GBRBM on healthy vibration spectra with Contrastive Divergence.

    Notice that **no fault labels** are used during parameter optimization.
    Validation healthy/fault energies are recorded strictly as read-only
    diagnostics to visualize convergence.
    """
    n_features = dataset.x_train.shape[1]
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=n_features,
        num_hidden=n_hidden,
        is_visible_gaussian=True,
        dtype=torch.float32,
        device=device,
    )
    # Initialize Gaussian visible means/variances near standardized healthy data.
    with torch.no_grad():
        train_tensor = torch.from_numpy(dataset.x_train).to(device=device)
        model.mu.copy_(train_tensor.mean(dim=0))
        init_var = train_tensor.var(dim=0, unbiased=False).clamp(min=0.25, max=2.0)
        model.log_var.copy_(torch.log(init_var))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
    )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(dataset.x_train)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_free_energy": [],
        "val_healthy_free_energy": [],
        "val_fault_free_energy": [],
        "train_recon_mse": [],
        "val_roc_auc": [],
    }

    val_healthy_mask = dataset.y_val == 0
    val_fault_mask = dataset.y_val == 1

    for epoch in range(1, epochs + 1):
        model.train()
        for (batch_x,) in loader:
            v_pos = batch_x.to(device=device, dtype=model.dtype)
            pos_energy = model.positive_phase_energy_expectation(v_pos, enable_grad=True)

            # Negative phase via k-step Gibbs sampling initialized from data (CD-k)
            s_neg = model.gibbs_sample(
                n_step=cd_k,
                n_burnin=cd_k,
                s_gaussian=v_pos.detach(),
            )
            neg_energy = model.energy(s_neg.detach(), enable_grad=True)

            # CD-k gradient estimate of negative log-likelihood + light L2 penalty
            loss = (
                pos_energy.mean()
                - neg_energy.mean()
                + weight_decay * model.quadratic_coef.square().mean()
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            # Prevent variance collapse on continuous spectral features
            with torch.no_grad():
                model.log_var.clamp_(min=log_var_min, max=log_var_max)

        scheduler.step()

        # Read-only convergence diagnostics (no gradients, no parameter selection)
        tr_fe = compute_gbrbm_free_energy(model, dataset.x_train)
        va_fe = compute_gbrbm_free_energy(model, dataset.x_val)
        tr_mse = compute_gbrbm_recon_mse(model, dataset.x_train)
        va_auc = float(roc_auc_score(dataset.y_val, va_fe))

        history["epoch"].append(float(epoch))
        history["train_free_energy"].append(float(np.mean(tr_fe)))
        history["val_healthy_free_energy"].append(float(np.mean(va_fe[val_healthy_mask])))
        history["val_fault_free_energy"].append(float(np.mean(va_fe[val_fault_mask])))
        history["train_recon_mse"].append(float(np.mean(tr_mse)))
        history["val_roc_auc"].append(va_auc)

        if verbose and (epoch == 1 or epoch % max(1, epochs // 5) == 0 or epoch == epochs):
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"F(train)={np.mean(tr_fe):7.2f} | "
                f"F(val_ok)={np.mean(va_fe[val_healthy_mask]):7.2f} | "
                f"F(val_fault)={np.mean(va_fe[val_fault_mask]):7.2f} | "
                f"recon_mse={np.mean(tr_mse):.3f} | "
                f"val_AUC={va_auc:.4f}"
            )

    return model, history


def run_optional_kaiwu_sa_check(
    model: GaussianBernoulliRestrictedBoltzmannMachine,
) -> dict[str, Any]:
    """Optional demonstration of GBRBM -> Ising matrix -> Kaiwu SA sampling.

    Converting the Bernoulli hidden layer to an Ising matrix via
    ``model.get_ising_matrix()`` works completely offline. Calling
    ``SimulatedAnnealingOptimizer`` requires a locally initialized Kaiwu SDK
    license (see ``example/license_activate.py``); in non-interactive
    environments without a license this hook reports the Ising matrix shape
    and exits cleanly instead of blocking on stdin.
    """
    ising_mat = model.get_ising_matrix()
    result: dict[str, Any] = {
        "enabled": True,
        "ising_shape": list(ising_mat.shape),
        "ising_symmetric": bool(np.allclose(ising_mat, ising_mat.T, atol=1e-5)),
    }
    try:
        from kaiwu.classical import SimulatedAnnealingOptimizer
    except ImportError as exc:
        result["ok"] = False
        result["reason"] = f"kaiwu import failed: {exc}"
        return result

    if not sys.stdin.isatty():
        result["ok"] = False
        result["reason"] = (
            "Skipped SA solve in non-interactive session "
            "(initialize Kaiwu license locally via example/license_activate.py)."
        )
        return result

    sampler = SimulatedAnnealingOptimizer(
        initial_temperature=10.0,
        alpha=0.95,
        cutoff_temperature=0.01,
        iterations_per_t=20,
        size_limit=8,
    )
    try:
        samples = model.sample(sampler)
    except Exception as exc:  # pragma: no cover - depends on external license
        result["ok"] = False
        result["reason"] = f"SA solve failed: {exc}"
        return result

    energies = model.energy(samples).detach().cpu().numpy()
    result.update(
        {
            "ok": True,
            "n_samples": int(samples.shape[0]),
            "sample_energy_mean": float(np.mean(energies)),
        }
    )
    return result


def fit_pca_baseline(
    dataset: VibrationDataset,
    variance_ratio: float = 0.95,
) -> tuple[PCA, np.ndarray, np.ndarray]:
    """Fit PCA strictly on healthy training data and return val/test recon MSE."""
    pca = PCA(n_components=variance_ratio, random_state=dataset.metadata["seed"])
    pca.fit(dataset.x_train)

    def _recon_mse(x: np.ndarray) -> np.ndarray:
        x_hat = pca.inverse_transform(pca.transform(x))
        return np.mean((x - x_hat) ** 2, axis=1)

    return pca, _recon_mse(dataset.x_val), _recon_mse(dataset.x_test)


def save_summary_figure(
    dataset: VibrationDataset,
    history: dict[str, list[float]],
    gbrbm_test_scores: np.ndarray,
    gbrbm_threshold: float,
    pca_test_scores: np.ndarray,
    gbrbm_metrics: dict[str, Any],
    pca_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    """Create a 300 DPI 2x2 publication-quality diagnostic figure."""
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.25,
        }
    )

    # Colorblind-safe Okabe-Ito inspired palette
    c_healthy = "#0072B2"
    c_incipient = "#E69F00"
    c_developed = "#D55E00"
    c_pca = "#009E73"
    c_dark = "#222222"

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Log-power spectrum comparison
    ax = axes[0, 0]
    freqs_khz = dataset.sample_psd_freqs / 1000.0
    h_mean = dataset.sample_psd_healthy.mean(axis=0)
    h_std = dataset.sample_psd_healthy.std(axis=0)
    inc_mean = dataset.sample_psd_incipient.mean(axis=0)
    dev_mean = dataset.sample_psd_developed.mean(axis=0)

    ax.axvspan(2.6, 3.8, color="#D55E00", alpha=0.08, label="Resonance band (2.6–3.8 kHz)")
    ax.fill_between(freqs_khz, h_mean - h_std, h_mean + h_std, color=c_healthy, alpha=0.18)
    ax.plot(freqs_khz, h_mean, color=c_healthy, lw=1.8, label="Healthy (mean ± 1σ)")
    ax.plot(freqs_khz, inc_mean, color=c_incipient, lw=1.6, ls="--", label="Outer-race (incipient)")
    ax.plot(freqs_khz, dev_mean, color=c_developed, lw=1.7, label="Outer-race (developed)")
    ax.set_title("(a) Welch Log-Power Vibration Spectra")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("log10 PSD (a.u.)")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # (b) Free-energy training convergence curve
    ax = axes[0, 1]
    ep = history["epoch"]
    ax.plot(ep, history["train_free_energy"], color=c_healthy, lw=2.0, label="Healthy (train)")
    ax.plot(ep, history["val_healthy_free_energy"], color=c_pca, lw=1.7, ls="--", label="Healthy (val)")
    ax.plot(ep, history["val_fault_free_energy"], color=c_developed, lw=2.0, label="Fault (val, diagnostic)")
    ax.set_title("(b) GBRBM Free-Energy Training Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Marginal Energy F(v)")
    ax.grid(True)
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    # (c) Held-out test anomaly score distribution
    ax = axes[1, 0]
    h_scores = gbrbm_test_scores[dataset.severity_test == "healthy"]
    inc_scores = gbrbm_test_scores[dataset.severity_test == "incipient"]
    dev_scores = gbrbm_test_scores[dataset.severity_test == "developed"]
    lo = float(np.percentile(gbrbm_test_scores, 0.5))
    hi = float(np.percentile(gbrbm_test_scores, 99.5))
    pad = 0.08 * (hi - lo + 1e-6)
    xs = np.linspace(lo - pad, hi + pad, 300)

    for arr, color, label in [
        (h_scores, c_healthy, "Healthy"),
        (inc_scores, c_incipient, "Incipient fault"),
        (dev_scores, c_developed, "Developed fault"),
    ]:
        if len(arr) >= 2 and np.std(arr) > 1e-8:
            ax.hist(arr, bins=24, density=True, alpha=0.22, color=color, edgecolor="none")
            kde = gaussian_kde(arr)
            ax.plot(xs, kde(xs), color=color, lw=2.0, label=label)
        elif len(arr) > 0:
            ax.hist(arr, bins=10, density=True, alpha=0.45, color=color, label=label)

    ax.axvline(
        gbrbm_threshold,
        color=c_dark,
        ls="--",
        lw=1.6,
        label=f"Val-tuned F1 thresh ({gbrbm_threshold:.1f})",
    )
    ax.set_title("(c) Held-Out Test Free-Energy Distributions")
    ax.set_xlabel("GBRBM Marginal Energy F(v)  (higher = more anomalous)")
    ax.set_ylabel("Density")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # (d) ROC curve comparison
    ax = axes[1, 1]
    fpr_g, tpr_g, _ = roc_curve(dataset.y_test, gbrbm_test_scores)
    fpr_p, tpr_p, _ = roc_curve(dataset.y_test, pca_test_scores)
    ax.plot(
        fpr_g,
        tpr_g,
        color=c_developed,
        lw=2.3,
        label=f"GBRBM Free Energy (AUC = {gbrbm_metrics['roc_auc']:.4f})",
    )
    ax.plot(
        fpr_p,
        tpr_p,
        color=c_pca,
        lw=2.0,
        ls="-.",
        label=f"PCA Recon Error (AUC = {pca_metrics['roc_auc']:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="#888888", ls=":", lw=1.3, label="Random chance (AUC = 0.5000)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.set_title("(d) Test ROC Curve: GBRBM vs. PCA Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.suptitle(
        "Bearing Vibration Fault Detection via GBRBM Marginal Free Energy",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_experiment(
    seed: int = 42,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 5e-3,
    n_hidden: int = 48,
    cd_k: int = 3,
    weight_decay: float = 1e-4,
    n_bins: int = DEFAULT_N_BINS,
    pca_variance: float = 0.95,
    device_arg: str = "auto",
    quick: bool = False,
    use_kaiwu_sa: bool = False,
    output_dir: str | Path = "output",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the complete vibration fault detection pipeline and save artifacts."""
    set_seed(seed)
    device = resolve_device(device_arg)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        ds_kwargs = dict(
            seed=seed,
            n_train_healthy=240,
            n_val_healthy=60,
            n_val_incipient=30,
            n_val_developed=30,
            n_test_healthy=80,
            n_test_incipient=40,
            n_test_developed=40,
            n_bins=n_bins,
        )
        epochs = min(epochs, 15)
        n_hidden = min(n_hidden, 16)
        cd_k = 1
    else:
        ds_kwargs = dict(seed=seed, n_bins=n_bins)

    if verbose:
        print(
            f"[GBRBM Vibration Fault] device={device} | torch={torch.__version__} | "
            f"seed={seed} | epochs={epochs} | hidden={n_hidden} | cd_k={cd_k} | quick={quick}"
        )

    dataset = build_vibration_dataset(**ds_kwargs)
    t0 = time.perf_counter()
    model, history = train_gbrbm(
        dataset=dataset,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        n_hidden=n_hidden,
        cd_k=cd_k,
        weight_decay=weight_decay,
        verbose=verbose,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_time_s = float(time.perf_counter() - t0)

    # GBRBM scoring (free energy primary + reconstruction MSE diagnostic)
    gbrbm_val_fe = compute_gbrbm_free_energy(model, dataset.x_val)
    gbrbm_test_fe = compute_gbrbm_free_energy(model, dataset.x_test)
    gbrbm_metrics = evaluate_anomaly_scores(
        dataset.y_val,
        gbrbm_val_fe,
        dataset.y_test,
        gbrbm_test_fe,
        severity_test=dataset.severity_test,
    )

    gbrbm_val_mse = compute_gbrbm_recon_mse(model, dataset.x_val)
    gbrbm_test_mse = compute_gbrbm_recon_mse(model, dataset.x_test)
    gbrbm_mse_metrics = evaluate_anomaly_scores(
        dataset.y_val,
        gbrbm_val_mse,
        dataset.y_test,
        gbrbm_test_mse,
        severity_test=dataset.severity_test,
    )

    # Classical PCA baseline fitted strictly on healthy train split
    pca, pca_val_err, pca_test_err = fit_pca_baseline(dataset, variance_ratio=pca_variance)
    pca_metrics = evaluate_anomaly_scores(
        dataset.y_val,
        pca_val_err,
        dataset.y_test,
        pca_test_err,
        severity_test=dataset.severity_test,
    )

    sa_check: dict[str, Any] = {"enabled": False}
    if use_kaiwu_sa:
        sa_check = run_optional_kaiwu_sa_check(model)

    plot_filename = "gbrbm_vibration_fault_summary.png"
    plot_path = out_dir / plot_filename
    save_summary_figure(
        dataset=dataset,
        history=history,
        gbrbm_test_scores=gbrbm_test_fe,
        gbrbm_threshold=gbrbm_metrics["threshold"],
        pca_test_scores=pca_test_err,
        gbrbm_metrics=gbrbm_metrics,
        pca_metrics=pca_metrics,
        output_path=plot_path,
    )

    results: dict[str, Any] = {
        "experiment": "gbrbm_vibration_fault",
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "torch_version": torch.__version__,
        "quick_mode": quick,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "cd_k": cd_k,
        "weight_decay": weight_decay,
        "n_features": int(dataset.x_train.shape[1]),
        "n_hidden": int(n_hidden),
        "train_time_s": round(train_time_s, 4),
        "pca_n_components": int(pca.n_components_),
        "pca_explained_variance_ratio": float(np.sum(pca.explained_variance_ratio_)),
        "dataset": dataset.metadata,
        "metrics": {
            "gbrbm_free_energy": gbrbm_metrics,
            "gbrbm_recon_mse": gbrbm_mse_metrics,
            "pca_recon_error": pca_metrics,
        },
        "kaiwu_sa_check": sa_check,
        "history": history,
        "artifacts": {
            "metrics_json": "metrics.json",
            "summary_plot": plot_filename,
        },
    }

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if verbose:
        print("\n=== Held-Out Test Summary ===")
        print(
            f"GBRBM Free Energy : ROC-AUC={gbrbm_metrics['roc_auc']:.4f} | "
            f"PR-AUC={gbrbm_metrics['pr_auc']:.4f} | F1={gbrbm_metrics['f1']:.4f} | "
            f"Cohen's d={gbrbm_metrics['cohens_d']:.2f}"
        )
        print(
            f"GBRBM Recon MSE   : ROC-AUC={gbrbm_mse_metrics['roc_auc']:.4f} | "
            f"PR-AUC={gbrbm_mse_metrics['pr_auc']:.4f} | F1={gbrbm_mse_metrics['f1']:.4f}"
        )
        print(
            f"PCA Recon Error   : ROC-AUC={pca_metrics['roc_auc']:.4f} | "
            f"PR-AUC={pca_metrics['pr_auc']:.4f} | F1={pca_metrics['f1']:.4f} "
            f"(components={pca.n_components_})"
        )
        print(f"Training time     : {train_time_s:.2f}s on {results['device_name']}")
        print(f"Saved             : {metrics_path.name}, {plot_path.name}")

    return results


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Rotating-machinery vibration fault detection with GBRBM free energy."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--epochs", type=int, default=80, help="Training epochs (default: 80).")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size (default: 64).")
    parser.add_argument("--lr", type=float, default=5e-3, help="Adam learning rate (default: 0.005).")
    parser.add_argument("--hidden", type=int, default=48, help="Bernoulli hidden units (default: 48).")
    parser.add_argument("--cd-k", type=int, default=3, help="Gibbs steps for CD-k (default: 3).")
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4, help="L2 penalty on weights (default: 1e-4)."
    )
    parser.add_argument(
        "--n-bins", type=int, default=DEFAULT_N_BINS, help="Spectral frequency bins (default: 64)."
    )
    parser.add_argument(
        "--pca-variance",
        type=float,
        default=0.95,
        help="Explained variance ratio for PCA baseline (default: 0.95).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Execution device (default: auto).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast smoke-test configuration (smaller dataset, <=15 epochs).",
    )
    parser.add_argument(
        "--use-kaiwu-sa",
        action="store_true",
        help="Optionally verify Ising conversion and Kaiwu SA sampling after training.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory for metrics.json and 300 DPI summary figure (default: output).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    run_experiment(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_hidden=args.hidden,
        cd_k=args.cd_k,
        weight_decay=args.weight_decay,
        n_bins=args.n_bins,
        pca_variance=args.pca_variance,
        device_arg=args.device,
        quick=args.quick,
        use_kaiwu_sa=args.use_kaiwu_sa,
        output_dir=args.output_dir,
        verbose=True,
    )


if __name__ == "__main__":
    main()

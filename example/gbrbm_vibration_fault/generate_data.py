# -*- coding: utf-8 -*-
"""Deterministic synthetic rotating-machinery vibration dataset generator.

Models healthy shaft-harmonic vibration across two operating load regimes
(low load and high load) versus rolling-element bearing outer-race faults
characterized by periodic exponentially decaying structural-resonance impulses
(McFadden & Smith, 1984) modulated by shaft/slip jitter.

Data leakage prevention:
    1. Samples are split into ``train`` (healthy only), ``val`` (healthy + fault),
       and ``test`` (healthy + fault) **before** any feature scaling.
    2. ``StandardScaler`` is fitted strictly on the healthy ``train`` split and
       applied unchanged to ``val`` and ``test``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import welch
from sklearn.preprocessing import StandardScaler


# Physical acquisition parameters (inspired by standard bearing test rigs)
SAMPLE_RATE_HZ = 12000.0
SIGNAL_DURATION_S = 0.256  # 3072 samples -> sharp low-freq & resonance resolution
N_SAMPLES_PER_SIGNAL = int(SAMPLE_RATE_HZ * SIGNAL_DURATION_S)
WELCH_NPERSEG = 512
WELCH_NOVERLAP = 256
FREQ_MIN_HZ = 40.0
FREQ_MAX_HZ = 5800.0
BASE_SHAFT_FREQ_HZ = 30.0  # 1800 RPM
BPFO_RATIO = 3.5848  # Representative 6205 deep-groove ball bearing (9 balls)
DEFAULT_N_BINS = 64


@dataclass
class VibrationDataset:
    """Container for split spectral features and plotting metadata.

    Attributes:
        x_train: Standardized healthy-only training spectra, shape ``(N_tr, D)``.
        x_val: Standardized validation spectra, shape ``(N_val, D)``.
        y_val: Validation binary labels (0 = healthy, 1 = fault).
        severity_val: Validation severity tags (``"healthy"``, ``"incipient"``,
            or ``"developed"``).
        x_test: Standardized held-out test spectra, shape ``(N_te, D)``.
        y_test: Test binary labels (0 = healthy, 1 = fault).
        severity_test: Test severity tags.
        freq_bins_hz: Center frequency of each spectral band, shape ``(D,)``.
        raw_train_mean: Unscaled mean log-power spectrum on healthy train split.
        scaler_mean: Fitted ``StandardScaler`` mean (healthy train only).
        scaler_scale: Fitted ``StandardScaler`` scale (healthy train only).
        sample_psd_freqs: Full Welch PSD frequency grid for plotting.
        sample_psd_healthy: Representative healthy log-power spectra (unscaled).
        sample_psd_incipient: Representative incipient-fault spectra (unscaled).
        sample_psd_developed: Representative developed-fault spectra (unscaled).
        sample_time_s: Time vector for representative raw waveforms.
        sample_wave_healthy: One representative healthy time-domain waveform.
        sample_wave_fault: One representative faulty time-domain waveform.
        metadata: Serializable dataset configuration dictionary.
    """

    x_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    severity_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    severity_test: np.ndarray
    freq_bins_hz: np.ndarray
    raw_train_mean: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    sample_psd_freqs: np.ndarray
    sample_psd_healthy: np.ndarray
    sample_psd_incipient: np.ndarray
    sample_psd_developed: np.ndarray
    sample_time_s: np.ndarray
    sample_wave_healthy: np.ndarray
    sample_wave_fault: np.ndarray
    metadata: dict[str, Any]


def _simulate_bearing_signal(
    rng: np.random.Generator,
    fault_severity: str,
    fs: float = SAMPLE_RATE_HZ,
    n_samples: int = N_SAMPLES_PER_SIGNAL,
) -> tuple[np.ndarray, float]:
    """Synthesize a single vibration recording in the time domain.

    Healthy signals come from a bimodal operating-load distribution:
    - Low-load regime (50%): weaker shaft harmonics, lower resonance excitation.
    - High-load regime (50%): stronger shaft harmonics, higher resonance floor.

    Outer-race faults add a quasi-periodic train of exponentially decaying
    impulses at the bearing ball-pass frequency (BPFO) exciting a structural
    resonance around 2.8–3.5 kHz, plus slight rolling-element slip jitter.

    Args:
        rng: NumPy random generator for full determinism.
        fault_severity: One of ``"healthy"``, ``"incipient"``, ``"developed"``.
        fs: Sampling frequency in Hz.
        n_samples: Number of time-domain samples.

    Returns:
        Tuple of ``(signal, shaft_freq_hz)``.
    """
    t = np.arange(n_samples, dtype=np.float64) / fs
    duration = n_samples / fs

    # Two distinct healthy operating load regimes (bimodal continuous manifold)
    high_load = bool(rng.random() < 0.5)
    if high_load:
        shaft_freq = BASE_SHAFT_FREQ_HZ * rng.uniform(1.06, 1.12)
        harmonic_scale = rng.uniform(1.15, 1.45)
        ambient_sigma = rng.uniform(0.42, 0.54)
        ambient_res_amp = rng.uniform(0.18, 0.30)
        ambient_res_freq = rng.uniform(1550.0, 1850.0)
    else:
        shaft_freq = BASE_SHAFT_FREQ_HZ * rng.uniform(0.88, 0.94)
        harmonic_scale = rng.uniform(0.55, 0.80)
        ambient_sigma = rng.uniform(0.24, 0.34)
        ambient_res_amp = rng.uniform(0.08, 0.16)
        ambient_res_freq = rng.uniform(1250.0, 1500.0)

    # Shaft rotational fundamental and harmonics (1x - 4x)
    harmonic_weights = np.array([1.0, 0.45, 0.25, 0.12]) * harmonic_scale
    signal = np.zeros(n_samples, dtype=np.float64)
    for order, amp in enumerate(harmonic_weights, start=1):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        signal += amp * np.sin(2.0 * np.pi * order * shaft_freq * t + phase)

    # Ambient structural mode (present in healthy bearings under load)
    mode_bw = rng.uniform(90.0, 140.0)
    raw_noise = rng.normal(0.0, 1.0, size=n_samples)
    freqs_rfft = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    band_gain = np.exp(-0.5 * ((freqs_rfft - ambient_res_freq) / mode_bw) ** 2)
    ambient_mode = np.fft.irfft(np.fft.rfft(raw_noise) * band_gain, n=n_samples)
    ambient_mode = ambient_mode / (np.std(ambient_mode) + 1e-12) * ambient_res_amp
    signal += ambient_mode

    # Broadband measurement noise
    signal += rng.normal(0.0, ambient_sigma, size=n_samples)

    if fault_severity == "healthy":
        return signal.astype(np.float32), float(shaft_freq)

    # Outer-race fault: periodic decaying impulse train at BPFO with slip jitter
    bpfo = BPFO_RATIO * shaft_freq
    period = 1.0 / bpfo
    if fault_severity == "incipient":
        impulse_amp = rng.uniform(0.45, 0.85)
        res_freq = rng.uniform(2950.0, 3450.0)
        damping = rng.uniform(950.0, 1450.0)
        # Subtle sideband modulation from load-zone passage
        mod_depth = rng.uniform(0.10, 0.22)
    elif fault_severity == "developed":
        impulse_amp = rng.uniform(1.05, 1.85)
        res_freq = rng.uniform(2800.0, 3600.0)
        damping = rng.uniform(750.0, 1250.0)
        mod_depth = rng.uniform(0.18, 0.35)
    else:
        raise ValueError(f"Unknown fault_severity: {fault_severity!r}")

    t_first = rng.uniform(0.0, period)
    n_impulses = int(np.ceil((duration - t_first) / period)) + 1
    impulse_len = min(int(0.008 * fs), n_samples)
    t_local = np.arange(impulse_len, dtype=np.float64) / fs
    kernel = np.exp(-damping * t_local) * np.sin(2.0 * np.pi * res_freq * t_local)

    mod_phase = rng.uniform(0.0, 2.0 * np.pi)
    for k in range(n_impulses):
        slip_jitter = rng.normal(0.0, 0.02 * period)
        t_hit = t_first + k * period + slip_jitter
        idx = int(round(t_hit * fs))
        if 0 <= idx < n_samples:
            end_idx = min(idx + impulse_len, n_samples)
            seg_len = end_idx - idx
            amp_mod = 1.0 + mod_depth * np.sin(
                2.0 * np.pi * shaft_freq * t_hit + mod_phase
            )
            jitter_amp = rng.uniform(0.85, 1.15)
            signal[idx:end_idx] += impulse_amp * amp_mod * jitter_amp * kernel[:seg_len]

    return signal.astype(np.float32), float(shaft_freq)


def _extract_binned_log_psd(
    signal: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
    fs: float = SAMPLE_RATE_HZ,
    f_min: float = FREQ_MIN_HZ,
    f_max: float = FREQ_MAX_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Welch log-power spectrum and average-pool into ``n_bins`` bands.

    Args:
        signal: 1D vibration waveform.
        n_bins: Number of output spectral bins.
        fs: Sampling rate in Hz.
        f_min: Lower bound of diagnostic band in Hz.
        f_max: Upper bound of diagnostic band in Hz.

    Returns:
        Tuple of ``(binned_log_psd, bin_centers_hz, full_freqs_hz, full_log_psd)``.
    """
    freqs, psd = welch(
        signal,
        fs=fs,
        window="hann",
        nperseg=WELCH_NPERSEG,
        noverlap=WELCH_NOVERLAP,
    )
    log_psd = np.log10(psd + 1e-12)

    band_mask = (freqs >= f_min) & (freqs <= f_max)
    band_freqs = freqs[band_mask]
    band_log_psd = log_psd[band_mask]

    edges = np.linspace(f_min, f_max, n_bins + 1)
    binned = np.empty(n_bins, dtype=np.float32)
    centers = 0.5 * (edges[:-1] + edges[1:])
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            in_bin = (band_freqs >= lo) & (band_freqs < hi)
        else:
            in_bin = (band_freqs >= lo) & (band_freqs <= hi)
        if np.any(in_bin):
            binned[i] = float(np.mean(band_log_psd[in_bin]))
        else:
            binned[i] = float(np.interp(centers[i], band_freqs, band_log_psd))

    return binned, centers.astype(np.float32), freqs[band_mask], band_log_psd


def _generate_split(
    rng: np.random.Generator,
    n_healthy: int,
    n_incipient: int,
    n_developed: int,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Generate raw (unscaled) features and labels for a single dataset split."""
    specs: list[np.ndarray] = []
    labels: list[int] = []
    severities: list[str] = []
    psd_healthy: list[np.ndarray] = []
    psd_incipient: list[np.ndarray] = []
    psd_developed: list[np.ndarray] = []
    bin_centers = np.empty(n_bins, dtype=np.float32)

    plan = [
        ("healthy", 0, n_healthy),
        ("incipient", 1, n_incipient),
        ("developed", 1, n_developed),
    ]
    for sev, label, count in plan:
        for _ in range(count):
            wave, _ = _simulate_bearing_signal(rng, fault_severity=sev)
            binned, bin_centers, _, full_log_psd = _extract_binned_log_psd(
                wave, n_bins=n_bins
            )
            specs.append(binned)
            labels.append(label)
            severities.append(sev)
            if sev == "healthy":
                psd_healthy.append(full_log_psd)
            elif sev == "incipient":
                psd_incipient.append(full_log_psd)
            else:
                psd_developed.append(full_log_psd)

    x_raw = np.stack(specs, axis=0).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    sev_arr = np.array(severities)
    perm = rng.permutation(len(y))
    return (
        x_raw[perm],
        y[perm],
        sev_arr[perm],
        bin_centers,
        psd_healthy,
        psd_incipient,
        psd_developed,
    )


def build_vibration_dataset(
    seed: int = 42,
    n_train_healthy: int = 800,
    n_val_healthy: int = 160,
    n_val_incipient: int = 80,
    n_val_developed: int = 80,
    n_test_healthy: int = 250,
    n_test_incipient: int = 125,
    n_test_developed: int = 125,
    n_bins: int = DEFAULT_N_BINS,
) -> VibrationDataset:
    """Create a deterministic, leak-free train/val/test vibration dataset.

    Args:
        seed: Random seed controlling waveform synthesis and shuffling.
        n_train_healthy: Number of healthy training windows (fault-free).
        n_val_healthy: Number of healthy validation windows.
        n_val_incipient: Number of incipient outer-race fault validation windows.
        n_val_developed: Number of developed outer-race fault validation windows.
        n_test_healthy: Number of healthy test windows.
        n_test_incipient: Number of incipient outer-race fault test windows.
        n_test_developed: Number of developed outer-race fault test windows.
        n_bins: Number of averaged Welch log-power frequency bands.

    Returns:
        ``VibrationDataset`` with scaler fitted exclusively on ``x_train``.
    """
    rng = np.random.default_rng(seed)

    # 1. Split FIRST: independently synthesize disjoint train / val / test sets
    x_train_raw, _, _, bin_centers, _, _, _ = _generate_split(
        rng,
        n_healthy=n_train_healthy,
        n_incipient=0,
        n_developed=0,
        n_bins=n_bins,
    )
    x_val_raw, y_val, sev_val, _, _, _, _ = _generate_split(
        rng,
        n_healthy=n_val_healthy,
        n_incipient=n_val_incipient,
        n_developed=n_val_developed,
        n_bins=n_bins,
    )
    (
        x_test_raw,
        y_test,
        sev_test,
        _,
        psd_healthy,
        psd_incipient,
        psd_developed,
    ) = _generate_split(
        rng,
        n_healthy=n_test_healthy,
        n_incipient=n_test_incipient,
        n_developed=n_test_developed,
        n_bins=n_bins,
    )

    # 2. Fit scaler STRICTLY on healthy training split (zero data leakage)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw).astype(np.float32)
    x_val = scaler.transform(x_val_raw).astype(np.float32)
    x_test = scaler.transform(x_test_raw).astype(np.float32)

    # 3. Representative raw waveforms & full-resolution frequency grid for plots
    wave_rng = np.random.default_rng(seed + 1000)
    wave_healthy, _ = _simulate_bearing_signal(wave_rng, fault_severity="healthy")
    wave_fault, _ = _simulate_bearing_signal(wave_rng, fault_severity="developed")
    _, _, sample_psd_freqs, _ = _extract_binned_log_psd(wave_healthy, n_bins=n_bins)
    sample_time_s = np.arange(len(wave_healthy), dtype=np.float32) / SAMPLE_RATE_HZ

    metadata: dict[str, Any] = {
        "seed": seed,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "signal_duration_s": SIGNAL_DURATION_S,
        "n_samples_per_signal": N_SAMPLES_PER_SIGNAL,
        "welch_nperseg": WELCH_NPERSEG,
        "freq_band_hz": [FREQ_MIN_HZ, FREQ_MAX_HZ],
        "n_bins": n_bins,
        "base_shaft_freq_hz": BASE_SHAFT_FREQ_HZ,
        "bpfo_ratio": BPFO_RATIO,
        "split_counts": {
            "train_healthy": n_train_healthy,
            "val_healthy": n_val_healthy,
            "val_incipient": n_val_incipient,
            "val_developed": n_val_developed,
            "test_healthy": n_test_healthy,
            "test_incipient": n_test_incipient,
            "test_developed": n_test_developed,
        },
        "scaler_fit_split": "train_healthy_only",
    }

    return VibrationDataset(
        x_train=x_train,
        x_val=x_val,
        y_val=y_val,
        severity_val=sev_val,
        x_test=x_test,
        y_test=y_test,
        severity_test=sev_test,
        freq_bins_hz=bin_centers,
        raw_train_mean=x_train_raw.mean(axis=0).astype(np.float32),
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        sample_psd_freqs=sample_psd_freqs.astype(np.float32),
        sample_psd_healthy=np.stack(psd_healthy, axis=0).astype(np.float32),
        sample_psd_incipient=np.stack(psd_incipient, axis=0).astype(np.float32),
        sample_psd_developed=np.stack(psd_developed, axis=0).astype(np.float32),
        sample_time_s=sample_time_s,
        sample_wave_healthy=wave_healthy,
        sample_wave_fault=wave_fault,
        metadata=metadata,
    )


if __name__ == "__main__":
    ds = build_vibration_dataset(seed=42)
    print(
        f"Generated dataset: train={ds.x_train.shape}, "
        f"val={ds.x_val.shape} (faults={int(ds.y_val.sum())}), "
        f"test={ds.x_test.shape} (faults={int(ds.y_test.sum())})"
    )
    print(
        f"Frequency band: {ds.freq_bins_hz[0]:.1f} - {ds.freq_bins_hz[-1]:.1f} Hz "
        f"({len(ds.freq_bins_hz)} bins)"
    )

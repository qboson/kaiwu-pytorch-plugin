# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Dataset loading, leak-free splitting, and synthetic CPI generator."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch


@dataclass
class CPIDatasetBundle:
    """Container holding compound/protein features, graphs, and pair labels."""

    name: str
    fingerprints: np.ndarray  # (N, fp_dim) float32
    protein_features: np.ndarray  # (N, prot_feat_dim) float32
    labels: np.ndarray  # (N,) int64
    compound_ids: np.ndarray  # (N,) int64
    protein_ids: np.ndarray  # (N,) int64
    atoms: list[np.ndarray] | None = None
    adjacencies: list[np.ndarray] | None = None
    aminos: list[np.ndarray] | None = None
    num_atoms: int = 0
    num_aminos: int = 0


def _decode_fingerprints(raw_fps: np.ndarray) -> np.ndarray:
    """Convert string or numeric Morgan fingerprint arrays into float32 matrices."""
    num_samples = len(raw_fps)
    first = raw_fps[0]
    if isinstance(first, (str, np.str_, bytes)):
        fp_dim = len(first)
        out = np.zeros((num_samples, fp_dim), dtype=np.float32)
        for idx, bits in enumerate(raw_fps):
            raw_bytes = bits if isinstance(bits, bytes) else str(bits).encode("ascii")
            out[idx] = np.frombuffer(raw_bytes, dtype=np.uint8) - ord("0")
        return out
    return np.asarray(raw_fps, dtype=np.float32)


def _hash_protein_ngrams(
    raw_proteins: np.ndarray,
    feature_dim: int = 512,
) -> np.ndarray:
    """Build L2-normalized hashed bag-of-3-grams vectors from protein token arrays."""
    num_samples = len(raw_proteins)
    out = np.zeros((num_samples, feature_dim), dtype=np.float32)
    for idx, seq in enumerate(raw_proteins):
        arr = np.asarray(seq, dtype=np.int64)
        if arr.size == 0:
            continue
        np.add.at(out[idx], arr % feature_dim, 1.0)
        norm = float(np.linalg.norm(out[idx]))
        if norm > 0.0:
            out[idx] /= norm
    return out


def load_bivae_cpi_dataset(
    data_dir: str | Path,
    dataset_name: str = "human",
    *,
    protein_feature_dim: int = 512,
    include_graphs: bool = False,
    max_protein_len: int = 600,
) -> CPIDatasetBundle:
    """Load a precomputed BiVAE-CPI dataset directory (Human or C. elegans).

    Expects the directory structure from ``YuBinLab-QUST/BiVAE-CPI``:
    ``<data_dir>/dataset/<dataset_name>/origin/`` (or direct path containing
    ``fingerprint.npy``, ``proteins.npy``, ``interactions.npy``, etc.).
    """
    base = Path(data_dir)
    candidates = [
        base / "dataset" / dataset_name / "origin",
        base / dataset_name / "origin",
        base / "origin",
        base,
    ]
    resolved = None
    for cand in candidates:
        if (cand / "interactions.npy").exists():
            resolved = cand
            break
    if resolved is None:
        raise FileNotFoundError(
            f"Could not find BiVAE-CPI files (interactions.npy) under {base}. "
            "Clone https://github.com/YuBinLab-QUST/BiVAE-CPI and pass its path via --data-dir."
        )

    labels = (
        np.load(resolved / "interactions.npy", allow_pickle=True)
        .reshape(-1)
        .astype(np.int64)
    )
    raw_fps = np.load(resolved / "fingerprint.npy", allow_pickle=True)
    raw_prots = np.load(resolved / "proteins.npy", allow_pickle=True)

    with open(resolved / "compound_dict", "rb") as handle:
        compound_dict = pickle.load(handle)
    with open(resolved / "protein_dict", "rb") as handle:
        protein_dict = pickle.load(handle)

    compound_ids = np.array([int(compound_dict[i]) for i in range(len(labels))], dtype=np.int64)
    protein_ids = np.array([int(protein_dict[i]) for i in range(len(labels))], dtype=np.int64)

    fingerprints = _decode_fingerprints(raw_fps)
    protein_features = _hash_protein_ngrams(raw_prots, feature_dim=protein_feature_dim)

    atoms_list = None
    adj_list = None
    aminos_list = None
    num_atoms = 0
    num_aminos = 0

    if include_graphs:
        raw_atoms = np.load(resolved / "compounds.npy", allow_pickle=True)
        raw_adj = np.load(resolved / "adjacencies.npy", allow_pickle=True)
        with open(resolved / "atom_dict", "rb") as handle:
            num_atoms = len(pickle.load(handle))
        with open(resolved / "amino_dict", "rb") as handle:
            num_aminos = len(pickle.load(handle))
        # Reserve index 0 for padding by shifting token ids by +1.
        atoms_list = [np.asarray(a, dtype=np.int64) + 1 for a in raw_atoms]
        adj_list = [np.asarray(adj, dtype=np.float32) for adj in raw_adj]
        aminos_list = [
            np.asarray(seq[:max_protein_len], dtype=np.int64) + 1 for seq in raw_prots
        ]

    return CPIDatasetBundle(
        name=dataset_name,
        fingerprints=fingerprints,
        protein_features=protein_features,
        labels=labels,
        compound_ids=compound_ids,
        protein_ids=protein_ids,
        atoms=atoms_list,
        adjacencies=adj_list,
        aminos=aminos_list,
        num_atoms=num_atoms,
        num_aminos=num_aminos,
    )


def generate_synthetic_cpi_dataset(
    num_compounds: int = 80,
    num_proteins: int = 64,
    num_pairs: int = 400,
    fingerprint_dim: int = 64,
    protein_feature_dim: int = 48,
    seed: int = 42,
) -> CPIDatasetBundle:
    """Generate a deterministic multimodal CPI dataset with coupled motif interactions.

    Used for offline smoke tests and CI verification without external downloads.
    """
    rng = np.random.default_rng(seed)
    num_motifs = 6

    # Generate correlated binary motif profiles so coupled priors are meaningful.
    comp_motifs = (rng.random((num_compounds, num_motifs)) < 0.45).astype(np.float32)
    comp_motifs[:, 1] = np.where(
        rng.random(num_compounds) < 0.75, comp_motifs[:, 0], comp_motifs[:, 1]
    )
    prot_motifs = (rng.random((num_proteins, num_motifs)) < 0.45).astype(np.float32)
    prot_motifs[:, 1] = np.where(
        rng.random(num_proteins) < 0.75, prot_motifs[:, 0], prot_motifs[:, 1]
    )

    comp_proj = rng.normal(0.0, 1.0, size=(num_motifs, fingerprint_dim))
    prot_proj = rng.normal(0.0, 1.0, size=(num_motifs, protein_feature_dim))
    comp_fp_table = (
        comp_motifs @ comp_proj + rng.normal(0.0, 0.35, size=(num_compounds, fingerprint_dim)) > 0.0
    ).astype(np.float32)
    prot_feat_table = np.maximum(
        0.0,
        prot_motifs @ prot_proj + rng.normal(0.0, 0.35, size=(num_proteins, protein_feature_dim)),
    ).astype(np.float32)
    prot_norms = np.linalg.norm(prot_feat_table, axis=1, keepdims=True)
    prot_feat_table = np.divide(
        prot_feat_table, np.where(prot_norms > 0.0, prot_norms, 1.0)
    )

    pair_set: set[tuple[int, int]] = set()
    c_ids_list: list[int] = []
    p_ids_list: list[int] = []
    scores_list: list[float] = []
    while len(c_ids_list) < num_pairs:
        c_idx = int(rng.integers(0, num_compounds))
        p_idx = int(rng.integers(0, num_proteins))
        if (c_idx, p_idx) in pair_set:
            continue
        pair_set.add((c_idx, p_idx))
        c_ids_list.append(c_idx)
        p_ids_list.append(p_idx)
        affinity = float(
            np.dot(2.0 * comp_motifs[c_idx] - 1.0, 2.0 * prot_motifs[p_idx] - 1.0)
            + rng.normal(0.0, 0.5)
        )
        scores_list.append(affinity)

    threshold = float(np.median(scores_list))
    labels = (np.asarray(scores_list) >= threshold).astype(np.int64)
    compound_ids = np.asarray(c_ids_list, dtype=np.int64)
    protein_ids = np.asarray(p_ids_list, dtype=np.int64)

    # Small synthetic molecular graphs & protein token sequences for end-to-end tests.
    num_atoms = 16
    num_aminos = 24
    atoms_table = [
        rng.integers(1, num_atoms + 1, size=int(rng.integers(4, 10)), dtype=np.int64)
        for _ in range(num_compounds)
    ]
    adj_table = []
    for atom_arr in atoms_table:
        n_nodes = len(atom_arr)
        adj = np.eye(n_nodes, dtype=np.float32)
        for idx in range(n_nodes - 1):
            adj[idx, idx + 1] = 1.0
            adj[idx + 1, idx] = 1.0
        adj_table.append(adj)
    aminos_table = [
        rng.integers(1, num_aminos + 1, size=int(rng.integers(10, 24)), dtype=np.int64)
        for _ in range(num_proteins)
    ]

    return CPIDatasetBundle(
        name="synthetic",
        fingerprints=comp_fp_table[compound_ids],
        protein_features=prot_feat_table[protein_ids],
        labels=labels,
        compound_ids=compound_ids,
        protein_ids=protein_ids,
        atoms=[atoms_table[c] for c in compound_ids],
        adjacencies=[adj_table[c] for c in compound_ids],
        aminos=[aminos_table[p] for p in protein_ids],
        num_atoms=num_atoms,
        num_aminos=num_aminos,
    )


def split_cpi_indices(
    bundle: CPIDatasetBundle,
    split_mode: str = "random_pair",
    *,
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly disjoint ``(train_idx, val_idx, test_idx)`` arrays.

    Args:
        bundle: Loaded CPI dataset.
        split_mode: ``"random_pair"`` (stratified pair split matching the paper
            without matrix leakage) or ``"cold_compound"`` (compounds in test do
            not appear in train/val).
        test_ratio: Fraction held out for test.
        val_ratio: Fraction of the full dataset reserved for validation.
        seed: Random seed.
    """
    num_samples = len(bundle.labels)
    if split_mode == "random_pair":
        outer = StratifiedShuffleSplit(
            n_splits=1, test_size=test_ratio, random_state=seed
        )
        train_val_idx, test_idx = next(outer.split(np.zeros(num_samples), bundle.labels))
    elif split_mode == "cold_compound":
        rng = np.random.default_rng(seed)
        unique_compounds = np.unique(bundle.compound_ids)
        rng.shuffle(unique_compounds)
        num_test_compounds = max(1, int(round(test_ratio * len(unique_compounds))))
        test_compounds = set(unique_compounds[:num_test_compounds].tolist())
        test_idx = np.array(
            [i for i, cid in enumerate(bundle.compound_ids) if cid in test_compounds],
            dtype=np.int64,
        )
        train_val_idx = np.array(
            [i for i, cid in enumerate(bundle.compound_ids) if cid not in test_compounds],
            dtype=np.int64,
        )
    else:
        raise ValueError(
            f"Unsupported split_mode {split_mode!r}; expected 'random_pair' or 'cold_compound'."
        )

    rel_val = val_ratio / max(1e-6, 1.0 - test_ratio)
    inner = StratifiedShuffleSplit(
        n_splits=1, test_size=rel_val, random_state=seed + 1000
    )
    tr_sub, va_sub = next(
        inner.split(np.zeros(len(train_val_idx)), bundle.labels[train_val_idx])
    )
    return train_val_idx[tr_sub], train_val_idx[va_sub], test_idx


def collate_graph_batch(
    bundle: CPIDatasetBundle,
    indices: np.ndarray,
    compound_latents: torch.Tensor,
    protein_latents: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Pad variable-length molecular graphs and protein sequences into tensors."""
    if bundle.atoms is None or bundle.adjacencies is None or bundle.aminos is None:
        raise RuntimeError("Graph/sequence arrays were not loaded in CPIDatasetBundle.")

    batch_size = len(indices)
    max_atoms = max(len(bundle.atoms[i]) for i in indices)
    max_aminos = max(len(bundle.aminos[i]) for i in indices)

    atoms = torch.zeros((batch_size, max_atoms), dtype=torch.long)
    adjacencies = torch.zeros((batch_size, max_atoms, max_atoms), dtype=torch.float32)
    atom_mask = torch.zeros((batch_size, max_atoms), dtype=torch.bool)
    aminos = torch.zeros((batch_size, max_aminos), dtype=torch.long)
    amino_mask = torch.zeros((batch_size, max_aminos), dtype=torch.bool)

    for row, idx in enumerate(indices):
        a_arr = bundle.atoms[idx]
        n_a = len(a_arr)
        atoms[row, :n_a] = torch.from_numpy(a_arr)
        adjacencies[row, :n_a, :n_a] = torch.from_numpy(bundle.adjacencies[idx])
        atom_mask[row, :n_a] = True

        p_arr = bundle.aminos[idx]
        n_p = len(p_arr)
        aminos[row, :n_p] = torch.from_numpy(p_arr)
        amino_mask[row, :n_p] = True

    idx_t = torch.as_tensor(indices, dtype=torch.long)
    return {
        "atoms": atoms.to(device),
        "adjacencies": adjacencies.to(device),
        "atom_mask": atom_mask.to(device),
        "aminos": aminos.to(device),
        "amino_mask": amino_mask.to(device),
        "fingerprints": torch.from_numpy(bundle.fingerprints[indices]).to(device),
        "compound_latent": compound_latents[idx_t].to(device),
        "protein_latent": protein_latents[idx_t].to(device),
        "labels": torch.from_numpy(bundle.labels[indices]).to(device),
    }


def build_training_interaction_matrix(
    bundle: CPIDatasetBundle,
    train_indices: np.ndarray,
) -> np.ndarray:
    """Build a strictly leak-free interaction matrix from training positives only."""
    num_compounds = int(bundle.compound_ids.max()) + 1
    num_proteins = int(bundle.protein_ids.max()) + 1
    matrix = np.zeros((num_compounds, num_proteins), dtype=np.float32)
    for idx in train_indices:
        if bundle.labels[idx] == 1:
            matrix[bundle.compound_ids[idx], bundle.protein_ids[idx]] = 1.0
    return matrix

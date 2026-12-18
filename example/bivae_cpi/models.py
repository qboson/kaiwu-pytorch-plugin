# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Bilateral VAE, Bilateral QBM-VAE (KPP), and end-to-end CPI models.

Implements the BiVAE-CPI comparison requested in Issue #69:
- ``BilateralGaussianVAE``: Bilateral variational autoencoder with independent
  isotropic Gaussian priors (baseline matching BiVAE-CPI).
- ``BilateralQBMVAE``: Bilateral Quantum Boltzmann Machine VAE built directly on
  ``kaiwu.torch_plugin.BoltzmannMachine`` (or ``RestrictedBoltzmannMachine``)
  priors and ``kaiwu.torch_plugin.qvae_dist_util.MixtureGeneric`` implicit
  reparameterization. Setting ``coupled=False`` provides an uncoupled Bernoulli
  ablation that isolates the gain from pairwise Boltzmann couplings.
- ``PurePyTorchGIN``, ``GatedProteinCNN``, and ``BilateralCPIClassifier``:
  Pure-PyTorch (DGL-free) end-to-end multimodal CPI architecture fusing atom
  graphs, protein 3-gram sequences, Morgan fingerprints, and bilateral latent
  representations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.qvae_dist_util import MixtureGeneric


@dataclass(frozen=True)
class BilateralModelConfig:
    """Shared capacity configuration for apples-to-apples BiVAE vs BiQBMVAE runs."""

    compound_input_dim: int = 1024
    protein_input_dim: int = 512
    hidden_dim: int = 128
    latent_dim: int = 24
    dropout: float = 0.15
    dist_beta: float = 2.0
    prior_type: str = "bm"  # "bm" (fully coupled) or "rbm"
    coupled: bool = True
    bm_weight_decay: float = 1e-3
    bm_clip_bound: float = 1.5


def _build_encoder(
    input_dim: int,
    hidden_dim: int,
    dropout: float,
) -> nn.Sequential:
    """Construct the shared MLP trunk used by both BiVAE and BiQBMVAE."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
    )


class BilateralGaussianVAE(nn.Module):
    """Bilateral VAE baseline with factorized isotropic Gaussian priors.

    Both compound and protein encoders output mean and log-variance parameters
    regularized toward ``N(0, I)``. Pair interaction logits are computed from
    the scaled inner product of the compound and protein latent representations
    jointly with modality reconstruction decoders.
    """

    def __init__(self, config: BilateralModelConfig) -> None:
        super().__init__()
        self.config = config
        self.latent_dim = int(config.latent_dim)

        self.compound_trunk = _build_encoder(
            config.compound_input_dim, config.hidden_dim, config.dropout
        )
        self.compound_mu = nn.Linear(config.hidden_dim, self.latent_dim)
        self.compound_logvar = nn.Linear(config.hidden_dim, self.latent_dim)

        self.protein_trunk = _build_encoder(
            config.protein_input_dim, config.hidden_dim, config.dropout
        )
        self.protein_mu = nn.Linear(config.hidden_dim, self.latent_dim)
        self.protein_logvar = nn.Linear(config.hidden_dim, self.latent_dim)

        self.compound_decoder = nn.Linear(self.latent_dim, config.compound_input_dim)
        self.protein_decoder = nn.Linear(self.latent_dim, config.protein_input_dim)
        self.interaction_scale = nn.Parameter(torch.tensor(2.0))
        self.interaction_bias = nn.Parameter(torch.zeros(1))

    def encode_compound(
        self, compound_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Gaussian posterior ``(mu, logvar)`` for compounds."""
        hidden = self.compound_trunk(compound_features)
        return (
            self.compound_mu(hidden),
            self.compound_logvar(hidden).clamp(-6.0, 4.0),
        )

    def encode_protein(
        self, protein_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Gaussian posterior ``(mu, logvar)`` for proteins."""
        hidden = self.protein_trunk(protein_features)
        return (
            self.protein_mu(hidden),
            self.protein_logvar(hidden).clamp(-6.0, 4.0),
        )

    def encode_representations(
        self,
        compound_features: torch.Tensor,
        protein_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic latent representations for downstream fusion."""
        mu_c, _ = self.encode_compound(compound_features)
        mu_p, _ = self.encode_protein(protein_features)
        return mu_c, mu_p

    def forward(
        self,
        compound_features: torch.Tensor,
        protein_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute bilateral CPI logits, KL divergence, and reconstruction loss."""
        mu_c, logvar_c = self.encode_compound(compound_features)
        mu_p, logvar_p = self.encode_protein(protein_features)

        if self.training:
            z_c = mu_c + torch.randn_like(mu_c) * torch.exp(0.5 * logvar_c)
            z_p = mu_p + torch.randn_like(mu_p) * torch.exp(0.5 * logvar_p)
        else:
            z_c, z_p = mu_c, mu_p

        logits = (
            (z_c * z_p).sum(dim=-1)
            * (self.interaction_scale / math.sqrt(self.latent_dim))
            + self.interaction_bias
        )
        kl_c = -0.5 * (
            1.0 + logvar_c - mu_c.pow(2) - logvar_c.exp()
        ).sum(dim=-1).mean()
        kl_p = -0.5 * (
            1.0 + logvar_p - mu_p.pow(2) - logvar_p.exp()
        ).sum(dim=-1).mean()
        recon_loss = F.mse_loss(
            self.compound_decoder(z_c), compound_features
        ) + F.mse_loss(self.protein_decoder(z_p), protein_features)

        return {
            "logits": logits,
            "kl_loss": kl_c + kl_p,
            "recon_loss": recon_loss,
            "compound_latent": z_c,
            "protein_latent": z_p,
        }


class BilateralQBMVAE(nn.Module):
    """Bilateral QBM-VAE with coupled Kaiwu Boltzmann Machine latent priors.

    Replaces the independent Gaussian priors of ``BilateralGaussianVAE`` with
    two KPP Boltzmann Machine priors (``compound_bm`` and ``protein_bm``) and
    DVAE# continuous-binary reparameterization (``MixtureGeneric``).

    Training alternates between:
    1. Updating encoder/decoder parameters using supervised CPI loss + modality
       reconstruction + the QVAE KL gradient surrogate against the BM energy.
    2. Updating ``compound_bm`` and ``protein_bm`` parameters via contrastive
       divergence ``bm.objective(sigmoid(q.detach()), bm.sample(sampler))``.
    """

    def __init__(
        self,
        config: BilateralModelConfig,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.latent_dim = int(config.latent_dim)
        self.dist_beta = float(config.dist_beta)
        bm_device = torch.device("cpu") if device is None else torch.device(device)

        self.compound_trunk = _build_encoder(
            config.compound_input_dim, config.hidden_dim, config.dropout
        )
        self.compound_logits = nn.Linear(config.hidden_dim, self.latent_dim)

        self.protein_trunk = _build_encoder(
            config.protein_input_dim, config.hidden_dim, config.dropout
        )
        self.protein_logits = nn.Linear(config.hidden_dim, self.latent_dim)

        self.compound_bm = self._make_bm(config.prior_type, self.latent_dim, bm_device)
        self.protein_bm = self._make_bm(config.prior_type, self.latent_dim, bm_device)

        if not config.coupled:
            for bm in (self.compound_bm, self.protein_bm):
                with torch.no_grad():
                    bm.quadratic_coef.zero_()
                bm.quadratic_coef.requires_grad_(False)

        self.compound_decoder = nn.Linear(self.latent_dim, config.compound_input_dim)
        self.protein_decoder = nn.Linear(self.latent_dim, config.protein_input_dim)
        self.interaction_scale = nn.Parameter(torch.tensor(2.0))
        self.interaction_bias = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _make_bm(
        prior_type: str, latent_dim: int, device: torch.device
    ) -> nn.Module:
        if prior_type == "bm":
            return BoltzmannMachine(num_nodes=latent_dim, device=device)
        if prior_type == "rbm":
            if latent_dim < 2:
                raise ValueError("RBM prior requires latent_dim >= 2")
            n_vis = latent_dim // 2
            n_hid = latent_dim - n_vis
            return RestrictedBoltzmannMachine(
                num_visible=n_vis, num_hidden=n_hid, device=device
            )
        raise ValueError(
            f"Unsupported prior_type {prior_type!r}; expected 'bm' or 'rbm'."
        )

    def encoder_decoder_parameters(self) -> list[nn.Parameter]:
        """Return parameters updated by the autoencoder / CPI optimizer."""
        return [
            param
            for name, param in self.named_parameters()
            if not (name.startswith("compound_bm.") or name.startswith("protein_bm."))
        ]

    def bm_parameters(self) -> list[nn.Parameter]:
        """Return trainable Boltzmann Machine prior parameters."""
        return [
            param
            for name, param in self.named_parameters()
            if (name.startswith("compound_bm.") or name.startswith("protein_bm."))
            and param.requires_grad
        ]

    def sample_priors(self, sampler: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw negative-phase spin samples from both KPP Boltzmann machines."""
        neg_c = self.compound_bm.sample(sampler)
        neg_p = self.protein_bm.sample(sampler)
        return neg_c, neg_p

    def clip_bm_parameters(self) -> None:
        """Keep BM couplings and biases within hardware-friendly dynamic range."""
        bound = float(self.config.bm_clip_bound)
        if bound <= 0.0:
            return
        with torch.no_grad():
            for bm in (self.compound_bm, self.protein_bm):
                bm.linear_bias.data.clamp_(-bound, bound)
                if self.config.coupled:
                    bm.quadratic_coef.data.clamp_(-bound, bound)
                else:
                    bm.quadratic_coef.data.zero_()

    def bm_coupling_stats(self) -> dict[str, float]:
        """Return summary norms of learned Boltzmann Machine couplings."""
        with torch.no_grad():
            if isinstance(self.compound_bm, BoltzmannMachine):
                c_mat = self.compound_bm.symmetrized_quadratic_coef()
                p_mat = self.protein_bm.symmetrized_quadratic_coef()
            else:
                c_mat = self.compound_bm.quadratic_coef
                p_mat = self.protein_bm.quadratic_coef
            return {
                "compound_coupling_fro": float(torch.linalg.matrix_norm(c_mat).item()),
                "protein_coupling_fro": float(torch.linalg.matrix_norm(p_mat).item()),
                "compound_bias_norm": float(self.compound_bm.linear_bias.norm().item()),
                "protein_bias_norm": float(self.protein_bm.linear_bias.norm().item()),
            }

    def encode_representations(
        self,
        compound_features: torch.Tensor,
        protein_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic centered Boltzmann posterior means in ``[-1, 1]``."""
        q_c = self.compound_logits(self.compound_trunk(compound_features))
        q_p = self.protein_logits(self.protein_trunk(protein_features))
        return 2.0 * torch.sigmoid(q_c) - 1.0, 2.0 * torch.sigmoid(q_p) - 1.0

    def _bm_regularization(self, bm: nn.Module) -> torch.Tensor:
        wd = float(self.config.bm_weight_decay)
        if wd <= 0.0:
            return bm.linear_bias.new_zeros(())
        reg = 0.5 * wd * bm.linear_bias.pow(2).sum()
        if self.config.coupled:
            reg = reg + wd * bm.quadratic_coef.pow(2).sum()
        return reg

    def forward(
        self,
        compound_features: torch.Tensor,
        protein_features: torch.Tensor,
        neg_compound: torch.Tensor | None = None,
        neg_protein: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Compute CPI logits, QVAE KL surrogate, reconstruction, and BM CD loss."""
        q_c = self.compound_logits(self.compound_trunk(compound_features))
        q_p = self.protein_logits(self.protein_trunk(protein_features))
        post_c = MixtureGeneric(q_c, self.dist_beta)
        post_p = MixtureGeneric(q_p, self.dist_beta)

        if self.training:
            zeta_c = post_c.reparameterize(True)
            zeta_p = post_p.reparameterize(True)
        else:
            zeta_c = torch.sigmoid(q_c)
            zeta_p = torch.sigmoid(q_p)

        spin_c = 2.0 * zeta_c - 1.0
        spin_p = 2.0 * zeta_p - 1.0

        logits = (
            (spin_c * spin_p).sum(dim=-1)
            * (self.interaction_scale / math.sqrt(self.latent_dim))
            + self.interaction_bias
        )
        recon_loss = F.mse_loss(
            self.compound_decoder(spin_c), compound_features
        ) + F.mse_loss(self.protein_decoder(spin_p), protein_features)

        kl_loss = None
        bm_loss = None
        if neg_compound is not None and neg_protein is not None:
            prob_c = torch.sigmoid(q_c)
            prob_p = torch.sigmoid(q_p)
            neg_c = neg_compound.to(device=prob_c.device, dtype=prob_c.dtype)
            neg_p = neg_protein.to(device=prob_p.device, dtype=prob_p.dtype)

            kl_c = (
                self.compound_bm(prob_c).mean()
                - self.compound_bm(neg_c).mean()
                - post_c.entropy().sum(dim=-1).mean()
            )
            kl_p = (
                self.protein_bm(prob_p).mean()
                - self.protein_bm(neg_p).mean()
                - post_p.entropy().sum(dim=-1).mean()
            )
            kl_loss = kl_c + kl_p

            bm_loss = (
                self.compound_bm.objective(prob_c.detach(), neg_c)
                + self.protein_bm.objective(prob_p.detach(), neg_p)
                + self._bm_regularization(self.compound_bm)
                + self._bm_regularization(self.protein_bm)
            )

        return {
            "logits": logits,
            "kl_loss": kl_loss,
            "recon_loss": recon_loss,
            "bm_loss": bm_loss,
            "compound_latent": spin_c,
            "protein_latent": spin_p,
        }


class PurePyTorchGIN(nn.Module):
    """Pure-PyTorch 3-layer Graph Isomorphism Network (zero DGL dependency).

    Matches the BiVAE-CPI molecular graph encoder: mean neighbor aggregation
    followed by MLP layers and multi-layer sum graph pooling.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        self.mlps = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.readouts = nn.ModuleList([nn.Linear(in_dim, out_dim)])
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)
        for layer_idx in range(num_layers - 1):
            self.mlps.append(
                nn.Sequential(
                    nn.Linear(dims[layer_idx], hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.readouts.append(nn.Linear(hidden_dim, out_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode batched molecular graphs ``(B, N, D)`` into ``(B, out_dim)``."""
        mask = node_mask.unsqueeze(-1).to(dtype=node_features.dtype)
        masked_adj = adjacency * mask * mask.transpose(1, 2)
        degree = masked_adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        norm_adj = masked_adj / degree

        current = node_features * mask
        layer_outputs = [current]
        for mlp, norm in zip(self.mlps, self.norms):
            aggregated = torch.bmm(norm_adj, current)
            current = F.relu(norm(mlp(aggregated))) * mask
            layer_outputs.append(current)

        graph_repr = node_features.new_zeros((node_features.shape[0], self.readouts[0].out_features))
        for hidden, readout in zip(layer_outputs, self.readouts):
            pooled = hidden.sum(dim=1)
            graph_repr = graph_repr + self.dropout(readout(pooled))
        return graph_repr


class GatedProteinCNN(nn.Module):
    """3-layer gated 1D-CNN matching the BiVAE-CPI protein sequence encoder."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        kernel_size: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    hidden_dim,
                    2 * hidden_dim,
                    kernel_size,
                    padding=kernel_size // 2,
                )
                for _ in range(num_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(0.5)

    def forward(
        self,
        residue_features: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode padded residue embeddings ``(B, L, D)`` into ``(B, hidden_dim)``."""
        mask_2d = residue_mask.unsqueeze(1).to(dtype=residue_features.dtype)
        hidden = self.input_proj(residue_features).transpose(1, 2) * mask_2d
        for conv in self.convs:
            conved = F.glu(conv(self.dropout(hidden)), dim=1)
            hidden = (conved + hidden) * self.scale * mask_2d
        hidden = F.leaky_relu(hidden.transpose(1, 2), negative_slope=0.1)
        hidden = hidden * residue_mask.unsqueeze(-1).to(dtype=residue_features.dtype)
        return hidden.sum(dim=1)


class BilateralCPIClassifier(nn.Module):
    """End-to-end BiVAE-CPI / BiQBMVAE-CPI multimodal fusion classifier.

    Combines molecular graph GIN embeddings, gated 1D-CNN protein sequence
    embeddings, Morgan fingerprint projections, and frozen bilateral latent
    representations ``(theta_c, beta_p)`` learned by either Gaussian BiVAE or
    KPP Bilateral QBM-VAE.
    """

    def __init__(
        self,
        num_atoms: int,
        num_aminos: int,
        latent_dim: int = 24,
        embed_dim: int = 64,
        fingerprint_dim: int = 1024,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.atom_embedding = nn.Embedding(num_atoms + 2, embed_dim, padding_idx=0)
        self.amino_embedding = nn.Embedding(num_aminos + 2, embed_dim, padding_idx=0)
        self.gin = PurePyTorchGIN(
            in_dim=embed_dim,
            hidden_dim=embed_dim,
            out_dim=embed_dim,
            num_layers=3,
            dropout=dropout,
        )
        self.protein_cnn = GatedProteinCNN(
            in_dim=embed_dim,
            hidden_dim=embed_dim,
            num_layers=3,
            kernel_size=7,
            dropout=dropout,
        )
        self.comp_norm = nn.LayerNorm(embed_dim)
        self.prot_norm = nn.LayerNorm(embed_dim)
        self.comp_to_latent = nn.Linear(embed_dim, latent_dim)
        self.prot_to_latent = nn.Linear(embed_dim, latent_dim)
        self.fp_encoder = nn.Sequential(
            nn.Linear(fingerprint_dim, embed_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, latent_dim),
            nn.LeakyReLU(0.1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 3, 2),
        )

    def forward(
        self,
        atoms: torch.Tensor,
        adjacency: torch.Tensor,
        atom_mask: torch.Tensor,
        aminos: torch.Tensor,
        amino_mask: torch.Tensor,
        fingerprints: torch.Tensor,
        compound_latent: torch.Tensor,
        protein_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Predict binary CPI logits of shape ``(B, 2)``."""
        comp_vec = self.comp_to_latent(
            self.comp_norm(self.gin(self.atom_embedding(atoms), adjacency, atom_mask))
        )
        prot_vec = self.prot_to_latent(
            self.prot_norm(self.protein_cnn(self.amino_embedding(aminos), amino_mask))
        )
        fused_comp = F.leaky_relu(compound_latent * comp_vec, negative_slope=0.1)
        fused_prot = F.leaky_relu(protein_latent * prot_vec, negative_slope=0.1)
        fp_vec = self.fp_encoder(fingerprints)
        return self.classifier(torch.cat([fused_comp, fused_prot, fp_vec], dim=-1))

# -*- coding: utf-8 -*-
"""Shared models, exact enumeration and metrics for the 课题77 experiments."""

import itertools
import json
import math
import time

import numpy as np
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.bm.hybrid_sampling import (
    DenseBitGibbsKernel,
    RBMBitGibbsKernel,
    SparseBipartiteGibbsKernel,
    as_gibbs_kernel,
)


# ----------------------------------------------------------------------------
# model builders (dense)
# ----------------------------------------------------------------------------
def build_ferro(n=16, strength=3.0, bias=1.0, seed=0):
    W = torch.full((n, n), strength / n, dtype=torch.float32)
    W.fill_diagonal_(0.0)
    b = torch.full((n,), float(bias), dtype=torch.float32)
    model = BoltzmannMachine(n, quadratic_coef=W, linear_bias=b, device="cpu")
    return model, as_gibbs_kernel(model)


def build_bimodal(n=12, strength=6.0, seed=0):
    """Z2-symmetric double-well: b = -0.5 * rowsum(W)."""
    W = torch.full((n, n), strength / n, dtype=torch.float32)
    W.fill_diagonal_(0.0)
    b = -0.5 * W.sum(dim=1)
    model = BoltzmannMachine(n, quadratic_coef=W, linear_bias=b, device="cpu")
    return model, as_gibbs_kernel(model)


def build_dense_glass(n=12, density=0.45, scale=0.8, field=0.35, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(n, n, generator=g) < density).float()
    mask = torch.triu(mask, diagonal=1)
    mask = mask + mask.t()
    signs = torch.sign(torch.randn(n, n, generator=g))
    W = scale * mask * signs
    W = 0.5 * (W + W.t())
    W.fill_diagonal_(0.0)
    b = field * torch.randn(n, generator=g)
    model = BoltzmannMachine(n, quadratic_coef=W, linear_bias=b, device="cpu")
    return model, as_gibbs_kernel(model)


def build_rbm(nv=6, nh=4, scale=1.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = scale * torch.randn(nv, nh, generator=g)
    bias = 0.25 * torch.randn(nv + nh, generator=g)
    model = RestrictedBoltzmannMachine(nv, nh, quadratic_coef=W, linear_bias=bias, device="cpu")
    return model, as_gibbs_kernel(model)


# ----------------------------------------------------------------------------
# sparse bipartite Ising / BM (hundreds to ten-thousands of variables)
# ----------------------------------------------------------------------------
def build_bipartite_glass(n, degree=4, coupling=0.55, field=0.12, seed=0):
    """Sparse bipartite spin glass with random fields in {0,1} convention.

    Returns (kernel, model) where the kernel is a SparseBipartiteGibbsKernel
    at beta=1.  A = first n//2 nodes, B = last n//2 nodes.
    """
    rng = np.random.default_rng(seed)
    n_a = n // 2
    n_b = n - n_a
    # random edges: each A node connects to `degree` random B nodes (deduplicated)
    edges = set()
    for _ in range(degree * n_a):
        a = int(rng.integers(0, n_a))
        b = int(rng.integers(0, n_b))
        edges.add((a, b))
    edge_a = torch.tensor([e[0] for e in sorted(edges)], dtype=torch.long)
    edge_b = torch.tensor([e[1] for e in sorted(edges)], dtype=torch.long)
    signs = torch.tensor(rng.choice([-1.0, 1.0], size=len(edges)), dtype=torch.float32)
    weights = coupling * signs
    bias = torch.tensor(field * rng.choice([-1.0, 1.0], size=n), dtype=torch.float32)
    kernel = SparseBipartiteGibbsKernel(
        n_a, n_b, edge_a, edge_b, weights, bias, beta=1.0
    )
    return kernel


def sparse_edges_for_dense(kernel):
    """Return dense-equivalent (W, b) for a sparse kernel (small n only)."""
    W = torch.zeros(kernel.num_nodes, kernel.num_nodes, dtype=torch.float32)
    a = kernel.edge_a
    b = kernel.edge_b + kernel.num_a
    W[a, b] = kernel.edge_weight
    W[b, a] = kernel.edge_weight
    return W, kernel.b


# ----------------------------------------------------------------------------
# exact enumeration
# ----------------------------------------------------------------------------
def exact_enumeration(kernel, beta=None, chunk=1 << 16):
    """Enumerate the full distribution of a kernel with N <= ~20.

    Returns a dict with float64 arrays: energies (2^N,), logits, probs,
    and the bit-state matrix as uint8 (2^N, N).
    """
    n = kernel.num_nodes
    if n > 22:
        raise ValueError("too many nodes for full enumeration")
    num = 1 << n
    weights = torch.arange(n, dtype=torch.int64)
    energies = np.empty(num, dtype=np.float64)
    sum_bits = np.empty(num, dtype=np.float64)
    bits_chunks = []
    for start in range(0, num, chunk):
        idx = torch.arange(start, min(start + chunk, num), dtype=torch.int64)
        bits = ((idx[:, None] >> weights[None, :]) & 1).to(torch.float32)
        energies[start:start + bits.shape[0]] = kernel.energy(bits).to(torch.float64).numpy()
        sum_bits[start:start + bits.shape[0]] = bits.sum(dim=1).to(torch.float64).numpy()
        bits_chunks.append(bits)
    b_val = 1.0 if beta is None else float(beta)
    logits = -b_val * energies
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    return {
        "energies": energies,
        "probs": probs,
        "bits": bits_chunks,
        "sum_bits": sum_bits,
        "num_states": num,
    }


def exact_expectation(enum, observable=None):
    if observable is None:
        return float((enum["energies"] * enum["probs"]).sum())
    return float((observable * enum["probs"]).sum())


def energy_of_states(kernel, states):
    return kernel.energy(states.to(torch.float32)).to(torch.float64).numpy()


def exact_tv(kernel, states, enum=None):
    """Total variation distance between empirical state distribution and exact."""
    if enum is None:
        enum = exact_enumeration(kernel)
    n = kernel.num_nodes
    x = states.to(torch.int64).cpu().numpy()
    codes = np.zeros(x.shape[0], dtype=np.int64)
    for j in range(n):
        codes = codes + (x[:, j] << j)
    counts = np.bincount(codes, minlength=1 << n).astype(np.float64)
    emp = counts / counts.sum()
    return float(0.5 * np.abs(emp - enum["probs"]).sum())


def energy_matched_beta(kernel, mean_energy_target, enum=None, grid=None):
    """Find beta such that exact <E>_beta equals a target mean energy."""
    if enum is None:
        enum = exact_enumeration(kernel)
    E = enum["energies"]
    if grid is None:
        grid = np.linspace(0.05, 3.0, 120)
    means = []
    for beta in grid:
        logits = -beta * E
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        means.append(float((p * E).sum()))
    means = np.array(means)
    # means are decreasing in beta
    order = np.argsort(means)
    return float(np.interp(mean_energy_target, means[order], grid[order]))


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def timer():
    return time.perf_counter()

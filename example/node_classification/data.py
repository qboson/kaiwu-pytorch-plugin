"""Plain-text Cora loading and a small offline node-classification graph."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from urllib.request import urlopen

import torch


CORA_REVISION = "1600b5b748b3976413d1e307540ccc62605b4d6d"
CORA_URL = f"https://raw.githubusercontent.com/tkipf/pygcn/{CORA_REVISION}/data/cora"
CORA_HASHES = {
    "cora.content": "b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee",
    "cora.cites": "ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e",
}


@dataclass
class GraphData:
    """One transductive graph; only train_mask labels enter training losses."""

    features: torch.Tensor
    adjacency: torch.Tensor
    labels: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    class_names: tuple[str, ...]
    source: dict

    @property
    def num_classes(self):
        """Number of classes, including the names recorded in the report."""
        return len(self.class_names)


def normalized_adjacency(num_nodes, edges):
    """Return sparse D^-1/2 (A + I) D^-1/2 for an undirected simple graph.

    Repeated edges, reverse citations and pre-existing self-loops count once.
    """
    edges = torch.as_tensor(edges, dtype=torch.long).reshape(-1, 2)
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive")
    if edges.numel() and (edges.min() < 0 or edges.max() >= num_nodes):
        raise ValueError("An edge refers to a node outside the graph")
    loops = torch.arange(num_nodes).repeat(2, 1)
    indices = torch.cat((edges.t(), edges.t().flip(0), loops), dim=1)
    adjacency = torch.sparse_coo_tensor(
        indices, torch.ones(indices.shape[1], dtype=torch.float32), (num_nodes, num_nodes)
    ).coalesce()
    indices = adjacency.indices()
    # Coalescing sums duplicates; binarize before computing degrees.
    degree = torch.bincount(indices[0], minlength=num_nodes).float()
    values = degree[indices[0]].rsqrt() * degree[indices[1]].rsqrt()
    return torch.sparse_coo_tensor(indices, values, adjacency.shape).coalesce()


def stratified_masks(labels, train_per_class, val_size, test_size, seed):
    """Select train nodes per class, then disjoint validation/test nodes.

    A dedicated generator keeps the data split independent of model seeds.
    Remaining nodes participate in message passing without supervised labels.
    """
    if train_per_class <= 0 or val_size <= 0 or test_size <= 0:
        raise ValueError("All split sizes must be positive")
    generator = torch.Generator().manual_seed(seed)
    train = torch.zeros(labels.numel(), dtype=torch.bool)
    for label in torch.unique(labels, sorted=True):
        candidates = (labels == label).nonzero(as_tuple=True)[0]
        if candidates.numel() < train_per_class:
            raise ValueError("A class has fewer nodes than train_per_class")
        selected = candidates[torch.randperm(candidates.numel(), generator=generator)]
        train[selected[:train_per_class]] = True
    remaining = (~train).nonzero(as_tuple=True)[0]
    if remaining.numel() < val_size + test_size:
        raise ValueError("Not enough nodes for disjoint validation and test splits")
    remaining = remaining[torch.randperm(remaining.numel(), generator=generator)]
    validation, test = torch.zeros_like(train), torch.zeros_like(train)
    validation[remaining[:val_size]] = True
    test[remaining[val_size:val_size + test_size]] = True
    return train, validation, test


def _verified_cora_file(directory, name, download):
    path = directory / name
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}; pass --download to fetch Cora")
        # Read a bounded, pinned text file; no pickle loading or archive extraction.
        with urlopen(f"{CORA_URL}/{name}", timeout=30) as response:
            content = response.read(10_000_001)
        if len(content) > 10_000_000:
            raise ValueError(f"Downloaded {name} exceeds the size limit")
        if hashlib.sha256(content).hexdigest() != CORA_HASHES[name]:
            raise ValueError(f"SHA256 mismatch for downloaded {name}")
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != CORA_HASHES[name]:
        raise ValueError(f"SHA256 mismatch for {path}; expected the pinned Cora file")
    return content.decode("utf-8")


def parse_cora(content, citations, split_seed=42):
    """Parse node IDs, bag-of-words features and citation edges from text."""
    rows = [line.split() for line in content.splitlines() if line.strip()]
    if not rows or len(rows[0]) < 3 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Cora content must have consistent ID, feature and label columns")
    node_ids = {row[0]: index for index, row in enumerate(rows)}
    if len(node_ids) != len(rows):
        raise ValueError("Cora content contains duplicate node IDs")
    class_names = tuple(sorted({row[-1] for row in rows}))
    label_ids = {name: index for index, name in enumerate(class_names)}
    features = torch.tensor([[float(value) for value in row[1:-1]] for row in rows],
                            dtype=torch.float32)
    if not torch.isfinite(features).all() or (features < 0).any():
        raise ValueError("Cora features must be finite and nonnegative")
    features = features / features.sum(dim=1, keepdim=True).clamp_min(1.0)
    labels = torch.tensor([label_ids[row[-1]] for row in rows])
    edges = []
    for line in citations.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2 or any(node_id not in node_ids for node_id in fields):
            raise ValueError("A citation must contain two known node IDs")
        edges.append([node_ids[fields[0]], node_ids[fields[1]]])
    masks = stratified_masks(labels, 20, 500, 1000, split_seed)
    return GraphData(
        features, normalized_adjacency(len(rows), edges), labels, *masks,
        class_names, {"dataset": "cora", "revision": CORA_REVISION, "sha256": CORA_HASHES},
    )


def load_cora(directory, download=False, split_seed=42):
    """Load SHA256-verified Cora files with one fixed stratified split."""
    directory = Path(directory)
    content = _verified_cora_file(directory, "cora.content", download)
    citations = _verified_cora_file(directory, "cora.cites", download)
    return parse_cora(content, citations, split_seed)


def make_sbm(seed=42, nodes_per_class=60):
    """Make a small homophilic stochastic-block graph for offline smoke tests.

    This synthetic dataset is for checking the workflow, not a Cora benchmark.
    """
    if nodes_per_class < 20:
        raise ValueError("nodes_per_class must be at least 20")
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(3).repeat_interleave(nodes_per_class)
    labels = labels[torch.randperm(labels.numel(), generator=generator)]
    centers = torch.full((3, 12), 0.1)
    for label in range(3):
        centers[label, label * 4:(label + 1) * 4] = 0.8
    features = torch.bernoulli(centers[labels], generator=generator)
    features = features / features.sum(dim=1, keepdim=True).clamp_min(1.0)
    probability = torch.where(labels[:, None] == labels[None, :], 0.15, 0.015)
    edges = (torch.rand(probability.shape, generator=generator) < probability).triu(1)
    masks = stratified_masks(labels, 5, 15, 30, seed)
    return GraphData(
        features, normalized_adjacency(labels.numel(), edges.nonzero()), labels,
        *masks, ("block_0", "block_1", "block_2"), {"dataset": "sbm", "seed": seed},
    )

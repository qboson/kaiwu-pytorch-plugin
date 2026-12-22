# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for FeatureExtractor feature_type validation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "example"
    / "qvae_mnist"
    / "model"
    / "feature_extractor.py"
)


def _load_feature_extractor():
    """Load example/qvae_mnist/model/feature_extractor.py without mutating sys.path."""
    spec = importlib.util.spec_from_file_location(
        "qvae_mnist_feature_extractor_under_test", _MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MOD = _load_feature_extractor()
FeatureExtractor = _MOD.FeatureExtractor


class _StubQVAE(nn.Module):
    """Deterministic stub QVAE returning distinct q and zeta tensors."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.calls = 0

    def forward(self, data: torch.Tensor):
        """Return (recon_x, posterior, q, zeta) with distinguishable q and zeta."""
        self.calls += 1
        q_feat = data + 1.0
        zeta_feat = data + 100.0
        return data, None, q_feat, zeta_feat


@pytest.mark.parametrize(
    "bad_feature_type",
    [
        "",
        "Q",
        "ZETA",
        "z",
        " q",
        "zeta ",
        "bogus",
        None,
        0,
        1,
        True,
        b"q",
        ["q"],
        {"q"},
    ],
)
def test_init_rejects_invalid_feature_type_before_reading_model(
    bad_feature_type,
) -> None:
    """Invalid feature_type values raise ValueError in __init__ immediately."""
    with pytest.raises(ValueError, match="feature_type must be 'q' or 'zeta'"):
        FeatureExtractor(object(), feature_type=bad_feature_type)


def test_transform_and_extract_reject_post_init_mutated_feature_type() -> None:
    """Mutating feature_type after __init__ raises ValueError without calling model."""
    model = _StubQVAE()
    extractor = FeatureExtractor(model, feature_type="q")
    extractor.feature_type = "bogus"

    with pytest.raises(ValueError, match="feature_type must be 'q' or 'zeta'"):
        extractor.transform(np.zeros((2, 3), dtype=np.float32))
    assert model.calls == 0

    with pytest.raises(ValueError, match="feature_type must be 'q' or 'zeta'"):
        extractor.extract([], return_labels=True)
    assert model.calls == 0


@pytest.mark.parametrize("feature_type", ["q", "zeta"])
def test_transform_returns_requested_representation_for_array_and_tensor(
    feature_type: str,
) -> None:
    """transform() returns q or zeta features accurately for NumPy and torch inputs."""
    model = _StubQVAE()
    extractor = FeatureExtractor(model, feature_type=feature_type)
    offset = 1.0 if feature_type == "q" else 100.0

    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    out_arr = extractor.transform(arr)
    assert isinstance(out_arr, np.ndarray)
    np.testing.assert_allclose(out_arr, arr + offset)

    tensor = torch.tensor([[5.0, 6.0]], dtype=torch.float32)
    out_tensor = extractor.transform(X=tensor)
    assert isinstance(out_tensor, np.ndarray)
    np.testing.assert_allclose(out_tensor, tensor.numpy() + offset)


@pytest.mark.parametrize("feature_type", ["q", "zeta"])
def test_extract_returns_requested_features_with_and_without_labels(
    feature_type: str,
) -> None:
    """extract() supports both 'q' and 'zeta' with return_labels True and False."""
    model = _StubQVAE()
    extractor = FeatureExtractor(model, feature_type=feature_type)
    offset = 1.0 if feature_type == "q" else 100.0
    batches = [
        (torch.tensor([[1.0, 2.0]]), torch.tensor([0])),
        (torch.tensor([[3.0, 4.0]]), torch.tensor([1])),
    ]

    feats, labels = extractor.extract(batches, return_labels=True)
    assert torch.allclose(feats, torch.tensor([[1.0, 2.0], [3.0, 4.0]]) + offset)
    assert torch.equal(labels, torch.tensor([0, 1]))

    feats_only = extractor.extract(batches, return_labels=False)
    assert torch.allclose(feats_only, feats)

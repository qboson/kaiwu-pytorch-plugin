"""Regression tests for aligning batches to wrapped model's live device in MAIFS."""

import torch
from torch import nn

from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


def test_live_device_tracks_moved_wrapped_model():
    """Moving selector.model to 'meta' must update _live_device() away from mask CPU."""
    selector = FeatureSelectionWrapper(nn.Linear(3, 1), feature_dim=3, cardinality_k=1)
    assert selector._live_device().type == "cpu"

    selector.model.to("meta")
    assert selector.mask.device.type == "cpu"
    assert selector._live_device().type == "meta"

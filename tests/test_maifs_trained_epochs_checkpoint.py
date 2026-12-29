"""Regression tests for persisting _trained_epochs across state_dict checkpoints."""

import torch
from torch import nn

from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


def test_trained_epochs_persisted_in_state_dict():
    """Saving after 2 epochs and reloading must trigger mask_update_epochs=3 on epoch 1."""
    torch.manual_seed(0)
    x = torch.randn(4, 3)
    y = torch.randn(4, 1)
    loader = [(x, y)]

    selector = FeatureSelectionWrapper(
        nn.Linear(3, 1),
        feature_dim=3,
        cardinality_k=1,
        solver="local_search",
        mask_update_epochs=3,
    )
    opt = torch.optim.SGD(selector.parameters(), lr=0.01)
    selector.fit_weights(loader, nn.MSELoss(), opt, train_epochs=2)
    assert selector._trained_epochs == 2

    sd = selector.state_dict()
    reloaded = FeatureSelectionWrapper(
        nn.Linear(3, 1),
        feature_dim=3,
        cardinality_k=1,
        solver="local_search",
        mask_update_epochs=3,
    )
    reloaded.load_state_dict(sd)
    assert reloaded._trained_epochs == 2

    updates = []
    orig_update = reloaded.update_mask

    def _spy_update(*args, **kwargs):
        updates.append(reloaded._trained_epochs)
        return orig_update(*args, **kwargs)

    reloaded.update_mask = _spy_update
    opt2 = torch.optim.SGD(reloaded.parameters(), lr=0.01)
    reloaded.fit_weights(loader, nn.MSELoss(), opt2, train_epochs=1)
    assert updates == [3]

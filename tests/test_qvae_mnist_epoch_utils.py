"""Tests for short and long QVAE MNIST training snapshot intervals."""

import os
import sys
import importlib.util

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../example/qvae_mnist")),
)

_MODULE_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "../example/qvae_mnist/trainer/epoch_utils.py",
    )
)
_SPEC = importlib.util.spec_from_file_location("qvae_mnist_epoch_utils", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
should_save_reconstruction = _MODULE.should_save_reconstruction


def test_short_runs_save_without_a_zero_interval():
    """Every epoch is a valid save point when fewer than ten epochs are run."""
    for num_epochs in range(1, 10):
        saved = [
            epoch
            for epoch in range(1, num_epochs + 1)
            if should_save_reconstruction(epoch, num_epochs)
        ]
        assert saved == list(range(1, num_epochs + 1))


def test_long_runs_keep_the_existing_cadence_and_include_final_epoch():
    """The existing cadence remains and the final epoch is included."""
    for num_epochs in range(10, 21):
        saved = [
            epoch
            for epoch in range(1, num_epochs + 1)
            if should_save_reconstruction(epoch, num_epochs)
        ]
        interval = max(1, num_epochs // 10)
        assert num_epochs in saved
        assert saved == [
            epoch
            for epoch in range(1, num_epochs + 1)
            if epoch % interval == 0 or epoch == num_epochs
        ]

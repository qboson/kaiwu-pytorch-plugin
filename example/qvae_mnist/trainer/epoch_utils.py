"""Small helpers for the QVAE MNIST training loop."""


def should_save_reconstruction(epoch: int, num_epochs: int) -> bool:
    """Return whether this epoch should produce a reconstruction snapshot.

    The interval targets about ten snapshots for longer runs and one snapshot
    per epoch for runs shorter than ten epochs.
    """
    interval = max(1, num_epochs // 10)
    return epoch % interval == 0 or epoch == num_epochs

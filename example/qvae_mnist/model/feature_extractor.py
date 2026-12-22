"""Feature extraction wrapper around a trained QVAE model."""

import numpy as np
import torch

VALID_FEATURE_TYPES = ("q", "zeta")


def _validate_feature_type(feature_type):
    """Validate that ``feature_type`` is ``'q'`` or ``'zeta'``."""
    if not isinstance(feature_type, str) or feature_type not in VALID_FEATURE_TYPES:
        raise ValueError(
            f"feature_type must be 'q' or 'zeta', got {feature_type!r}."
        )
    return "q" if feature_type == "q" else "zeta"


class FeatureExtractor:
    """Extract latent ``q`` or ``zeta`` representations from a trained QVAE model."""

    def __init__(self, qvae_model, feature_type="q"):
        """Initialize the feature extractor.

        Args:
            qvae_model: Trained QVAE model returning ``(recon_x, posterior, q, zeta)``.
            feature_type: Representation to extract, either ``'q'`` or ``'zeta'``.

        Raises:
            ValueError: If ``feature_type`` is not ``'q'`` or ``'zeta'``.
        """
        self.feature_type = _validate_feature_type(feature_type)
        self.model = qvae_model
        self.device = next(qvae_model.parameters()).device

    def extract(self, dataloader, return_labels=True):
        """Extract features (and optionally labels) across a dataloader."""
        feature_type = _validate_feature_type(self.feature_type)
        self.model.eval()
        features, labels = [], []
        with torch.no_grad():
            for data, label in dataloader:
                data = data.to(self.device)
                _, _, q, zeta = self.model(data)  # 返回四个值
                feat = q.cpu() if feature_type == "q" else zeta.cpu()
                features.append(feat)
                if return_labels:
                    labels.append(label)
        features = torch.cat(features, dim=0)
        if return_labels:
            labels = torch.cat(labels, dim=0)
            return features, labels
        return features

    def transform(self, X):
        """Transform a NumPy array or PyTorch tensor into latent NumPy features.

        Args:
            X: Input array or tensor of shape ``(n_samples, input_dim)``.

        Returns:
            numpy.ndarray: Extracted latent features of shape ``(n_samples, latent_dim)``.

        Raises:
            ValueError: If ``self.feature_type`` is not ``'q'`` or ``'zeta'``.
        """
        feature_type = _validate_feature_type(self.feature_type)
        self.model.eval()
        if isinstance(X, np.ndarray):
            x_tensor = torch.FloatTensor(X).to(self.device)
        else:
            x_tensor = X.to(self.device)

        with torch.no_grad():
            # QVAE forward 返回: (recon_x, posterior, q, zeta)
            _, _, q, zeta = self.model(x_tensor)
            feat = q.cpu().numpy() if feature_type == "q" else zeta.cpu().numpy()
        return feat

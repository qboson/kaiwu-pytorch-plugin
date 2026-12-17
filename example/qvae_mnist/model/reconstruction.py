"""Held-out reconstruction diagnostics for the MNIST QVAE example."""

import torch


@torch.no_grad()
def reconstruction_error_maps(model, loader):
    """Return CPU pixelwise signed bias and mean squared error over the supplied rows."""
    parameter = next(model.parameters())
    loss_type = model.config.loss_type
    if loss_type not in ("mse", "bernoulli"):
        raise ValueError(f"Unsupported reconstruction loss: {loss_type}")
    modes = [(module, module.training) for module in model.modules()]
    seen = 0
    try:
        model.eval()
        for images, _ in loader:
            if len(images) == 0:
                continue
            images = images.to(parameter).flatten(start_dim=1)
            decoded, _, _, _ = model(images)
            if decoded.shape != images.shape:
                raise ValueError("Decoder output must have the same shape as flattened input")
            prediction = decoded.sigmoid() if loss_type == "bernoulli" else decoded
            residual = prediction.to(device="cpu", dtype=torch.float64) - images.to(
                device="cpu", dtype=torch.float64
            )
            if seen == 0:
                bias_sum = torch.zeros(residual.shape[1], dtype=torch.float64)
                squared_sum = torch.zeros_like(bias_sum)
            bias_sum += residual.sum(dim=0)
            squared_sum += residual.square().sum(dim=0)
            seen += len(images)
    finally:
        for module, training in modes:
            module.training = training
    if not seen:
        raise ValueError("Reconstruction maps require at least one evaluation image")
    return {"count": seen, "bias": bias_sum / seen, "mse": squared_sum / seen}

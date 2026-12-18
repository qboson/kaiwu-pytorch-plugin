"""Two-stage stochastic variational inference for QVAE models."""


class QSVI:
    """Run QVAE inference and generation with separate VAE and BM optimizers.

    ``guide(x)`` returns the posterior, its logits and a latent sample.
    ``model.decode_latent`` generates the reconstruction from that sample.
    ``optim`` contains the encoder/decoder optimizer followed by the BM optimizer.
    ``loss`` scores an observation, its reconstruction and its posterior.
    """

    def __init__(self, model, guide, optim, loss, *, bm_weight_decay=0.0):
        self.model = model
        self.guide = guide
        self.vae_optim, self.bm_optim = optim
        self.loss = loss
        self.bm_weight_decay = bm_weight_decay

    def loss_and_logits(self, x):
        """Compute the VAE loss and retain the same batch's logits for the BM."""
        posterior, logits, zeta = self.guide(x)
        reconstruction = self.model.decode_latent(zeta)
        return self.loss(x, reconstruction, posterior), logits.detach()

    def step(self, x):
        """Update the VAE, then the BM, and return both detached scalar losses."""
        self.vae_optim.zero_grad()
        vae_loss, logits = self.loss_and_logits(x)
        vae_loss.backward()
        self.vae_optim.step()

        self.bm_optim.zero_grad()
        bm_loss = self.model.bm_loss(logits, self.bm_weight_decay)
        bm_loss.backward()
        self.bm_optim.step()
        return vae_loss.detach(), bm_loss.detach()

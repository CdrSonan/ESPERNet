import torch
import torch.nn as nn
import torch.nn.functional as F


class ESPERNetLoss(nn.Module):
    """
    Loss for the split-latent ESPERNet VAE.

    Two latent paths, two different regularizers:
      - voice path (N, D_v): Gaussian VAE. This is the ONLY path with a KL term
        (per-dimension, with optional free bits), regularizing it toward N(0, I).
      - phoneme path (N, T, D_p): pure vector quantization, no KL. Shaped instead by
        VICReg-style terms on the pre-quantization means: within-batch invariance
        (the batch holds augmentations of one sample), a variance hinge across
        batches, and covariance decorrelation. The VQ commitment and usage-entropy
        losses from the encoder are added on top.

    Expected inputs per forward call:
      voice_mean   : (N, D_v)    encoder voice means
      voice_logvar : (N, D_v)    encoder voice log-variances
      phoneme_mean : (N, T, D_p)  encoder phoneme means (pre-quantization, time-centered)
      recon        : (N, T, C)   decoder outputs
      target       : (T, C) or (N, T, C)  shared reconstruction target
      vq_commitment: scalar      commitment loss from the encoder (optional)
      vq_entropy   : scalar      -H(usage) from the encoder (optional)
      rec_mask     : (N, T) bool  restrict reconstruction loss to these positions (optional)

    T (time dimension) is allowed to vary between batches.
    """

    def __init__(
            self,
            phoneme_dim: int,
            voice_dim: int,
            lambda_rec: float = 1.0,
            lambda_inv: float = 1.0,
            lambda_kl:  float = 1e-3,
            lambda_var: float = 0.01,
            lambda_cov: float = 0.04,
            lambda_vq_commit: float = 1.0,
            lambda_vq_entropy: float = 0.1,
            free_bits: float = 0.0,    # per-dimension KL allowance before the KL bites
            var_gamma:  float = 1.0,   # target std for variance hinge
            ema_momentum: float = 0.99,
            eps: float = 1e-4,
            stop_grad_on_mean: bool = True,
    ):
        super().__init__()
        self.phoneme_dim = phoneme_dim
        self.voice_dim = voice_dim
        self.lambda_rec = lambda_rec
        self.lambda_inv = lambda_inv
        self.lambda_kl  = lambda_kl
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        self.lambda_vq_commit = lambda_vq_commit
        self.lambda_vq_entropy = lambda_vq_entropy
        self.free_bits = free_bits
        self.var_gamma  = var_gamma
        self.eps = eps
        self.stop_grad_on_mean = stop_grad_on_mean

        # EMA buffers for tracking the distribution of batch-mean phoneme latents
        # across training steps (no meta-batch required).
        self.ema_momentum = ema_momentum
        self.register_buffer("ema_mean",    torch.zeros(phoneme_dim))
        self.register_buffer("ema_sqmean",  torch.ones(phoneme_dim))
        self.register_buffer("initialized", torch.tensor(False))

    # ---------- individual loss terms ----------

    def _reconstruction(self, recon, target, mask=None):
        # Broadcast target if it is a single (T, C) sample shared across the batch
        if target.dim() == recon.dim() - 1:
            target = target.unsqueeze(0).expand_as(recon)
        if mask is None:
            # Mean over batch, time and feature dims
            return F.mse_loss(recon, target, reduction="mean")
        # MLM stage: only masked positions contribute to the loss.
        # mask: (N, T) bool; the clamp guards against an empty selection.
        m = mask.unsqueeze(-1).expand_as(recon).to(recon.dtype)
        return ((recon - target).pow(2) * m).sum() / m.sum().clamp_min(1.0)

    def _kl_voice(self, mu, logvar):
        """
        Per-dimension KL divergence KL( N(mu_i, var_i) || N(0, I) ) on the voice path,
        with free bits: dimensions are only penalized above `free_bits` nats.
        mu, logvar: (N, D_v)
        """
        var = logvar.exp()
        kl = 0.5 * (var + mu.pow(2) - 1.0 - logvar)
        kl = F.relu(kl - self.free_bits)
        # sum over D, mean over N
        return kl.sum(dim=1).mean()

    def _invariance(self, mu):
        """
        Encourage consistency across batch items (augmentations of one sample)
        at each time step. mu: (N, T, D)
        """
        mean_mu = mu.mean(dim=0, keepdim=True)  # (1, T, D)
        if self.stop_grad_on_mean:
            mean_mu = mean_mu.detach()
        return ((mu - mean_mu) ** 2).sum(dim=2).mean()

    @torch.no_grad()
    def _update_ema(self, batch_mean):
        """
        batch_mean: (D,) - the time-averaged, batch-averaged phoneme latent mean
        """
        m = self.ema_momentum
        if not bool(self.initialized):
            self.ema_mean = batch_mean.clone()
            self.ema_sqmean = batch_mean.clone().pow(2) + 1.0  # seed with var=1
            self.initialized.fill_(True)
        else:
            self.ema_mean.mul_(m).add_(batch_mean, alpha=1 - m)
            self.ema_sqmean.mul_(m).add_(batch_mean.pow(2), alpha=1 - m)

    def _variance_term(self, batch_mean):
        """
        VICReg-style hinge on the std of batch-mean phoneme latents *across batches*,
        estimated from EMA stats. The current batch_mean contributes a differentiable
        gradient; the EMA gives the running context.

        batch_mean: (D,)
        """
        running_mean = self.ema_mean
        running_sqmean = self.ema_sqmean
        blended_sqmean = 0.5 * batch_mean.pow(2) + 0.5 * running_sqmean
        blended_mean = 0.5 * batch_mean + 0.5 * running_mean
        var = (blended_sqmean - blended_mean.pow(2)).clamp_min(0.0)
        std = torch.sqrt(var + self.eps)
        return F.relu(self.var_gamma - std).mean()

    def _covariance_term(self, mu):
        """
        Decorrelate phoneme latent dimensions across the batch.
        mu: (N, T, D)
        """
        N, T, D = mu.shape
        mu_flat = mu.reshape(N * T, D)
        n_samples = N * T
        if n_samples < 2:
            return mu.new_zeros(())
        centered = mu_flat - mu_flat.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / (n_samples - 1)  # (D, D)
        off_diag = cov - torch.diag(torch.diag(cov))
        return off_diag.pow(2).sum() / self.phoneme_dim

    # ---------- forward ----------

    def forward(self, voice_mean, voice_logvar, phoneme_mean, recon, target, vq_commitment=None, vq_entropy=None, rec_mask=None):
        """
        voice_mean, voice_logvar: (N, D_v)
        phoneme_mean: (N, T, D_p)
        recon: (N, T, C)
        target: (T, C) or (N, T, C)
        vq_commitment, vq_entropy: scalar tensors from the encoder (optional)
        rec_mask: (N, T) bool - if given, only these positions contribute to the
          reconstruction loss (BERT-style MLM pre-training)
        """
        rec = self._reconstruction(recon, target, rec_mask)
        kl = self._kl_voice(voice_mean, voice_logvar)
        inv = self._invariance(phoneme_mean)

        # For EMA and variance term, use time-averaged then batch-averaged phoneme mean
        batch_mean = phoneme_mean.mean(dim=(0, 1)).detach()
        self._update_ema(batch_mean)

        var = self._variance_term(phoneme_mean.mean(dim=(0, 1)))  # differentiable through current batch
        cov = self._covariance_term(phoneme_mean)

        total = (
                self.lambda_rec * rec
                + self.lambda_inv * inv
                + self.lambda_kl * kl
                + self.lambda_var * var
                + self.lambda_cov * cov
        )
        stats = {
            "rec": rec.detach().item(),
            "inv": inv.detach().item(),
            "kl": kl.detach().item(),
            "var": var.detach().item(),
            "cov": cov.detach().item(),
        }

        if vq_commitment is not None:
            total = total + self.lambda_vq_commit * vq_commitment
            stats["vq_commit"] = vq_commitment.detach().item()
        if vq_entropy is not None:
            total = total + self.lambda_vq_entropy * vq_entropy
            stats["vq_entropy"] = vq_entropy.detach().item()

        return total, stats

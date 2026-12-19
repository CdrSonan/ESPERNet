import torch

from Models.Classifier import ESPERNetClassifier
from Models.Decoder import ESPERNetDecoder
from Models.Encoder import ESPERNetEncoder
from Training.Loss_Module import ESPERNetLoss


class ESPERNetTrainingScaffold:
    def __init__(self,
                 encoder: ESPERNetEncoder,
                 decoder: ESPERNetDecoder,
                 classifier: ESPERNetClassifier,
                 encoder_optimizer: torch.optim.Optimizer,
                 decoder_optimizer: torch.optim.Optimizer,
                 classifier_optimizer: torch.optim.Optimizer,
                 loss: ESPERNetLoss,
                 gan_weight: float = 0.5,
                 mask_phoneme_prob: float = 0.15,
                 max_grad_norm: float = 5.0):

        self.encoder = encoder
        self.decoder = decoder
        self.classifier = classifier
        self.encoder_optimizer = encoder_optimizer
        self.decoder_optimizer = decoder_optimizer
        self.classifier_optimizer = classifier_optimizer
        self.loss = loss
        self.gan_weight = gan_weight
        # BERT-style phoneme masking rate for the MLM pre-training stage (mlm=True
        # in train_step); the main stage never masks. Export calls the decoder
        # directly and is unaffected.
        self.mask_phoneme_prob = mask_phoneme_prob
        # Gradient clipping applied per module before each optimizer step.
        # Set to float("inf") to disable clipping while still logging the norms.
        self.max_grad_norm = max_grad_norm

    def _clip_grads(self, module: torch.nn.Module) -> float:
        """Clip one module's gradient norm; returns the pre-clip total norm for logging."""
        return float(torch.nn.utils.clip_grad_norm_(module.parameters(), self.max_grad_norm))

    @torch.no_grad()
    def encode_voice_code(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of same-speaker samples into a single distributional voice code
        (mean, spread) of shape (2 * voice_dim,). Used for enrollment / inference.
        Deterministic (no sampling) and uses all batch items.
        """
        _, _, enc_stats = self.encoder(batch, return_stats=True)
        voice_mean = enc_stats["voice_mean"]
        return self._aggregate_voice_code(
            voice_mean, enc_stats["voice_logvar"], k=voice_mean.shape[0], sample=False
        )

    def _aggregate_voice_code(self, voice_mean: torch.Tensor, voice_logvar: torch.Tensor,
                              k: int | None = None, sample: bool = True) -> torch.Tensor:
        """
        Fuse per-item Gaussian voice estimates (mu_i, sigma_i) into one distributional
        voice code (mean, spread) of shape (2 * voice_dim,).

        Aggregation is precision-weighted (w_i = 1/sigma_i^2): the fused mean is
        sum(w_i * z_i) / sum(w_i) with variance 1 / sum(w_i), so more enrollment
        samples or more confident samples lower the spread the decoder sees, and
        K=1 yields spread = sigma_1 instead of a degenerate 0.

        With sample=True (training) each z_i is a reparameterized draw
        mu_i + sigma_i * eps, which couples the predicted variance into the
        reconstruction loss so it can learn input-dependent uncertainty.
        With sample=False (enrollment / inference) the means are used directly.
        k=None draws K uniformly from 1..N (random enrollment size during training);
        pass k=N to use all items.
        """
        n = voice_mean.shape[0]
        if k is None:
            k = int(torch.randint(1, n + 1, (1,)).item())
        k = max(1, min(k, n))
        if k < n:
            idx = torch.randperm(n, device=voice_mean.device)[:k]
        else:
            # all items, in fixed order: keeps enrollment bit-deterministic
            idx = torch.arange(n, device=voice_mean.device)
        mu = voice_mean[idx]
        # clamp guards exp() against overflow/underflow if logvar drifts far from 0
        logvar = voice_logvar[idx].clamp(-20.0, 20.0)
        if sample:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            z = mu
        precision = torch.exp(-logvar)
        w_sum = precision.sum(dim=0)
        mean = (precision * z).sum(dim=0) / w_sum
        spread = torch.sqrt(1.0 / w_sum)
        return torch.cat([mean, spread], dim=-1)

    def _mask_phonemes(self, phoneme: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        BERT-style masking: mask_phoneme_prob of all phoneme tokens are replaced
        before being passed to the decoder. Of the masked tokens, 80% get the
        encoder's learnable MASK token, 10% get zeroes, and 10% get a random
        other token from the same sequence.
        Returns the masked phonemes and the (batch, time) bool mask of the
        selected positions, so the loss can be restricted to them.
        """
        batch_size, seq_len, phoneme_dim = phoneme.shape
        device = phoneme.device
        selected = torch.rand(batch_size, seq_len, device=device) < self.mask_phoneme_prob
        choice = torch.rand(batch_size, seq_len, device=device)
        use_mask_token = selected & (choice < 0.8)
        use_zeros = selected & (choice >= 0.8) & (choice < 0.9)
        use_random = selected & (choice >= 0.9)

        masked = phoneme
        mask_token = self.encoder.mask_token.expand(batch_size, seq_len, -1)
        masked = torch.where(use_mask_token.unsqueeze(-1), mask_token, masked)
        masked = torch.where(use_zeros.unsqueeze(-1), torch.zeros_like(masked), masked)
        rand_idx = torch.randint(0, seq_len, (batch_size, seq_len), device=device)
        random_tokens = torch.gather(phoneme, 1, rand_idx.unsqueeze(-1).expand(-1, -1, phoneme_dim))
        masked = torch.where(use_random.unsqueeze(-1), random_tokens, masked)
        return masked, selected

    def train_step(self, batch: torch.Tensor, voice_k: int | None = None, voice_code: torch.Tensor | None = None, mlm: bool = False):
        """
        mlm=True runs the BERT-style MLM pre-training stage: phoneme masking is
        enabled, only masked positions contribute to the reconstruction loss,
        and the adversarial loss is disabled. mlm=False (default) runs the main
        stage: no masking, the entire sequence contributes to the loss, and the
        adversarial loss term is enabled.
        """
        batch_size = batch.shape[0]
        _, phoneme, enc_stats = self.encoder(batch, return_stats=True)

        if voice_code is None:
            voice_code = self._aggregate_voice_code(
                enc_stats["voice_mean"], enc_stats["voice_logvar"], voice_k
            )
        voice_input = voice_code.unsqueeze(0).expand(batch_size, -1)

        rec_mask = None
        if mlm:
            phoneme, rec_mask = self._mask_phonemes(phoneme)

        decoded, _ = self.decoder(voice_input, phoneme)

        vae_loss_total, stats = self.loss(
            enc_stats["voice_mean"],
            enc_stats["voice_logvar"],
            enc_stats["phoneme_mean"],
            decoded,
            batch,
            enc_stats["vq_commitment"],
            enc_stats["vq_codebook"],
            enc_stats["vq_entropy"],
            rec_mask=rec_mask,
        )

        # Dataset-level codebook usage (EMA across steps) for monitoring.
        stats["usage_min"] = float(enc_stats["ema_usage"].min())
        stats["usage_max"] = float(enc_stats["ema_usage"].max())

        if mlm:
            # MLM pre-training stage: no adversarial loss, classifier untouched
            vae_loss_total.backward()
            stats["gn_enc"] = self._clip_grads(self.encoder)
            stats["gn_dec"] = self._clip_grads(self.decoder)
            self.encoder_optimizer.step()
            self.decoder_optimizer.step()
            self.encoder_optimizer.zero_grad()
            self.decoder_optimizer.zero_grad()
            return stats

        score_generator = self.classifier(decoded)
        gan_loss_decoder = torch.square(score_generator).mean()

        (vae_loss_total + self.gan_weight * gan_loss_decoder).backward()

        stats["gn_enc"] = self._clip_grads(self.encoder)
        stats["gn_dec"] = self._clip_grads(self.decoder)
        self.encoder_optimizer.step()
        self.decoder_optimizer.step()
        self.encoder_optimizer.zero_grad()
        self.decoder_optimizer.zero_grad()
        self.classifier_optimizer.zero_grad()

        score_real = self.classifier(batch)
        score_fake = self.classifier(decoded.detach())
        gan_loss_classifier = torch.square(score_real).mean() + torch.square(score_fake - 1).mean()
        gan_loss_classifier.backward()
        stats["gn_cls"] = self._clip_grads(self.classifier)
        self.classifier_optimizer.step()

        self.classifier_optimizer.zero_grad()

        stats["gan_d"] = gan_loss_decoder.detach().item()
        stats["gan_c"] = gan_loss_classifier.detach().item()

        return stats

if __name__ == "__main__":
    # test both training stages
    encoder = ESPERNetEncoder()
    decoder = ESPERNetDecoder()
    classifier = ESPERNetClassifier()
    encoder_optimizer = torch.optim.Adam(encoder.parameters())
    decoder_optimizer = torch.optim.Adam(decoder.parameters())
    classifier_optimizer = torch.optim.Adam(classifier.parameters())
    loss_module = ESPERNetLoss(phoneme_dim=encoder.phoneme_dim, voice_dim=encoder.voice_dim)
    scaffold = ESPERNetTrainingScaffold(encoder, decoder, classifier, encoder_optimizer, decoder_optimizer, classifier_optimizer, loss_module)
    batch = torch.randn(4, 256, 106)
    print("MLM stage:", scaffold.train_step(batch, mlm=True))
    print("Main stage:", scaffold.train_step(batch))
    # Gradient-path checks: the VQ entropy and codebook terms must be differentiable
    # and reach the codebook (both were detached no-ops before this change).
    _, _, enc_stats = encoder(batch, return_stats=True)
    print("vq_entropy requires_grad:", enc_stats["vq_entropy"].requires_grad)
    print("vq_codebook requires_grad:", enc_stats["vq_codebook"].requires_grad)
    (enc_stats["vq_commitment"] + enc_stats["vq_codebook"] + enc_stats["vq_entropy"]).backward()
    print("codebook grad present:", encoder.codebook.weight.grad is not None)
    print("reseeded dead entries:", encoder.reseed_dead_codes(batch))
    print("Training done!")

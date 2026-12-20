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

    def train_step(self, batch: torch.Tensor, mlm: bool = False):
        """
        mlm=True runs the BERT-style MLM pre-training stage: phoneme masking is
        enabled, only masked positions contribute to the reconstruction loss,
        and the adversarial loss is disabled. mlm=False (default) runs the main
        stage: no masking, the entire sequence contributes to the loss, and the
        adversarial loss term is enabled.
        """
        voice, phoneme, enc_stats = self.encoder(batch, return_stats=True)

        rec_mask = None
        if mlm:
            phoneme, rec_mask = self._mask_phonemes(phoneme)

        decoded, _ = self.decoder(voice, phoneme)

        loss_total, stats = self.loss(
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
            loss_total.backward()
            stats["gn_enc"] = self._clip_grads(self.encoder)
            stats["gn_dec"] = self._clip_grads(self.decoder)
            self.encoder_optimizer.step()
            self.decoder_optimizer.step()
            self.encoder_optimizer.zero_grad()
            self.decoder_optimizer.zero_grad()
            return stats

        score_generator = self.classifier(decoded)
        gan_loss_decoder = torch.square(score_generator).mean()

        (loss_total + self.gan_weight * gan_loss_decoder).backward()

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
    loss_module = ESPERNetLoss(phoneme_dim=encoder.phoneme_dim)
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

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
                 mask_phoneme_prob: float = 0.15):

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

    @torch.no_grad()
    def encode_voice_code(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of same-speaker samples into a single distributional voice code
        (mean, spread) of shape (2 * voice_dim,). Used for enrollment / inference.
        """
        _, _, enc_stats = self.encoder(batch, return_stats=True)
        voice_means = enc_stats["voice_mean"]
        mean = voice_means.mean(dim=0)
        spread = voice_means.std(dim=0, unbiased=False)
        return torch.cat([mean, spread], dim=-1)

    def _aggregate_voice_code(self, voice_mean: torch.Tensor, k: int | None) -> torch.Tensor:
        """
        Aggregate per-sample voice means into a distributional voice code (mean, spread).
        The batch holds augmentations of a single underlying sample, so any subset of it
        is a K-sample estimate of the same voice. k=None draws K uniformly from 1..N,
        which trains the decoder to degrade gracefully on small enrollment sets.
        """
        n = voice_mean.shape[0]
        if k is None:
            k = int(torch.randint(1, n + 1, (1,)).item())
        k = max(1, min(k, n))
        idx = torch.randperm(n, device=voice_mean.device)[:k]
        means = voice_mean[idx]
        mean = means.mean(dim=0)
        spread = means.std(dim=0, unbiased=False)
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
            voice_code = self._aggregate_voice_code(enc_stats["voice_mean"], voice_k)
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
            enc_stats["vq_entropy"],
            rec_mask=rec_mask,
        )

        if mlm:
            # MLM pre-training stage: no adversarial loss, classifier untouched
            vae_loss_total.backward()
            self.encoder_optimizer.step()
            self.decoder_optimizer.step()
            self.encoder_optimizer.zero_grad()
            self.decoder_optimizer.zero_grad()
            return stats

        score_generator = self.classifier(decoded)
        gan_loss_decoder = torch.square(score_generator).mean()

        (vae_loss_total + self.gan_weight * gan_loss_decoder).backward()

        self.encoder_optimizer.step()
        self.decoder_optimizer.step()
        self.encoder_optimizer.zero_grad()
        self.decoder_optimizer.zero_grad()
        self.classifier_optimizer.zero_grad()

        score_real = self.classifier(batch)
        score_fake = self.classifier(decoded.detach())
        gan_loss_classifier = torch.square(score_real).mean() + torch.square(score_fake - 1).mean()
        gan_loss_classifier.backward()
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
    print("Training done!")

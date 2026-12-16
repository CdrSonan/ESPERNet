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
                 gan_weight: float = 0.5):

        self.encoder = encoder
        self.decoder = decoder
        self.classifier = classifier
        self.encoder_optimizer = encoder_optimizer
        self.decoder_optimizer = decoder_optimizer
        self.classifier_optimizer = classifier_optimizer
        self.loss = loss
        self.gan_weight = gan_weight

    @torch.no_grad()
    def encode_voice_code(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of same-speaker samples into a single distributional voice code
        (mean, spread) of shape (2 * voice_dim,). Used for enrollment / inference.
        """
        _, _, _, enc_stats = self.encoder(
            batch,
            torch.zeros(batch.shape[0], device=batch.device),
            return_stats=True,
        )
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

    def train_step(self, batch: torch.Tensor, voice_k: int | None = None, voice_code: torch.Tensor | None = None):
        batch_size = batch.shape[0]
        _, pitch, phoneme, enc_stats = self.encoder(
            batch,
            torch.ones(batch_size, device=batch.device),
            return_stats=True,
        )

        if voice_code is None:
            voice_code = self._aggregate_voice_code(enc_stats["voice_mean"], voice_k)
        voice_input = voice_code.unsqueeze(0).expand(batch_size, -1)

        decoded = self.decoder(voice_input, pitch, phoneme)

        vae_loss_total, stats = self.loss(
            enc_stats["voice_mean"],
            enc_stats["voice_logvar"],
            enc_stats["phoneme_mean"],
            decoded,
            batch,
            enc_stats["vq_commitment"],
            enc_stats["vq_entropy"],
        )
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
    # test training step
    encoder = ESPERNetEncoder()
    decoder = ESPERNetDecoder()
    classifier = ESPERNetClassifier()
    encoder_optimizer = torch.optim.Adam(encoder.parameters())
    decoder_optimizer = torch.optim.Adam(decoder.parameters())
    classifier_optimizer = torch.optim.Adam(classifier.parameters())
    loss_module = ESPERNetLoss(phoneme_dim=encoder.phoneme_dim, voice_dim=encoder.voice_dim)
    scaffold = ESPERNetTrainingScaffold(encoder, decoder, classifier, encoder_optimizer, decoder_optimizer, classifier_optimizer, loss_module)
    batch = torch.randn(4, 256, 106)
    loss_stats = scaffold.train_step(batch)
    print(loss_stats)
    print("Training done!")

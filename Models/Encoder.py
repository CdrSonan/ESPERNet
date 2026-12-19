import torch
import torch.nn as nn
import torch.nn.functional as F

import Models.Common as Common

class ESPERNetEncoder(nn.Module):
    def __init__(self,
                 input_dim:int=106, # pitch (1) + voiced (33) + unvoiced (257/4=64) + noise envelope (8)
                 pitch_embed_dim: int=8,
                 pos_embed_dim: int=8,
                 max_ctx_size: int=4096,
                 model_dim: int=512,
                 voice_dim: int=64,
                 phoneme_dim: int=3,
                 voice_mean_path_width: int=16,
                 codebook_size: int = 32,
                 entropy_temperature: float = 1.0,
                 usage_ema_momentum: float = 0.95
                 ):
        super().__init__()
        self.input_dim = input_dim
        self.pitch_embed_dim = pitch_embed_dim
        self.pos_embed_dim = pos_embed_dim
        self.max_ctx_size = max_ctx_size
        self.model_dim = model_dim
        self.voice_dim = voice_dim
        self.phoneme_dim = phoneme_dim
        self.voice_mean_path_width = voice_mean_path_width
        self.codebook_size = codebook_size
        self.entropy_temperature = entropy_temperature
        self.usage_ema_momentum = usage_ema_momentum
        self.cls_token = nn.Parameter(torch.randn(1, 1, model_dim))
        # learnable MASK token for BERT-style phoneme masking in the training scaffold;
        # lives here so the encoder optimizer trains it
        self.mask_token = nn.Parameter(torch.randn(1, 1, phoneme_dim) * 0.02)
        self.pre_projector = nn.Linear(input_dim + pitch_embed_dim + pos_embed_dim - 1, model_dim)
        self.main_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(model_dim, 8, batch_first=True), num_layers=2)
        self.post_projector_voice = nn.Linear(model_dim, voice_dim * 2) # Multiplier 2 due to VAE prediction (mean + variance)
        # Phoneme path outputs a mean only: it is vector-quantized (straight-through),
        # so no Gaussian KL is applied to it.
        self.post_projector_phoneme = nn.Linear(model_dim, phoneme_dim)

        self.codebook = nn.Embedding(codebook_size, phoneme_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / codebook_size, 1.0 / codebook_size)
        # Hard usage counts since the last reset; drives dead-code reseeding.
        # persistent=False keeps old checkpoints loadable (strict load_state_dict)
        # and keeps the counter out of state_dicts; it restarts at zero on load.
        self.register_buffer("usage_counts", torch.zeros(codebook_size), persistent=False)
        # EMA of the soft assignment histogram across training steps; estimates
        # dataset-level codebook usage (each batch is a single utterance, so
        # per-batch histograms are per-utterance statistics). Initialized
        # uniform; same persistence rationale as usage_counts.
        self.register_buffer("ema_usage", torch.full((codebook_size,), 1.0 / codebook_size), persistent=False)

    def forward(self, x: torch.Tensor, return_stats: bool = False):
        assert x.ndim == 3, f"Input must be 3D (batch, time, channels). Got {x.ndim}D instead."
        assert x.shape[2] == self.input_dim, f"Expected input to have {self.input_dim} channels, got {x.shape[2]} instead."
        assert x.shape[1] <= self.max_ctx_size, f"Input sequence exceeds max context size. Expected <={self.max_ctx_size}, got {x.shape[1]} tokens."

        batch_size = x.shape[0]
        seq_len = x.shape[1]

        # Construct features tensor:
        # - spectral features (voiced and unvoiced power spectra plus the noise envelope;
        #   phases are not included since we are processing compressed ESPERAudio)
        # - sinusoidal pitch embedding
        # - sinusoidal position embedding
        pitch = x[..., 0]
        features = x[..., 1:]
        pitch_embedding = Common.pitch_embedding(pitch, size=self.pitch_embed_dim)
        pos_embedding = Common.position_embedding(batch_size, seq_len, self.max_ctx_size, self.pos_embed_dim)
        pos_embedding = pos_embedding.to(x.device)
        features = torch.cat([features, pitch_embedding, pos_embedding], dim=2)

        # project to transformer dimension
        features = self.pre_projector(features)

        # broadcast CLS token to batch size and add to sequence
        cls_token_expanded = self.cls_token.expand(batch_size, -1, -1)
        features = torch.cat([features, cls_token_expanded], dim=1)

        # run the main model
        features = self.main_encoder(features, mask=self.attn_mask(seq_len + 1, device=features.device), is_causal=False)
        #features = self.main_encoder(features)
        voice_features = features[:, -1, :]
        # "voice mean path": a subset of the voice feature is replaced with the mean of a corresponding subset of
        # phoneme features and itself. This gives the model an additional path to transfer information to the CLS token.
        voice_features[:, :self.voice_mean_path_width] = features[:, :, :self.voice_mean_path_width].mean(dim=1)
        phoneme_features = features[:, :-1, :]

        # project to the output sizes
        voice_features = self.post_projector_voice(voice_features)
        phoneme_mean = self.post_projector_phoneme(phoneme_features)
        voice_mean, voice_scale_raw = voice_features.chunk(2, dim=-1)

        # Remove the time-constant channel from the phoneme path. Anything that is constant
        # over the whole utterance (speaker identity, style) cannot survive this centering and
        # is therefore forced into the voice path, by construction rather than by loss tuning.
        phoneme_mean = phoneme_mean - phoneme_mean.mean(dim=1, keepdim=True)

        # vector quantization with straight-through estimator (no KL on this path)
        phoneme_flat = phoneme_mean.reshape(-1, self.phoneme_dim)
        distances = (phoneme_flat.unsqueeze(1) - self.codebook.weight.unsqueeze(0)).pow(2).sum(dim=2)
        indices = distances.argmin(dim=1)
        phoneme_quantized = self.codebook(indices).reshape(phoneme_mean.shape)
        phoneme = phoneme_mean + (phoneme_quantized - phoneme_mean).detach()

        # Track hard usage counts for dead-code reseeding (training-mode forwards
        # only, so eval-mode inference and ONNX export are unaffected).
        if self.training:
            with torch.no_grad():
                self.usage_counts += torch.bincount(indices, minlength=self.codebook_size).to(self.usage_counts.dtype)

        # VQ auxiliary losses, computed only when training or when stats are
        # requested (plain inference/export forwards skip them):
        # - commitment pulls encoder outputs toward the chosen codebook entry
        # - codebook loss pulls the chosen entries toward the encoder outputs;
        #   without it the codebook receives no gradient (the straight-through
        #   estimator detaches it) and stays frozen at its initialization
        # - usage entropy is -H(usage) over SOFT assignments (softmax of
        #   -distance / temperature), smoothed by an EMA across training steps.
        #   Each batch is a single utterance, so a per-batch histogram is a
        #   per-utterance statistic; the EMA estimates dataset-level usage.
        #   The hard one-hot histogram is non-differentiable and cannot train
        #   anything. Minimizing -H pushes dataset-level usage toward uniform.
        vq_commitment = vq_codebook = vq_entropy = None
        if self.training or return_stats:
            vq_commitment = F.mse_loss(phoneme_mean, phoneme_quantized.detach())
            vq_codebook = F.mse_loss(phoneme_quantized, phoneme_mean.detach())
            soft_assign = F.softmax(-distances / self.entropy_temperature, dim=1)
            batch_usage = soft_assign.mean(dim=0)
            if self.training:
                # Differentiable blend for the loss: the running EMA provides
                # cross-utterance context (detached), the current batch provides
                # the gradient path. The buffer then absorbs the current batch,
                # so the logged distribution is the one the loss just saw.
                ema_context = self.ema_usage.detach().clone()
                usage = (self.usage_ema_momentum * ema_context
                         + (1 - self.usage_ema_momentum) * batch_usage)
                with torch.no_grad():
                    self.ema_usage.mul_(self.usage_ema_momentum).add_(
                        batch_usage.detach(), alpha=1 - self.usage_ema_momentum)
            else:
                # Eval-mode reading of the running distribution (no update).
                usage = self.ema_usage
            vq_entropy = (usage * torch.log(usage.clamp_min(1e-8))).sum()

        voice_std = F.softplus(voice_scale_raw) + 1e-6
        voice_logvar = 2.0 * torch.log(voice_std)
        # The returned code is (mean, std): the same (mean, spread) shape the decoder
        # expects, so a single item wired straight through equals the K=1 aggregate.
        # Sampling happens outside the model (in the training scaffold).
        voice_code = torch.cat([voice_mean, voice_std], dim=1)
        if return_stats:
            return voice_code, phoneme, {
                "voice_mean": voice_mean,
                "voice_logvar": voice_logvar,
                "phoneme_mean": phoneme_mean,
                "vq_commitment": vq_commitment,
                "vq_codebook": vq_codebook,
                "vq_entropy": vq_entropy,
                "ema_usage": self.ema_usage,
            }
        return voice_code, phoneme

    @torch.no_grad()
    def reseed_dead_codes(self, x: torch.Tensor, min_count: int = 0) -> int:
        """
        Reseed codebook entries whose usage count since the last reset is <= min_count
        to the encoder outputs farthest from all current entries (greedy coverage of
        under-served regions), then reset the counts. Returns the number of reseeded
        entries. Call periodically during training with a recent batch; this extends
        the k-means initialization into an ongoing process.
        """
        was_training = self.training
        self.eval()
        _, _, stats = self.forward(x, return_stats=True)
        if was_training:
            self.train()
        phoneme_flat = stats["phoneme_mean"].reshape(-1, self.phoneme_dim)
        distances = (phoneme_flat.unsqueeze(1) - self.codebook.weight.unsqueeze(0)).pow(2).sum(dim=2)
        min_dist = distances.min(dim=1).values
        dead = (self.usage_counts <= min_count).nonzero(as_tuple=True)[0]
        n = min(dead.numel(), phoneme_flat.shape[0])
        if n == 0:
            return 0
        farthest = min_dist.topk(n).indices
        self.codebook.weight[dead[:n]] = phoneme_flat[farthest]
        self.usage_counts.zero_()
        return n

    @staticmethod
    def attn_mask(seq_len: int, win_size: int = 7, device: torch.device = torch.device("cpu")):
        # window radius on each side
        half = win_size // 2

        # positions 0 .. seq_len-1, last index is CLS
        idxs = torch.arange(seq_len, device=device)

        # pairwise distance |i - j|
        dist = (idxs[None, :] - idxs[:, None]).abs()

        # base mask: allow only positions within window
        mask = dist > half  # True = masked

        # last token (CLS) can attend to all -> clear its row
        mask[-1, :] = False

        return mask

if __name__ == "__main__":
    model = ESPERNetEncoder()
    print(model)
    # print the number of model parameters
    params = 0
    for p in model.parameters():
        params += p.numel()
    print(f"Number of parameters: {params:,}")
    # test inference
    model.eval()
    data = torch.randn(4, 1024, 106)
    u, v = model(data)
    print(u.shape, v.shape)
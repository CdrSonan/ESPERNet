import torch
import torch.nn as nn

import Models.Common as Common

class ESPERNetDecoder(nn.Module):
    def __init__(self,
                 output_dim:int=106, # pitch (1) + voiced (33) + unvoiced (257/4=64) + noise envelope (8)
                 pos_embed_dim:int=8,
                 max_ctx_size:int=4096,
                 model_dim:int=512,
                 voice_dim:int=64,
                 phoneme_dim:int=3
                 ):
        super().__init__()
        self.output_dim = output_dim
        self.pos_embed_dim = pos_embed_dim
        self.max_ctx_size = max_ctx_size
        self.model_dim = model_dim
        self.voice_dim = voice_dim
        # voice input is a distributional code: (mean, spread) over an enrollment set -> 2 * voice_dim
        self.voice_code_dim = 2 * voice_dim
        self.phoneme_dim = phoneme_dim
        self.pre_projector = nn.Linear(phoneme_dim + pos_embed_dim, model_dim)
        self.voice_projector = nn.Linear(self.voice_code_dim, model_dim)
        self.main_decoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(model_dim, 8, batch_first=True), num_layers=4)
        self.post_projector = nn.Linear(model_dim, output_dim - 1)

    def forward(self, voice_code: torch.Tensor, phoneme: torch.Tensor):
        assert voice_code.ndim == 2, f"Voice code must be 2D (batch, channels). Got {voice_code.ndim}D instead."
        assert phoneme.ndim == 3, f"Phoneme features must be 3D (batch, time, channels). Got {phoneme.ndim}D instead."
        assert voice_code.shape[1] == self.voice_code_dim, f"Expected voice code to have {self.voice_code_dim} channels (mean + spread), got {voice_code.shape[1]} instead."
        assert phoneme.shape[2] == self.phoneme_dim, f"Expected phoneme features to have {self.phoneme_dim} channels, got {phoneme.shape[2]} instead."
        assert voice_code.shape[0] == phoneme.shape[0], f"Batch size mismatch between voice and phoneme features: Got {voice_code.shape[0]} and {phoneme.shape[0]}."
        assert voice_code.device == phoneme.device, f"Expected voice and phoneme features to be on the same device: Got {voice_code.device} and {phoneme.device}"
        assert phoneme.shape[1] + 1 <= self.max_ctx_size, f"Input sequence exceeds max context size. Expected <={self.max_ctx_size - 1}, got {phoneme.shape[1]} tokens (plus one voice token)."

        batch_size = phoneme.shape[0]
        seq_len = phoneme.shape[1]
        # the voice code is appended as an extra token, so the sequence grows by one
        pos_embedding = Common.position_embedding(batch_size, seq_len, self.max_ctx_size, self.pos_embed_dim)
        pos_embedding = pos_embedding.to(phoneme.device)
        features = torch.cat([phoneme, pos_embedding], dim=2)
        features = self.pre_projector(features)
        voice_token = self.voice_projector(voice_code.unsqueeze(1))
        features = torch.cat([features, voice_token], dim=1)

        # Create causal mask for autoregressive decoding
        #causal_mask = torch.triu(torch.ones(seq_len + 1, seq_len + 1, dtype=torch.bool, device=features.device), diagonal=1)
        #features = self.main_decoder(features, mask=causal_mask)
        features = self.main_decoder(features)
        output = self.post_projector(features[:, :-1, :])
        output = torch.cat([torch.zeros_like(output[:, :, 0, None]), output], dim=2)
        return output, features[:, -1, :]

if __name__ == "__main__":
    model = ESPERNetDecoder()
    print(model)
    # print the number of model parameters
    params = 0
    for p in model.parameters():
        params += p.numel()
    print(f"Number of parameters: {params:,}")
    # test inference
    model.eval()
    vo = torch.randn(1, 128)
    ph = torch.randn(1, 1024, 3)
    x, v = model(vo, ph)
    print(x.shape, v.shape)

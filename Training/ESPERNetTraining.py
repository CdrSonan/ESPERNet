import os
from datetime import datetime
from itertools import islice

import torch
from tqdm import tqdm
from sklearn.cluster import KMeans

from Models.Classifier import ESPERNetClassifier
from Models.Decoder import ESPERNetDecoder
from Models.Encoder import ESPERNetEncoder
from Training.Loss_Module import ESPERNetLoss
from Training.StreamingDataset import EsperServerDataset
from Training.Training_Scaffold import ESPERNetTrainingScaffold

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Log every step to a file; mirror to the console every 50 steps (tqdm.write keeps
# the progress bar intact). One log file per run, line-buffered so a crash keeps data.
os.makedirs("./logs", exist_ok=True)
log_file = open(f"./logs/train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log", "a", buffering=1)


def log(message: str, console: bool = True):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
    log_file.write(line + "\n")
    if console:
        tqdm.write(line)

encoder = ESPERNetEncoder().to(device)
decoder = ESPERNetDecoder().to(device)
classifier = ESPERNetClassifier().to(device)

encoder_optimizer = torch.optim.NAdam(encoder.parameters(), lr=1e-4)
decoder_optimizer = torch.optim.NAdam(decoder.parameters(), lr=1e-4)
classifier_optimizer = torch.optim.NAdam(classifier.parameters(), lr=1e-5)
loss_module = ESPERNetLoss(phoneme_dim=encoder.phoneme_dim, voice_dim=encoder.voice_dim)
scaffold = ESPERNetTrainingScaffold(encoder,
                                    decoder,
                                    classifier,
                                    encoder_optimizer,
                                    decoder_optimizer,
                                    classifier_optimizer,
                                    loss_module)

dataset = EsperServerDataset(address="tcp://192.168.1.100:5555")
length = len(dataset)
length_calibrate = min(1000, length)
reseed_every = 2000  # steps between dead-code reseeds; 0 disables reseeding

log(f"device={device} dataset_length={length} codebook_size={encoder.codebook_size} "
    f"phoneme_dim={encoder.phoneme_dim} voice_dim={encoder.voice_dim} "
    f"entropy_temperature={encoder.entropy_temperature} "
    f"usage_ema_momentum={encoder.usage_ema_momentum}")
log(f"lrs: encoder={encoder_optimizer.defaults['lr']} decoder={decoder_optimizer.defaults['lr']} "
    f"classifier={classifier_optimizer.defaults['lr']} | grad_clip={scaffold.max_grad_norm} "
    f"mask_prob={scaffold.mask_phoneme_prob} gan_weight={scaffold.gan_weight} "
    f"reseed_every={reseed_every}")
log(f"loss weights: rec={loss_module.lambda_rec} inv={loss_module.lambda_inv} kl={loss_module.lambda_kl} "
    f"cov={loss_module.lambda_cov} vq_commit={loss_module.lambda_vq_commit} "
    f"vq_codebook={loss_module.lambda_vq_codebook} vq_entropy={loss_module.lambda_vq_entropy} "
    f"free_bits={loss_module.free_bits}")

def save_checkpoint(counter):
    torch.save(encoder.state_dict(), f"./ESPERNetEncoder-{counter}.pth")
    torch.save(decoder.state_dict(), f"./ESPERNetDecoder-{counter}.pth")
    torch.save(classifier.state_dict(), f"./ESPERNetClassifier-{counter}.pth")
    torch.save(encoder_optimizer.state_dict(), f"./ESPERNetEncoderOptimizer-{counter}.pth")
    torch.save(decoder_optimizer.state_dict(), f"./ESPERNetDecoderOptimizer-{counter}.pth")
    torch.save(classifier_optimizer.state_dict(), f"./ESPERNetClassifierOptimizer-{counter}.pth")

# Phase 1: initialize the codebook with k-means over phoneme means.
# During training the codebook keeps diversifying via the codebook loss, the
# differentiable usage-entropy loss, and periodic dead-code reseeding
# (reseed_every, see the stage loop below).
phoneme_samples = None
with torch.no_grad():
    for i, sample in enumerate(tqdm(dataset, total=length_calibrate)):
        batch = sample.to(device)
        _, _, enc_stats = encoder(batch, return_stats=True)
        phoneme_flat = enc_stats["phoneme_mean"].detach().to(torch.device("cpu")).reshape(-1, encoder.phoneme_dim)
        if phoneme_samples is None:
            phoneme_samples = phoneme_flat
        else:
            phoneme_samples = torch.cat([phoneme_samples, phoneme_flat], dim=0)
        if i + 1 >= length_calibrate:
            break
log(f"k-means codebook init over {phoneme_samples.shape[0]} frames from {length_calibrate} utterances")
kmeans = KMeans(n_clusters=encoder.codebook_size, random_state=0)
kmeans.fit(phoneme_samples.numpy())
encoder.codebook.weight.data = torch.from_numpy(kmeans.cluster_centers_).float().to(device)
encoder.usage_counts.zero_()  # discard counts accumulated during calibration
encoder.ema_usage.fill_(1.0 / encoder.codebook_size)  # calibration ran against the random pre-k-means codebook
log(f"codebook initialized:\n{kmeans.cluster_centers_}")

# Phase 2: two-stage training. The phoneme path is pure VQ (no KL to anneal) and the
# voice path carries the only KL. The scaffold draws a random enrollment size K per
# step for the distributional voice code. The dataset is an infinite stream, so each
# stage is bounded by an explicit step count:
# - Stage 1 "MLM pre-training": BERT-style masking on, reconstruction loss only on
#   masked positions, adversarial loss disabled.
# - Stage 2 "main training": masking off, the entire sequence contributes to the
#   loss, adversarial loss enabled.
mlm_steps = length
main_steps = length

counter = 0
for stage, num_steps, mlm in [("MLM pre-training", mlm_steps, True), ("main training", main_steps, False)]:
    log(f"Starting stage: {stage} ({num_steps} steps)")
    for sample in tqdm(islice(dataset, num_steps), total=num_steps):
        batch = sample.to(device)
        loss_stats = scaffold.train_step(batch, mlm=mlm)
        counter += 1
        log(f"step {counter} [{stage}] {loss_stats}", console=(counter % 50 == 0))
        if reseed_every and counter % reseed_every == 0:
            n_reseeded = encoder.reseed_dead_codes(batch)
            log(f"reseeded {n_reseeded} dead codebook entries at step {counter}")
        if counter % 5000 == 0:
            save_checkpoint(counter)
            log(f"checkpoint saved at step {counter}")

save_checkpoint(counter)
log(f"training complete at step {counter}; final checkpoint saved")
log_file.close()

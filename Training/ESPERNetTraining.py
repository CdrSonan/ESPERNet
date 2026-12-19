import torch
from itertools import islice
from tqdm import tqdm
from sklearn.cluster import KMeans

from Models.Classifier import ESPERNetClassifier
from Models.Decoder import ESPERNetDecoder
from Models.Encoder import ESPERNetEncoder
from Training.Loss_Module import ESPERNetLoss
from Training.StreamingDataset import EsperServerDataset
from Training.Training_Scaffold import ESPERNetTrainingScaffold

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

def save_checkpoint(counter):
    torch.save(encoder.state_dict(), f"./ESPERNetEncoder-{counter}.pth")
    torch.save(decoder.state_dict(), f"./ESPERNetDecoder-{counter}.pth")
    torch.save(classifier.state_dict(), f"./ESPERNetClassifier-{counter}.pth")
    torch.save(encoder_optimizer.state_dict(), f"./ESPERNetEncoderOptimizer-{counter}.pth")
    torch.save(decoder_optimizer.state_dict(), f"./ESPERNetDecoderOptimizer-{counter}.pth")
    torch.save(classifier_optimizer.state_dict(), f"./ESPERNetClassifierOptimizer-{counter}.pth")

# Phase 1: initialize the codebook with k-means over phoneme means.
# This is only an initialization; the usage-entropy loss keeps the codebook
# diverse during training, so no scheduling is required.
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
kmeans = KMeans(n_clusters=encoder.codebook_size, random_state=0)
kmeans.fit(phoneme_samples.numpy())
print(kmeans.cluster_centers_)
encoder.codebook.weight.data = torch.from_numpy(kmeans.cluster_centers_).float().to(device)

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
    print(f"Starting stage: {stage} ({num_steps} steps)")
    for sample in tqdm(islice(dataset, num_steps), total=num_steps):
        batch = sample.to(device)
        loss_stats = scaffold.train_step(batch, mlm=mlm)
        counter += 1
        if counter % 50 == 0:
            print(loss_stats)
        if counter % 5000 == 0:
            save_checkpoint(counter)

save_checkpoint(counter)

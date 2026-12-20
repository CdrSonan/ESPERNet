"""
Smoke test: run the dataset and the training scaffold against the mock ZeroMQ
server. Run from the repo root:

    PYTHONPATH=. python3 Training/test_mock_server.py
"""

import socket

import torch

from Models.Classifier import ESPERNetClassifier
from Models.Decoder import ESPERNetDecoder
from Models.Encoder import ESPERNetEncoder
from Training.Loss_Module import ESPERNetLoss
from Training.MockEsperServer import MockEsperServer
from Training.StreamingDataset import EsperServerDataset
from Training.Training_Scaffold import ESPERNetTrainingScaffold


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def main() -> None:
    torch.manual_seed(0)
    address = f"tcp://127.0.0.1:{free_port()}"
    server = MockEsperServer(address=address, n_samples=100, seed=0,
                             min_frames=64, max_frames=256)
    server.start_in_thread()

    dataset = EsperServerDataset(address=address, n_augs=2)
    try:
        # sample request before config must raise (mirrors the real server);
        # must run before any client sends the cfg handshake, since the
        # server's config state is global, like the real C# server
        fresh = EsperServerDataset(address=address, n_augs=2)
        try:
            fresh._ensure_connected()
            fresh._send_and_recv("", is_meta=False)
            raise AssertionError("expected RuntimeError for sample before config")
        except RuntimeError as e:
            assert "before config" in str(e)
        finally:
            fresh.close()

        assert len(dataset) == 100, len(dataset)
        batch = next(iter(dataset))
        assert batch.shape[0] == 3, batch.shape  # base + 2 augmentations
        assert batch.shape[2] == 106, batch.shape
        assert 64 <= batch.shape[1] <= 256, batch.shape
        assert torch.isfinite(batch).all()
        print("dataset batch:", tuple(batch.shape))

        encoder = ESPERNetEncoder()
        decoder = ESPERNetDecoder()
        classifier = ESPERNetClassifier()
        scaffold = ESPERNetTrainingScaffold(
            encoder, decoder, classifier,
            torch.optim.Adam(encoder.parameters()),
            torch.optim.Adam(decoder.parameters()),
            torch.optim.Adam(classifier.parameters()),
            ESPERNetLoss(phoneme_dim=encoder.phoneme_dim, voice_dim=encoder.voice_dim),
        )
        stats_mlm = scaffold.train_step(batch, mlm=True)
        stats_main = scaffold.train_step(batch)
        assert "gan_d" not in stats_mlm and "gan_d" in stats_main
        print("MLM step:", {k: round(v, 4) for k, v in stats_mlm.items()})
        print("Main step:", {k: round(v, 4) for k, v in stats_main.items()})
    finally:
        dataset.close()
        server.stop()

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()

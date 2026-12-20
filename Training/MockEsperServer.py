"""
Mock ZeroMQ server speaking the EsperServerDataset protocol, for testing the
Python training code without the C# EspDataStreamer.

Protocol (REQ/REP), mirroring EspDataStreamer/Program.cs:
  - "cfg <NVoiced> <NUnvoiced> <StepSize> <TempComp> <SpecComp> <Smoothing>
     <ExpectedPitch> <NAugs> <NEnvelope>" -> "config received"
  - "length" -> number of available samples, as a string
  - "exit" -> "exit received", then the server stops
  - anything else -> one training sample: NAugs+1 concatenated compressed
    ESPER audio blobs (base + augmentations), as synthetic random data

The blob layout matches Training/EspDeserializer.py (file standard 13):
uint32 fileStandard, uint8 isCompressed, uint16 nVoiced, uint16 nUnvoiced,
int32 stepSize, int32 tempComp, int32 specComp, uint16 nEnvelope,
int32 length, int32 compressedLength, then float32 frame data.

Note: the Python deserializer only works with tempComp=1 (its frame reshape
requires compressedLength == length), so the mock warns if a client configures
anything else.

Usage:
    python -m Training.MockEsperServer [--address tcp://*:5555] [--samples 1000]
"""

import argparse
import struct
import threading

import numpy as np
import zmq


def make_blob(frames: np.ndarray, n_voiced: int, n_unvoiced: int, step_size: int,
              temp_comp: int, spec_comp: int, n_envelope: int,
              file_standard: int = 13) -> bytes:
    """Serialize one synthetic compressed ESPER audio blob (file standard 13)."""
    length = frames.shape[0]
    header = struct.pack(
        "<IBHHiiiHii",
        file_standard, 1, n_voiced, n_unvoiced, step_size,
        temp_comp, spec_comp, n_envelope, length, length // temp_comp,
    )
    return header + frames.astype("<f4").tobytes()


class MockEsperServer:
    def __init__(self, address: str = "tcp://127.0.0.1:5555", n_samples: int = 1000,
                 seed: int = 0, min_frames: int = 64, max_frames: int = 1024):
        self.address = address
        self.n_samples = n_samples
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.rng = np.random.default_rng(seed)
        self.config = None  # set by the cfg handshake; mirrors the client's config
        self.ready = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    def _parse_cfg(self, text: str) -> None:
        parts = text.split()
        # cfg n_voiced n_unvoiced step_size temp_comp spec_comp smoothing expected_pitch n_augs n_envelope
        self.config = {
            "n_voiced": int(parts[1]),
            "n_unvoiced": int(parts[2]),
            "step_size": int(parts[3]),
            "temp_comp": int(parts[4]),
            "spec_comp": int(parts[5]),
            "n_augs": int(parts[8]),
            "n_envelope": int(parts[9]),
        }
        if self.config["temp_comp"] != 1:
            print("WARNING: tempComp != 1 - the Python deserializer cannot read "
                  "temporally compressed blobs (its frame reshape requires "
                  "compressedLength == length). The client will fail.")

    def _make_sample(self) -> bytes:
        cfg = self.config
        frame_size = 1 + cfg["n_voiced"] + cfg["n_unvoiced"] // cfg["spec_comp"] + cfg["n_envelope"]
        blobs = []
        for _ in range(cfg["n_augs"] + 1):
            length = int(self.rng.integers(self.min_frames, self.max_frames + 1))
            frames = self.rng.standard_normal((length, frame_size)).astype(np.float32)
            # pitch channel: keep values in a plausible positive range
            frames[:, 0] = self.rng.uniform(80.0, 400.0, length)
            blobs.append(make_blob(frames, cfg["n_voiced"], cfg["n_unvoiced"],
                                   cfg["step_size"], cfg["temp_comp"],
                                   cfg["spec_comp"], cfg["n_envelope"]))
        return b"".join(blobs)

    def _reply_for(self, message: bytes):
        """Returns (reply bytes, should_stop)."""
        text = message.decode(errors="replace")
        if text.startswith("cfg "):
            self._parse_cfg(text)
            return b"config received", False
        if text == "length":
            return str(self.n_samples).encode(), False
        if text == "exit":
            return b"exit received", True
        if self.config is None:
            return b"ERROR: received sample request before config", False
        return self._make_sample(), False

    def serve_forever(self) -> None:
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.RCVTIMEO, 200)  # so stop() is noticed promptly
        socket.bind(self.address)
        self.ready.set()
        try:
            while not self._stop.is_set():
                try:
                    message = socket.recv()
                except zmq.Again:
                    continue
                reply, should_stop = self._reply_for(message)
                socket.send(reply)
                if should_stop:
                    break
        finally:
            socket.close()
            context.term()

    def start_in_thread(self) -> None:
        """Start serving in a daemon thread; returns once the socket is bound."""
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        if not self.ready.wait(timeout=10):
            raise RuntimeError("mock server did not bind within 10s")

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mock ESPER ZeroMQ data server")
    parser.add_argument("--address", default="tcp://*:5555")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-frames", type=int, default=64)
    parser.add_argument("--max-frames", type=int, default=1024)
    args = parser.parse_args()

    server = MockEsperServer(address=args.address, n_samples=args.samples, seed=args.seed,
                             min_frames=args.min_frames, max_frames=args.max_frames)
    print(f"Mock ESPER server listening on {args.address} ({args.samples} samples, "
          f"{args.min_frames}-{args.max_frames} frames)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

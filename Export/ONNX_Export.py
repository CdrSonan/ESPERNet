from pathlib import Path

import torch

from Models.Classifier import ESPERNetClassifier
from Models.Decoder import ESPERNetDecoder
from Models.Encoder import ESPERNetEncoder

encoder = ESPERNetEncoder().eval()
decoder = ESPERNetDecoder().eval()
classifier = ESPERNetClassifier().eval()

encoder.load_state_dict(torch.load("../Weights/ESPERNetEncoder-30000.pth", map_location="cpu"))
decoder.load_state_dict(torch.load("../Weights/ESPERNetDecoder-30000.pth", map_location="cpu"))
classifier.load_state_dict(torch.load("../Weights/ESPERNetClassifier-30000.pth", map_location="cpu"))

encoder_path = Path("../Weights/ESPERNetEncoder-30000.onnx")
decoder_path = Path("../Weights/ESPERNetDecoder-30000.onnx")
classifier_path = Path("../Weights/ESPERNetClassifier-30000.onnx")
# Example inputs use batch size 2 on purpose: torch.export specializes any
# dynamic dimension whose example value is 0 or 1, which would pin the exported
# models to batch size 1. The exported graphs accept any batch size at runtime.
encoder_input = (torch.randn(2, 1024, 106),)
decoder_input = (torch.randn(2, 128), torch.randn(2, 1024, 3))
classifier_input = (torch.randn(2, 1024, 106),)

batch_size = torch.export.Dim("batch_size")
seq_len = torch.export.Dim("seq_len")

torch.onnx.export(
    encoder,
    encoder_input,
    encoder_path,
    input_names=["ESPERAudio"],
    output_names=["voice_code", "phoneme"],
    dynamic_shapes={"x": {0: batch_size, 1:seq_len}},
    export_params=True,
    do_constant_folding=False,
    external_data=False,
    opset_version=21
)
torch.onnx.export(
    decoder,
    decoder_input,
    decoder_path,
    input_names=["voice_code", "phoneme"],
    output_names=["ESPERAudio", "voice_token"],
    dynamic_shapes={"voice_code": {0: batch_size}, "phoneme": {0: batch_size, 1:seq_len}},
    export_params=True,
    do_constant_folding=False,
    external_data=False,
    opset_version=21
)
torch.onnx.export(
    classifier,
    classifier_input,
    classifier_path,
    input_names=["ESPERAudio"],
    output_names=["score"],
    dynamic_shapes={"x": {0: batch_size, 1:seq_len}},
    export_params=True,
    do_constant_folding=False,
    external_data=False,
    opset_version=21
)
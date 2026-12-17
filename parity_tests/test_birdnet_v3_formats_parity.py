"""BirdNET V3: the CoreML and OpenVINO formats vs the TorchScript format

`BirdNET_V3(format=...)` runs the same model from different files: the
TorchScript checkpoint ("torch", the reference here: it is what upstream's `birdnet`
"pt" backend runs, see test_birdnet_v3_parity.py), the CoreML package ("coreml"),
the FP32 ONNX file with ONNX Runtime ("onnx") or OpenVINO ("openvino"), and the
FP32 TFLite file ("tflite"). This checks that the formats
give the same scores and embeddings on the same audio and resampler.

Requires: pip install coremltools onnxruntime ai-edge-litert openvino  (a format whose package is missing,
or CoreML on a machine that is not macOS, is skipped)

Measured agreement vs format="torch" (BMZ 0.14.2+, macOS arm64 / Apple M5,
openvino 2026.5, coremltools 9.0, onnxruntime 1.32, ai-edge-litert 2.2), max |diff|
over all clips and classes, on every test recording (incl. clipped, silent, stereo):
    coreml:   sigmoid scores 3e-5, embeddings 1e-4; top-1 identical
    onnx:     sigmoid scores 2e-5, embeddings 1e-4; top-1 identical
    tflite:   sigmoid scores 2e-5; top-1 identical
    openvino: sigmoid scores 2e-4, embeddings 1e-3 (after the fix described below)
OpenVINO: with OpenVINO's defaults (dynamic batch size, float16 inference on Apple
silicon) scores were up to 0.2 off (0.87 on clipped audio, 3 scores crossing 0.5,
top-1 changed in 1 of 4 clips; silent audio: all embeddings different). Two causes,
found by comparing the output of every layer with ONNX Runtime:
 1. float16 inference: the log-spectrogram front end inside the model amplifies float16
    rounding (relative error 5e-4 in the first layer, 1e-2 in the spectrogram).
 2. a dynamic batch size: OpenVINO computes the output width of the model's stride-2
    convolutions as 10 instead of 9 (the model pads dynamically from the input shape),
    which changes every later layer.
BMZ therefore compiles the model with float32 precision and a fixed input shape per
batch size; then OpenVINO matches torch to 1e-5.
"""

import sys

import numpy as np
import pytest

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    assert_same_top_k,
    record_score_diffs,
)

AUDIO_KEYS = (
    "native_32k",
    "dc_offset",
    "resampled_48k",
    "resampled_44k1",
    "resampled_22k05",
) + CORNER_CASES

# format: (score atol, embedding atol); the sigmoid is inside the model, so
# scores are probabilities
TOLERANCES = {
    "coreml": (1e-4, 1e-3),
    "onnx": (1e-4, 1e-3),
    "tflite": (1e-4, 1e-3),
    "openvino": (1e-4, 1e-3),
}
# top-k classes that must match exactly (near-tied scores swap order)
TOP_K = {"coreml": 5, "onnx": 5, "tflite": 5, "openvino": 5}


def _load(fmt):
    from bioacoustics_model_zoo import BirdNET_V3

    if fmt == "coreml":
        pytest.importorskip("coremltools", reason="coremltools not installed")
        if sys.platform != "darwin":
            pytest.skip("CoreML runs on macOS only")
    else:
        package = {
            "onnx": "onnxruntime",
            "tflite": "ai_edge_litert",
            "openvino": "openvino",
        }[fmt]
        pytest.importorskip(package, reason=f"{package} not installed")
    return BirdNET_V3(format=fmt)


@pytest.fixture(scope="module")
def torch_model():
    from bioacoustics_model_zoo import BirdNET_V3

    return BirdNET_V3(format="torch")


@pytest.fixture(
    scope="module",
    params=["coreml", "onnx", "tflite", "openvino"],
)
def fmt_model(request):
    return request.param, _load(request.param)


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_format_matches_torch(torch_model, fmt_model, audio_files, audio_key):
    fmt, model = fmt_model
    score_atol, emb_atol = TOLERANCES[fmt]
    path = audio_files[audio_key]
    ref_scores = torch_model.predict([path], activation_layer=None, progress_bar=False)
    ref_emb = torch_model.embed([path], progress_bar=False)
    scores = model.predict([path], activation_layer=None, progress_bar=False)
    emb = model.embed([path], progress_bar=False)

    record_score_diffs(
        f"BirdNET_V3 {fmt} vs torch",
        audio_key,
        scores.values,
        ref_scores.values,
        "sigmoid",
    )
    assert_allclose_report(
        scores.values, ref_scores.values, atol=score_atol, name="scores"
    )
    assert_allclose_report(emb.values, ref_emb.values, atol=emb_atol, name="embeddings")
    if audio_key != "silence":  # near-tied scores; order is not meaningful
        assert_same_top_k(scores.values, ref_scores.values, k=TOP_K[fmt])

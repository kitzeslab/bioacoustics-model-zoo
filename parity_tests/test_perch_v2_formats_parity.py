"""Perch v2: the onnx, litert and coreml formats vs the tensorflow format

`Perch2(format=...)` runs the same model from different files: the Kaggle
SavedModel ("tensorflow", the reference here: upstream's own pipeline is checked
in test_perch_v2_parity.py), ONNX files with ONNX Runtime ("onnx"), the TFLite
file ("litert") and a CoreML conversion with an FP16 network ("coreml"). This
checks that the formats give the same logits and embeddings on the same audio and
the same BMZ preprocessing.

Requires: pip install tensorflow kagglehub onnxruntime ai-edge-litert coremltools
(a format whose package is missing is skipped). CoreML needs a converted model:
it is downloaded from perch_v2.PERCH2_COREML_HF_HANDLE, or PERCH2_COREML_PATH can
point to a local .mlpackage (benchmarking/export_perch2_coreml.py).

Tolerances are max |diff| of logits / embeddings over all clips. The onnx and
litert values are the agreement with upstream measured in
test_perch_v2_onnx_parity.py. Measured agreement with tensorflow (Apple M5,
macOS arm64), max |diff| of logits over all test recordings: onnx 1.3e-4
(1.2e-3 at 22.05 kHz), litert 2.4e-4, coreml 0.03 (sigmoid 0.007; FP16 network);
top-5 classes identical. The coreml embedding tolerance is provisional.
"""

import importlib.util
import os

import pytest

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    assert_same_top_k,
    record_score_diffs,
)

pytest.importorskip("tensorflow", reason="tensorflow not installed")
pytest.importorskip("kagglehub", reason="kagglehub not installed")

AUDIO_KEYS = (
    "native_32k",
    "dc_offset",
    "resampled_48k",
    "resampled_44k1",
    "resampled_22k05",
) + CORNER_CASES

# format: (logit atol, embedding atol)
TOLERANCES = {
    "onnx": (5e-3, 2e-4),
    "litert": (5e-3, 2e-4),
    "coreml": (0.05, 0.05),  # FP16 network (embedding tolerance provisional)
}
PACKAGES = {"onnx": "onnxruntime", "litert": "ai_edge_litert", "coreml": "coremltools"}


@pytest.fixture(scope="module")
def reference():
    from bioacoustics_model_zoo import Perch2

    return Perch2(format="tensorflow", device="cpu")


@pytest.fixture(scope="module", params=list(TOLERANCES))
def bmz_model(request):
    from bioacoustics_model_zoo import Perch2, perch_v2

    fmt = request.param
    if importlib.util.find_spec(PACKAGES[fmt]) is None:
        pytest.skip(f"{PACKAGES[fmt]} not installed")
    kwargs = {}
    if fmt == "coreml":
        kwargs["coreml_path"] = os.environ.get("PERCH2_COREML_PATH")
        if (
            kwargs["coreml_path"] is None
            and perch_v2.PERCH2_COREML_HF_HANDLE["revision"] is None
        ):
            pytest.skip("no CoreML model: set PERCH2_COREML_PATH")
    model = Perch2(format=fmt, **kwargs)
    model.fmt = fmt
    return model


def test_same_classes_and_framing(reference, bmz_model):
    assert list(bmz_model.classes) == list(reference.classes)
    assert bmz_model.sample_duration == reference.sample_duration
    assert bmz_model.sample_rate == reference.sample_rate


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_logits_and_embeddings_match(reference, bmz_model, audio_files, audio_key):
    path = audio_files[audio_key]
    logit_atol, emb_atol = TOLERANCES[bmz_model.fmt]

    ref = reference.forward([path], targets=("label", "embedding"), progress_bar=False)
    out = bmz_model.forward([path], targets=("label", "embedding"), progress_bar=False)

    assert ref["label"].index.equals(out["label"].index)
    assert_allclose_report(
        out["embedding"].values,
        ref["embedding"].values,
        atol=emb_atol,
        name="embeddings",
    )
    record_score_diffs(
        f"Perch2 {bmz_model.fmt} vs tensorflow",
        audio_key,
        out["label"].values,
        ref["label"].values,
        "logit",
    )
    assert_allclose_report(
        out["label"].values, ref["label"].values, atol=logit_atol, name="logits"
    )
    if audio_key != "silence":  # near-tied scores; order is not meaningful
        assert_same_top_k(out["label"].values, ref["label"].values, k=5)

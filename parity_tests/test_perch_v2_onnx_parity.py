"""Perch v2 ONNX: BMZ `Perch2(format="onnx")` vs Google's reference pipeline in `perch_hoplite`

Upstream reference: perch_hoplite.zoo with the Kaggle SavedModel, as in
test_perch_v2_parity.py (see that module for upstream's preprocessing):

    model = perch_hoplite.zoo.model_configs.load_model_by_name("perch_v2")
    outputs = model.embed(perch_hoplite.audio_io.load_audio(path, 32000))

BMZ runs ONNX conversions of Perch v2 with onnxruntime: perch_v2.onnx and
perch_v2_no_dft.onnx (Hugging Face justinchuby/Perch-onnx) for the full model,
and the embedding-only (headless) versions from sammlapp/Perch_v2_headless.
Each of the four checkpoints is tested, so this checks both the conversions
and BMZ's preprocessing.

Requires: pip install perch-hoplite onnxruntime (perch-hoplite needs tensorflow)

Known differences:
- BMZ also returns the trailing partial clip (zero-padded); upstream drops it.
  Only the clips that both produce are compared.
- Stereo: upstream cannot process it; the test gives upstream BMZ's mono mix.
- Before 2026-12, Perch2ONNX resampled with OpenSoundscape's default soxr_hq
  rather than polyphase (embeddings off by up to 0.04 at 44.1/48 kHz) and padded
  short files at the end rather than centering them (embeddings off by up to
  0.37 on the 0.2 s file). Fixed to match Perch2.

Measured agreement (perch-hoplite 1.0.0.dev8, onnxruntime, macOS arm64,
upstream CPU SavedModel); max |diff| of logits over shared clips, the same for
the dft and no_dft checkpoints:
    native 32 kHz, dc_offset, clipped, stereo (mono mix), short, silence: <= 1.4e-4
    48 / 44.1 / 37 kHz:         4e-4
    22.05 kHz (upsample):       6.6e-3 (BMZ resamples each clip, upstream the file)
Embeddings (all four checkpoints) are within the tolerances below. Top-5
classes were identical in every case. The test run prints a table of these
differences at the end.
"""

import numpy as np
import pytest

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    assert_same_top_k,
    perch_hoplite_input,
    record_score_diffs,
)

pytest.importorskip(
    "perch_hoplite", reason="upstream `perch_hoplite` package not installed"
)
pytest.importorskip("tensorflow", reason="tensorflow not installed")
pytest.importorskip("onnxruntime", reason="onnxruntime not installed")

# (logit atol, embedding atol) per test recording; see module docstring
TOLERANCES = {
    "native_32k": (5e-3, 2e-4),
    "resampled_48k": (5e-3, 2e-4),
    "resampled_44k1": (5e-3, 2e-4),
    # upsampling: BMZ resamples each clip, upstream resamples the whole file
    "resampled_22k05": (0.05, 2e-3),
    "dc_offset": (5e-3, 2e-4),
    "short_0s2": (5e-3, 2e-4),
    "silence": (5e-3, 2e-4),
    "stereo": (5e-3, 2e-4),  # against upstream given the mono mix
    "clipped": (5e-3, 2e-4),
    "nonstandard_37k": (5e-3, 2e-4),
}
assert set(CORNER_CASES) <= set(TOLERANCES)

# (headless, no_dft) Perch2ONNX checkpoints
VARIANTS = {
    "no_dft": (False, True),
    "dft": (False, False),
    "headless_no_dft": (True, True),
    "headless_dft": (True, False),
}


@pytest.fixture(scope="module")
def upstream_model():
    from perch_hoplite.zoo import model_configs

    return model_configs.load_model_by_name("perch_v2")


@pytest.fixture(scope="module", params=list(VARIANTS))
def bmz_model(request):
    from bioacoustics_model_zoo import Perch2

    headless, no_dft = VARIANTS[request.param]
    model = Perch2(format="onnx", headless=headless, no_dft=no_dft)
    model.variant = request.param
    model.headless = headless
    return model


def run_upstream(model, audio_path, audio_key):
    outputs = model.embed(perch_hoplite_input(model, audio_path, audio_key, True))
    return outputs.logits["label"], outputs.embeddings[:, 0, :]


def run_bmz(model, audio_path):
    """BMZ embeddings and (unless headless) logits, as DataFrames"""
    emb = model.embed([audio_path], progress_bar=False)
    logits = None if model.headless else model.predict([audio_path], progress_bar=False)
    return logits, emb


def test_same_classes_and_framing(upstream_model, bmz_model):
    if not bmz_model.headless:
        upstream_classes = list(upstream_model.class_list["labels"].classes)
        assert list(bmz_model.classes) == upstream_classes
    assert bmz_model.sample_duration == upstream_model.window_size_s
    assert bmz_model.sample_rate == upstream_model.sample_rate


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_logits_and_embeddings_match(upstream_model, bmz_model, audio_files, audio_key):
    audio_path = audio_files[audio_key]
    logit_atol, emb_atol = TOLERANCES[audio_key]

    bmz_logits, bmz_emb = run_bmz(bmz_model, audio_path)
    up_logits, up_emb = run_upstream(upstream_model, audio_path, audio_key)

    # BMZ keeps the trailing partial clip that upstream drops; compare shared clips
    n = len(up_emb)
    assert len(bmz_emb) in (n, n + 1)
    starts = bmz_emb.index.get_level_values("start_time").to_numpy()[:n]
    np.testing.assert_allclose(starts, np.arange(n) * 5.0)

    assert_allclose_report(bmz_emb.values[:n], up_emb, atol=emb_atol, name="embeddings")
    if bmz_logits is None:
        return
    label = f"Perch2 onnx {bmz_model.variant}"
    record_score_diffs(label, audio_key, bmz_logits.values[:n], up_logits, "logit")
    assert_allclose_report(
        bmz_logits.values[:n], up_logits, atol=logit_atol, name="logits"
    )
    if audio_key != "silence":  # near-tied scores; order is not meaningful
        assert_same_top_k(bmz_logits.values[:n], up_logits, k=5)

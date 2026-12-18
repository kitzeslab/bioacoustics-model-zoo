"""Perch v2 LiteRT: BMZ `Perch2(format="litert")` vs Google's reference pipeline in `perch_hoplite`

Upstream reference: perch_hoplite.zoo with the Kaggle SavedModel, as in
test_perch_v2_parity.py (see that module for upstream's preprocessing):

    model = perch_hoplite.zoo.model_configs.load_model_by_name("perch_v2")
    outputs = model.embed(perch_hoplite.audio_io.load_audio(path, 32000))

BMZ runs a TFLite conversion of Perch v2 (perch_v2.tflite from the Hugging Face
repo justinchuby/Perch-onnx) with ai-edge-litert, so this test checks both the
conversion and BMZ's preprocessing.

Requires: pip install perch-hoplite ai-edge-litert (perch-hoplite needs tensorflow)

Known differences:
- BMZ also returns the trailing partial clip (zero-padded); upstream drops it.
  Only the clips that both produce are compared.
- Stereo: upstream cannot process it; the test gives upstream BMZ's mono mix.
- Classes: Perch2LiteRT has no class names (classes are 0..14794); only the
  count is checked. Class order is checked implicitly by the logit comparison.

- Before 2026-12, Perch2LiteRT padded short files and the final clip at the
  end rather than centering them (fixed: CenteredAudioTrim, as in Perch2), and
  forward() crashed (it passed `return_values` on to __call__; now `targets`).

Measured agreement (perch-hoplite 1.0.0.dev8, ai-edge-litert, macOS arm64,
upstream CPU SavedModel); max |diff| of logits over shared clips:
    native 32 kHz, dc_offset, clipped, stereo (mono mix): 8e-5 to 1.4e-4
    short 0.2 s file, silence:  2e-4
    48 / 44.1 / 37 kHz:         4e-4
    22.05 kHz (upsample):       6.5e-3 (BMZ resamples each clip, upstream the file)
Embeddings are within the tolerances below. Top-5 classes were identical in
every case. The test run prints a table of these differences at the end.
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
pytest.importorskip("ai_edge_litert", reason="ai-edge-litert not installed")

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


@pytest.fixture(scope="module")
def upstream_model():
    from perch_hoplite.zoo import model_configs

    return model_configs.load_model_by_name("perch_v2")


@pytest.fixture(scope="module")
def bmz_model():
    from bioacoustics_model_zoo import Perch2

    return Perch2(format="litert")


def run_upstream(model, audio_path, audio_key):
    outputs = model.embed(perch_hoplite_input(model, audio_path, audio_key, True))
    return outputs.logits["label"], outputs.embeddings[:, 0, :]


def test_same_classes_and_framing(upstream_model, bmz_model):
    assert len(bmz_model.classes) == len(upstream_model.class_list["labels"].classes)
    assert bmz_model.sample_duration == upstream_model.window_size_s
    assert bmz_model.preprocessor.sample_rate == upstream_model.sample_rate


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_logits_and_embeddings_match(upstream_model, bmz_model, audio_files, audio_key):
    audio_path = audio_files[audio_key]
    logit_atol, emb_atol = TOLERANCES[audio_key]

    out = bmz_model.forward(
        [audio_path], targets=("label", "embedding"), progress_bar=False
    )
    bmz_logits, bmz_emb = out["label"], out["embedding"]

    up_logits, up_emb = run_upstream(upstream_model, audio_path, audio_key)

    # BMZ keeps the trailing partial clip that upstream drops; compare shared clips
    n = len(up_logits)
    assert len(bmz_logits) in (n, n + 1)
    starts = bmz_logits.index.get_level_values("start_time").to_numpy()[:n]
    np.testing.assert_allclose(starts, np.arange(n) * 5.0)

    record_score_diffs(
        "Perch2 litert", audio_key, bmz_logits.values[:n], up_logits, "logit"
    )
    assert_allclose_report(
        bmz_logits.values[:n], up_logits, atol=logit_atol, name="logits"
    )
    assert_allclose_report(bmz_emb.values[:n], up_emb, atol=emb_atol, name="embeddings")
    if audio_key != "silence":  # near-tied scores; order is not meaningful
        assert_same_top_k(bmz_logits.values[:n], up_logits, k=5)

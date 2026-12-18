"""Perch v2: BMZ `Perch2` vs Google's reference pipeline in `perch_hoplite`

Upstream reference: perch_hoplite.zoo (google-research/perch-hoplite), which
loads the same Kaggle SavedModel as BMZ:

    model = perch_hoplite.zoo.model_configs.load_model_by_name("perch_v2")
    audio = perch_hoplite.audio_io.load_audio(path, 32000)
    outputs = model.embed(audio)

Upstream preprocessing: load the whole file with soundfile, resample the whole
file to 32 kHz with librosa (res_type="polyphase"), frame into 5 s windows with
a 5 s hop (a trailing partial window is dropped), then for each window subtract
the mean and peak-normalize to 0.25.

Requires: pip install perch-hoplite

Known differences:
- BMZ also returns the trailing partial clip (zero-padded); upstream drops it.
  Only the clips that both produce are compared.
- Files shorter than one 5 s window: both center them in the window
  (upstream librosa.util.pad_center; BMZ CenteredAudioTrim, also used for the
  trailing partial clip). Before 2026-12 BMZ padded at the end, which changed
  the 0.2 s file's logits by up to 4.1 and sigmoid scores by up to 0.69.
- Stereo: upstream does not support it (frame_audio pads the channel axis and
  runs out of memory). BMZ mixes to mono; the test gives upstream that mix.
- Silence: upstream's normalize_audio leaves an all-zero window uninitialized
  (np.divide with `where` and no `out`). In our runs it matched BMZ exactly.
See test_perch_v1_parity.py, which shares this preprocessing code.

Measured agreement (perch-hoplite 1.0.0.dev8, BMZ 0.13.4+, CPU SavedModel v1,
macOS arm64); max |diff| over shared clips, "pos" = logit > 0 on either side
(about half of Perch 2's logits are positive):
    native 32 kHz, dc_offset, clipped, stereo (mono mix):
                          logits 6e-6, sigmoid 1.3e-6, embeddings 3e-7
    48 / 44.1 / 37 kHz:   logits 4e-4, sigmoid 9e-5, embeddings 5e-6
    22.05 kHz (upsample): logits 6.5e-3, sigmoid 1.6e-3, embeddings 6.7e-5
                          (BMZ resamples each clip, upstream the whole file)
    silence, 0.2 s file: identical
Top-5 classes were identical in every case.
The test run prints a table of these differences at the end.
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

# (logit atol, embedding atol) per test recording; see module docstring for measured values
TOLERANCES = {
    "native_32k": (5e-3, 2e-4),
    "resampled_48k": (5e-3, 2e-4),
    "resampled_44k1": (5e-3, 2e-4),
    # upsampling: BMZ resamples each clip, upstream resamples the whole file
    "resampled_22k05": (0.05, 2e-3),
    "dc_offset": (5e-3, 2e-4),
    "short_0s2": (5e-3, 2e-4),  # both pad centered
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
def bmz_model(upstream_model):
    from bioacoustics_model_zoo import Perch2

    # use the same checkpoint variant (CPU vs GPU SavedModel) that perch_hoplite chose
    is_cpu_variant = "perch_v2_cpu" in str(upstream_model.model_path)
    return Perch2(format="tensorflow", device="cpu" if is_cpu_variant else "cuda")


def run_upstream(model, audio_path, audio_key, like_bmz=True):
    """Upstream logits and embeddings; see conftest.perch_hoplite_input for like_bmz"""
    outputs = model.embed(perch_hoplite_input(model, audio_path, audio_key, like_bmz))
    logits = outputs.logits["label"]  # (n_frames, n_classes)
    embeddings = outputs.embeddings[
        :, 0, :
    ]  # (n_frames, channel=1, 1536) -> (n_frames, 1536)
    return logits, embeddings


def test_same_checkpoint_and_classes(upstream_model, bmz_model):
    # both load the same Kaggle model handle; check the BMZ version matches the upstream preset
    assert int(bmz_model.version) == int(upstream_model.tfhub_version)
    assert list(bmz_model.classes) == list(upstream_model.class_list["labels"].classes)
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

    record_score_diffs("Perch2", audio_key, bmz_logits.values[:n], up_logits, "logit")
    assert_allclose_report(
        bmz_logits.values[:n], up_logits, atol=logit_atol, name="logits"
    )
    assert_allclose_report(bmz_emb.values[:n], up_emb, atol=emb_atol, name="embeddings")
    if audio_key != "silence":  # near-tied scores; order is not meaningful
        assert_same_top_k(bmz_logits.values[:n], up_logits, k=5)

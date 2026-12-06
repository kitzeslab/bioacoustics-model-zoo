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

Known differences that are not compared here:
- BMZ also returns the trailing partial clip (zero-padded); upstream drops it.
  Only the clips that both produce are compared.

Measured agreement (perch-hoplite 1.0.0.dev8, BMZ 0.13.4, CPU SavedModel v1, macOS arm64):
    native 32 kHz:        logits max |diff| 5e-6 (logit range about -9 to 12),
                          embeddings 2.4e-7
    dc_offset (+0.02):    logits 5e-6, embeddings 2.7e-7
    48 / 44.1 kHz:        logits 4e-4, embeddings 5e-6
    22.05 kHz (upsample): logits 6.5e-3, embeddings 6.7e-5 (BMZ resamples each
                          clip, upstream resamples the whole file)
Top-5 classes were identical in every case.
"""

import numpy as np
import pytest

from conftest import assert_allclose_report, assert_same_top_k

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
}


@pytest.fixture(scope="module")
def upstream_model():
    from perch_hoplite.zoo import model_configs

    return model_configs.load_model_by_name("perch_v2")


@pytest.fixture(scope="module")
def bmz_model(upstream_model):
    from bioacoustics_model_zoo import Perch2

    # use the same checkpoint variant (CPU vs GPU SavedModel) that perch_hoplite chose
    is_cpu_variant = "perch_v2_cpu" in str(upstream_model.model_path)
    return Perch2(device="cpu" if is_cpu_variant else "cuda")


def run_upstream(model, audio_path):
    from perch_hoplite import audio_io

    audio = audio_io.load_audio(audio_path, model.sample_rate)
    outputs = model.embed(audio)
    logits = outputs.logits["label"]  # (n_frames, n_classes)
    embeddings = outputs.embeddings[:, 0, :]  # (n_frames, channel=1, 1536) -> (n_frames, 1536)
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
    up_logits, up_emb = run_upstream(upstream_model, audio_path)

    out = bmz_model.forward(
        [audio_path], targets=("label", "embedding"), progress_bar=False
    )
    bmz_logits, bmz_emb = out["label"], out["embedding"]

    # BMZ keeps the trailing partial clip that upstream drops; compare shared clips
    n = len(up_logits)
    assert len(bmz_logits) in (n, n + 1)
    starts = bmz_logits.index.get_level_values("start_time").to_numpy()[:n]
    np.testing.assert_allclose(starts, np.arange(n) * 5.0)

    assert_allclose_report(
        bmz_logits.values[:n], up_logits, atol=logit_atol, name="logits"
    )
    assert_allclose_report(
        bmz_emb.values[:n], up_emb, atol=emb_atol, name="embeddings"
    )
    assert_same_top_k(bmz_logits.values[:n], up_logits, k=5)

"""Google whale models: BMZ `HumpbackWhale` / `MultiSpeciesWhale` vs the SavedModels' `score` signature

Upstream reference: the inference entry point that Google exports in each
Kaggle SavedModel, the `score` signature (also `serving_default`), which takes
a whole recording, windows it, and returns per-window sigmoid scores:

    model = tf.saved_model.load(kagglehub.model_download(handle))
    scores = model.signatures["score"](
        waveform=audio[np.newaxis, :, np.newaxis],      # (batch, time, 1)
        context_step_samples=tf.constant(step, tf.int64),
    )["scores" or "score"]                              # (batch, n_windows, n_classes)

Handles: google/humpback-whale/TensorFlow2/humpback-whale/1 and
google/multispecies-whale/TensorFlow2/default/1 (the SavedModel is in its
multispecies_whale/ subfolder). This is not a separate package: BMZ loads the
same files and calls the same `front_end`, `logits` and `features` functions,
but does its own audio loading, windowing and spectrogram cropping. Those are
the steps this test checks.

Upstream preprocessing, read from the `score` graphs:
- HumpbackWhale (10 kHz, 39124-sample = 3.9124 s windows): mel spectrogram of
  the whole file, framed into 128-frame windows with a hop of
  context_step_samples // 300 STFT frames, then PCEN on each window.
- MultiSpeciesWhale (24 kHz, 5 s windows): frame the waveform, run `front_end`
  on each window (161 frames), then center-crop to 128 frames (16-143).
- Then `logits` and sigmoid. Trailing partial windows are dropped, and a file
  shorter than one window gives no windows.
No audio normalization or scaling is applied. Embeddings (`features`) are not
returned by `score`, so the test computes them from the same windows and crop.

Audio loading on the upstream side: the Kaggle model cards render client-side
and could not be read when this test was written, so the card's audio loading
and resampling code is not reproduced here. The test loads the whole file with
librosa.load(sr=model rate, mono=True), i.e. soxr_hq resampling of the whole
file and a channel mean for stereo.

Requires: tensorflow and kagglehub (BMZ's own requirements for these models).

Known differences:
- MultiSpeciesWhale (fixed 2026-12): BMZ classified the first 128 of the 161
  spectrogram frames rather than the center 128, so it scored audio about
  0.5 s earlier than upstream. Logits differed by up to 6.4 and sigmoid
  scores by up to 0.27 on these recordings.
- HumpbackWhale: `score` rounds the hop down to a multiple of 300 samples
  (0.03 s), so upstream's "1 s" hop is 0.99 s. BMZ's clip_step=1.0 is exactly
  1 s, so later clips cover different audio and scores differ (up to 0.57
  logits on native_32k, 1.2 on stereo). The test uses 0.9 s, which needs no
  rounding.
- BMZ also returns trailing partial clips (zero-padded); upstream drops them.
  Only shared clips are compared; for the 0.2 s file there are none.
- BMZ resamples each clip, upstream (as run here) the whole file.

Measured agreement (tensorflow 2.21.0, kagglehub 1.0.2, opensoundscape 0.13.2,
librosa 0.11.0, CPU, macOS arm64), max |diff| over shared clips and all
recordings:
    HumpbackWhale:     logits 6e-5,   sigmoid 4e-8, embeddings 3e-5
    MultiSpeciesWhale: logits 1.1e-4, sigmoid 4e-6, embeddings 5e-5
The recordings contain birds, not whales: no score exceeds 0.5, so agreement
on confident detections is not tested.
"""

import numpy as np
import pytest

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    assert_same_top_k,
    record_score_diffs,
)

pytest.importorskip("tensorflow", reason="tensorflow not installed")
pytest.importorskip("kagglehub", reason="kagglehub not installed")

MODELS = ("HumpbackWhale", "MultiSpeciesWhale")
HANDLES = {
    "HumpbackWhale": ("google/humpback-whale/TensorFlow2/humpback-whale/1", ""),
    "MultiSpeciesWhale": (
        "google/multispecies-whale/TensorFlow2/default/1",
        "multispecies_whale",
    ),
}
# seconds. Humpback's `score` rounds the hop down to a multiple of 300 samples
# (0.03 s), so 0.9 s gives the same windows on both sides and 1.0 s would not.
CLIP_STEPS = {"HumpbackWhale": 0.9, "MultiSpeciesWhale": 1.0}
N_CROP_FRAMES = 128

# (logit atol, embedding atol) per test recording. Neither model runs at 32 kHz,
# so every recording is resampled; BMZ resamples each clip, upstream the whole file.
RESAMPLED = (1e-3, 2e-4)
TOLERANCES = {
    "native_32k": RESAMPLED,
    "dc_offset": RESAMPLED,
    "resampled_48k": RESAMPLED,
    "resampled_44k1": RESAMPLED,
    "resampled_22k05": RESAMPLED,
    "short_0s2": None,  # upstream gives no windows; see test_short_file
    "silence": (1e-4, 1e-4),  # zeros resample to zeros
    "stereo": RESAMPLED,
    "clipped": RESAMPLED,
    "nonstandard_37k": RESAMPLED,
}
assert set(CORNER_CASES) <= set(TOLERANCES)


@pytest.fixture(scope="module")
def upstream_models():
    from pathlib import Path

    import kagglehub
    import tensorflow as tf

    models = {}
    for name, (handle, subdir) in HANDLES.items():
        path = Path(kagglehub.model_download(handle)) / subdir
        models[name] = tf.saved_model.load(str(path))
    return models


@pytest.fixture(scope="module")
def bmz_models():
    import bioacoustics_model_zoo as bmz

    return {name: getattr(bmz, name)() for name in MODELS}


def _metadata(model):
    md = model.signatures["metadata"]()
    return (
        md["class_names"].numpy().astype(str).tolist(),
        int(md["input_sample_rate"].numpy()),
        int(md["context_width_samples"].numpy()),
    )


def run_upstream(model, audio_path, clip_step):
    """Upstream sigmoid scores and embeddings, (n_windows, n_classes) and (n_windows, dim)

    Scores come from the `score` signature on the whole file. Embeddings are
    not returned by `score`, so they are computed from the same windows and
    the same center crop that `score` applies (see module docstring).
    """
    import librosa
    import tensorflow as tf

    _, sr, width = _metadata(model)
    audio, _ = librosa.load(audio_path, sr=sr, mono=True)
    step = round(clip_step * sr)
    out = model.signatures["score"](
        waveform=tf.constant(audio[np.newaxis, :, np.newaxis], dtype=tf.float32),
        context_step_samples=tf.constant(step, tf.int64),
    )
    (scores,) = out.values()  # "scores" (humpback) or "score" (multispecies)
    scores = scores.numpy()[0].astype(np.float64)

    n = len(scores)
    if n == 0:
        return scores, np.zeros((0, 0), dtype=np.float32)
    windows = np.stack([audio[i * step : i * step + width] for i in range(n)])
    spec = model.front_end(tf.constant(windows[..., np.newaxis]))
    start = (spec.shape[1] - N_CROP_FRAMES) // 2
    features = model.features(spec[:, start : start + N_CROP_FRAMES, :]).numpy()
    return scores, features


@pytest.mark.parametrize("name", MODELS)
def test_same_classes_and_framing(upstream_models, bmz_models, name):
    classes, sr, width = _metadata(upstream_models[name])
    bmz = bmz_models[name]
    assert list(bmz._original_classes) == classes
    assert bmz.preprocessor.sample_rate == sr
    assert bmz.sample_duration == pytest.approx(width / sr)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("audio_key", [k for k, v in TOLERANCES.items() if v])
def test_scores_and_embeddings_match(
    upstream_models, bmz_models, audio_files, audio_key, name
):
    bmz = bmz_models[name]
    audio_path = audio_files[audio_key]
    logit_atol, emb_atol = TOLERANCES[audio_key]
    clip_step = CLIP_STEPS[name]

    out = bmz.forward(
        [audio_path],
        targets=("logit", "feature"),
        clip_step=clip_step,
        progress_bar=False,
    )
    bmz_logits, bmz_emb = out["logit"], out["feature"]

    up_scores, up_emb = run_upstream(upstream_models[name], audio_path, clip_step)
    up_logits = np.log(up_scores) - np.log1p(-up_scores)

    # BMZ keeps trailing partial clips that upstream drops; compare shared clips
    n = len(up_scores)
    assert n > 0
    assert len(bmz_logits) >= n
    starts = bmz_logits.index.get_level_values("start_time").to_numpy()[:n]
    np.testing.assert_allclose(starts, np.arange(n) * clip_step, atol=1e-6)
    b_logits = bmz_logits.values[:n]

    record_score_diffs(name, audio_key, b_logits, up_logits, "logit")
    print(
        f"{name} {audio_key} embeddings max diff",
        np.abs(bmz_emb.values[:n] - up_emb).max(),
    )
    # `score` returns float32 probabilities: their logits are precise unless p is near 1
    ok = up_scores < 1 - 1e-3
    assert ok.any()
    assert_allclose_report(b_logits[ok], up_logits[ok], atol=logit_atol, name="logits")
    b_scores = 1 / (1 + np.exp(-b_logits))
    assert_allclose_report(b_scores, up_scores, atol=logit_atol / 4, name="sigmoid")
    assert_allclose_report(bmz_emb.values[:n], up_emb, atol=emb_atol, name="embeddings")
    if b_logits.shape[1] > 1 and audio_key != "silence":
        assert_same_top_k(b_logits, up_logits, k=3)


def test_humpback_score_rounds_hop(upstream_models, audio_files):
    """Upstream's 1 s hop (10000 samples) is really 33 STFT frames = 9900 samples"""
    model, path = upstream_models["HumpbackWhale"], audio_files["native_32k"]
    np.testing.assert_array_equal(
        run_upstream(model, path, 1.0)[0], run_upstream(model, path, 0.99)[0]
    )


@pytest.mark.parametrize("name", MODELS)
def test_short_file(upstream_models, bmz_models, audio_files, name):
    """0.2 s file: upstream drops it (shorter than one window); BMZ pads one clip"""
    path = audio_files["short_0s2"]
    up_scores, _ = run_upstream(upstream_models[name], path, CLIP_STEPS[name])
    assert len(up_scores) == 0
    out = bmz_models[name].forward(
        [path], targets=("logit",), clip_step=CLIP_STEPS[name], progress_bar=False
    )
    assert len(out["logit"]) == 1
    assert np.isfinite(out["logit"].values).all()

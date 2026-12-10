"""BirdCODE: BMZ `BirdCODE` vs Earth Species Project's `sound_event_detection`

Upstream reference: sound_event_detection.models.FrameDetector, loaded
independently from the same Hugging Face repository as BMZ, run on the whole
recording the way ESP's inference pipeline (`sed-lsi`) calls it:

    model = FrameDetector.from_hf_hub("EarthSpeciesProject/sed-birdcode")
    frames = model.run(audio[np.newaxis, :]).predictions[0]  # (n_frames, n_classes)

Upstream preprocessing: none inside the package. `run` takes float32 audio
already at 32 kHz, splits it into non-overlapping 5 s windows (zero-padding the
last window, then dropping the frames that cover only padding), and returns
sigmoid frame probabilities at 7.6 frames/s (38 per window). Clip scores
(`run_as_classifier`) pool frames with tempered pooling at the checkpoint's
temperature (1.0, linear softmax pooling). ESP's datasets (`alp_data`) resample
whole files with librosa `res_type="kaiser_best"`, so this test does the same
for files not at 32 kHz.

BMZ: OpenSoundscape loads each 5 s clip (resampling each clip with librosa
kaiser_best, like ESP), then calls the same `FrameDetector.run` /
`run_as_classifier` per clip.
Embeddings are the encoder output averaged over a clip's 38 frames.

Requires: pip install git+https://github.com/earthspecies/sound-event-detection.git

Known differences that are not compared here:
- BMZ also returns the trailing partial clip (zero-padded to 5 s). Frame scores
  are compared up to upstream's last frame; clip scores and embeddings only for
  full clips.

Measured agreement (sound-event-detection 0.1.0, HF revision fd16e12, BMZ 0.13.4,
opensoundscape 0.13.2, CPU, macOS arm64; scores are probabilities, max about
0.75; embedding values up to about 0.7):
    native 32 kHz, dc_offset: frames 4e-6, clip scores 6e-8, embeddings 0
    48 / 44.1 kHz:            frames 8.6e-4, clip scores 3.5e-4, embeddings 1.0e-3
    22.05 kHz (upsample):     frames 2.2e-3, clip scores 1.0e-3, embeddings 1.1e-3
    corner cases (conftest.CORNER_CASES; stereo given to upstream as the
    channel mean, which FrameDetector.run needs):
        0.2 s file, silence:  frames identical (the 0.2 s file has no full
                              clip, so no clip scores or embeddings to compare)
        stereo, clipped:      frames 1.4e-5, clip scores 6e-8
        37 kHz:               frames 8.7e-4, clip scores 3.5e-4
Top-5 classes per clip were identical in every case. The resampled cases differ
only because BMZ resamples each clip and upstream the whole file, which changes
the audio near clip edges. Before BMZ switched from OpenSoundscape's default
resampler (soxr_hq) to kaiser_best, the 48 kHz case differed by 4.1e-2 in frame
scores and ranks 4 and 5 swapped in one clip.
"""

import numpy as np
import pytest
import soundfile as sf

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    assert_same_top_k,
    record_score_diffs,
)

pytest.importorskip(
    "sound_event_detection",
    reason="upstream `sound_event_detection` package not installed",
)

HF_REPO = "EarthSpeciesProject/sed-birdcode"

# (frame score atol, clip score atol, embedding atol) per test recording; see
# module docstring for measured values
TOLERANCES = {
    "native_32k": (1e-4, 1e-4, 1e-4),
    "dc_offset": (1e-4, 1e-4, 1e-4),
    # BMZ resamples each clip, upstream the whole file
    "resampled_48k": (2e-3, 1e-3, 2e-3),
    "resampled_44k1": (2e-3, 1e-3, 2e-3),
    "resampled_22k05": (5e-3, 2e-3, 2.5e-3),
    "short_0s2": (1e-4, 1e-4, 1e-4),
    "silence": (1e-4, 1e-4, 1e-4),
    "stereo": (1e-4, 1e-4, 1e-4),
    "clipped": (1e-4, 1e-4, 1e-4),
    "nonstandard_37k": (2e-3, 1e-3, 2e-3),
}
assert set(CORNER_CASES) <= set(TOLERANCES)


@pytest.fixture(scope="module")
def upstream_model():
    from sound_event_detection.models import FrameDetector

    return FrameDetector.from_hf_hub(HF_REPO).eval().to("cpu")


@pytest.fixture(scope="module")
def bmz_model():
    from bioacoustics_model_zoo import BirdCODE

    return BirdCODE(device="cpu")


@pytest.fixture(scope="module")
def upstream_outputs(upstream_model, audio_files):
    """Upstream audio, frame scores, clip scores and clip embeddings per audio key,
    computed once per module"""
    cache = {}

    def get(audio_key):
        if audio_key not in cache:
            cache[audio_key] = run_upstream(upstream_model, audio_files[audio_key])
        return cache[audio_key]

    return get


def load_audio_32k(path):
    """Whole file at 32 kHz, resampled the way ESP's datasets are

    FrameDetector.run takes mono audio; stereo files are mixed to mono by the
    channel mean, as BMZ (OpenSoundscape) does.
    """
    import librosa

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != 32000:
        audio = librosa.resample(
            audio, orig_sr=sr, target_sr=32000, res_type="kaiser_best"
        )
    return audio.astype(np.float32)


def run_upstream(model, path):
    import torch
    from sound_event_detection.utils.pooling import tempered_pooling

    audio = load_audio_32k(path)
    frames = model.run(audio[np.newaxis, :], device="cpu").predictions[0]

    # clip scores and embeddings for the full 5 s windows only
    window_samples = int(model.window_duration * model.sample_rate)
    frames_per_window = int(model.window_duration * model.frame_rate)
    n_clips = len(audio) // window_samples
    if n_clips == 0:  # shorter than one window: no full clip to compare
        n_classes = frames.shape[1]
        return {
            "frames": frames,
            "clip_scores": np.zeros((0, n_classes), dtype=np.float32),
            "embeddings": np.zeros((0, model.encoder.output_dim), dtype=np.float32),
        }
    clip_frames = frames[: n_clips * frames_per_window].reshape(
        n_clips, frames_per_window, -1
    )
    clip_scores = tempered_pooling(
        torch.from_numpy(clip_frames).float(),
        temperature=model.pooling_temperature,
        dim=1,
    ).numpy()
    windows = audio[: n_clips * window_samples].reshape(n_clips, window_samples)
    with torch.no_grad():
        mask = torch.zeros(windows.shape, dtype=torch.bool)
        emb = model.encoder.encode(torch.from_numpy(windows), mask).embeddings
    return {
        "frames": frames,
        "clip_scores": clip_scores,
        "embeddings": emb.mean(dim=1).numpy(),
    }


def test_same_checkpoint_and_classes(upstream_model, bmz_model):
    up_state = upstream_model.state_dict()
    bmz_state = bmz_model.network.state_dict()
    # BMZ adds `embedding_layer` as an alias of the encoder, so its weights
    # appear twice in BMZ's state dict
    missing = set(up_state) - set(bmz_state)
    extra = {
        k
        for k in set(bmz_state) - set(up_state)
        if not k.startswith("embedding_layer.")
    }
    assert (
        not missing and not extra
    ), f"missing {sorted(missing)[:5]}, extra {sorted(extra)[:5]}"
    differing = [
        k
        for k in up_state
        if not np.array_equal(up_state[k].numpy(), bmz_state[k].cpu().numpy())
    ]
    assert not differing, f"weights differ in {differing[:5]}"
    assert list(bmz_model.classes) == list(upstream_model.labels)
    assert bmz_model.sample_duration == upstream_model.window_duration
    assert bmz_model.preprocessor.sample_rate == upstream_model.sample_rate
    assert bmz_model.frame_rate == upstream_model.frame_rate


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_frame_scores_match(upstream_outputs, bmz_model, audio_files, audio_key):
    frame_atol = TOLERANCES[audio_key][0]
    up = upstream_outputs(audio_key)["frames"]
    bmz = bmz_model.predict_frames([audio_files[audio_key]])

    # BMZ keeps frames over the zero-padded end of the last clip; upstream drops them
    n = len(up)
    assert len(bmz) >= n, f"BMZ has {len(bmz)} frames, upstream {n}"
    starts = bmz.index.get_level_values("start_time").to_numpy()[:n]
    np.testing.assert_allclose(starts, np.arange(n) / bmz_model.frame_rate, atol=1e-9)
    record_score_diffs(
        "BirdCODE", audio_key, bmz.values[:n], up, "sigmoid", name="frame scores"
    )
    assert_allclose_report(bmz.values[:n], up, atol=frame_atol, name="frame scores")


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_clip_scores_match(upstream_outputs, bmz_model, audio_files, audio_key):
    clip_atol = TOLERANCES[audio_key][1]
    up = upstream_outputs(audio_key)["clip_scores"]
    bmz = bmz_model.predict([audio_files[audio_key]], progress_bar=False)

    n = len(up)
    assert len(bmz) in (n, n + 1), f"BMZ has {len(bmz)} clips, upstream {n} full clips"
    starts = bmz.index.get_level_values("start_time").to_numpy()[:n]
    np.testing.assert_allclose(starts, np.arange(n) * bmz_model.sample_duration)
    record_score_diffs(
        "BirdCODE", audio_key, bmz.values[:n], up, "sigmoid", name="clip scores"
    )
    assert_allclose_report(bmz.values[:n], up, atol=clip_atol, name="clip scores")
    if audio_key != "silence":  # near-tied scores; order is not meaningful
        assert_same_top_k(bmz.values[:n], up, k=5)


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_embeddings_match(upstream_outputs, bmz_model, audio_files, audio_key):
    emb_atol = TOLERANCES[audio_key][2]
    up = upstream_outputs(audio_key)["embeddings"]
    bmz = bmz_model.embed([audio_files[audio_key]], progress_bar=False)

    n = len(up)
    assert len(bmz) in (n, n + 1), f"BMZ has {len(bmz)} clips, upstream {n} full clips"
    assert bmz.shape[1] == up.shape[1] == bmz_model.embedding_dim
    assert_allclose_report(bmz.values[:n], up, atol=emb_atol, name="embeddings")


def test_default_device_matches_upstream(upstream_outputs, audio_files):
    """`BirdCODE()` with no device argument must also match upstream (on CPU)

    MPS gives wrong results upstream (earthspecies/sound-event-detection#3).
    BirdCODE rejects device="mps", and must fall back to CPU when
    OpenSoundscape would choose MPS by default.
    """
    from bioacoustics_model_zoo import BirdCODE

    model = BirdCODE()
    atol = TOLERANCES["native_32k"][1]
    up = upstream_outputs("native_32k")["clip_scores"]
    bmz = model.predict([audio_files["native_32k"]], progress_bar=False)
    assert_allclose_report(
        bmz.values[: len(up)],
        up,
        atol=atol,
        name=f"clip scores (device={model.device})",
    )

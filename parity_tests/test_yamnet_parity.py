"""YAMNet: BMZ `YAMNet` vs Google's original YAMNet code and weights

Upstream reference: tensorflow/models, research/audioset/yamnet: the Keras model
in yamnet.py (`yamnet_frames_model`) with the released weights yamnet.h5, called
as in inference.py. BMZ runs a different artifact, the Kaggle SavedModel
google/yamnet/TensorFlow2/yamnet/1, so this also checks that its weights and
front end are those of the original release.

Upstream's preprocessing (inference.py): read the whole file with soundfile, mix
to mono by averaging channels, resample to 16 kHz with resampy (kaiser_best).
The model then zero-pads the end of the waveform to a whole number of frames
(at least one; a frame needs 0.975 s) and scores 0.96 s frames every 0.48 s.
inference.py reads samples as int16; the test reads float32, which is the same
for 16-bit files and also supports the float test recordings.

BMZ loads `input_duration` (default 60 s) of audio at a time with opensoundscape
(mono mix, resampy kaiser_best via librosa). The pieces overlap so that together they give the frames of
the whole file.

Scores are sigmoid probabilities in both (upstream's last layer is a sigmoid).

Requires: tensorflow, tf_keras, resampy, kagglehub, and a clone of
https://github.com/tensorflow/models with yamnet.h5 downloaded into it:
    git clone --depth 1 --filter=blob:none --sparse https://github.com/tensorflow/models
    cd models && git sparse-checkout set research/audioset/yamnet
    cd research/audioset/yamnet
    curl -O https://storage.googleapis.com/audioset/yamnet.h5
    YAMNET_REPO=/path/to/models pytest parity_tests/test_yamnet_parity.py -v

The tests:
1. `test_same_waveform`: both given the same 16 kHz samples.
2. `test_upstream_recipe`: BMZ vs upstream's recipe, on the original recording.
3. `test_soxr_hq`: BMZ with `resample_type="soxr_hq"` vs upstream on the recording
   resampled with soxr_hq.
4. `test_long_recording` and the tests after it: the frames returned, their file
   and times, and their scores, for files longer than `input_duration`, several
   files, clips, and file lengths at which a frame is added.

Known differences:
- Resampling: none by default. With BMZ's `resample_type="soxr_hq"` (its default
  until this test was written), scores differ from upstream's by up to 0.13 (0.081
  on scores > 0.5), embeddings by 0.72, and the top class in up to 3 of 21 frames:
  resampy's kaiser_best filter starts to roll off below 7 kHz (-5.5 dB at 7.25-7.5
  kHz), where soxr_hq is flat, and YAMNet's mel bands reach 7.5 kHz.
- Last frame of a file: BMZ's loading can change the last sample or two of a
  resampled file. Only the last frame is affected, when it is nearly all padding.
- Start of a piece or clip: the audio loader truncates start_time * sample_rate,
  so floating-point error occasionally starts one a sample early (about 1% of
  60 s pieces at 16 kHz). One sample changes scores by up to 2.5e-3 here.

Measured agreement (tensorflow 2.21.0, tf_keras 2.21.0, opensoundscape 0.13.2,
resampy 0.4.3, tensorflow/models bdd08dd, macOS arm64), max |BMZ - upstream|
over all frames that upstream returns:
    same 16 kHz waveform: 5e-6 scores, 3.1e-5 embeddings (values up to ~7)
    upstream's recipe: 5e-6 scores, 3.5e-5 embeddings; 8e-5 and 9e-4 in the last
        frame at 44.1 kHz
    soxr_hq on both sides: 8e-6 scores, 2.2e-5 embeddings; 9.6e-3 and 0.032 in the
        last frame at 44.1 and 37 kHz
    130 s file in 60 s pieces, at 16 or 32 kHz: 5e-6 scores
    white noise: 1.1e-5 scores
"""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    assert_same_top_k,
    record_score_diffs,
)

pytest.importorskip("tensorflow", reason="tensorflow not installed")
pytest.importorskip("tf_keras", reason="tf_keras not installed")
pytest.importorskip("kagglehub", reason="kagglehub not installed")
pytest.importorskip("resampy", reason="resampy not installed")

REPO = os.environ.get("YAMNET_REPO")
if not REPO:
    pytest.skip(
        "set YAMNET_REPO to a clone of https://github.com/tensorflow/models",
        allow_module_level=True,
    )
YAMNET_DIR = Path(REPO) / "research" / "audioset" / "yamnet"
for required in ("yamnet.py", "yamnet.h5"):
    if not (YAMNET_DIR / required).exists():
        pytest.skip(f"{YAMNET_DIR} has no {required}", allow_module_level=True)

SR = 16000
HOP = 0.48
FRAME = 0.96

AUDIO_KEYS = (
    "native_32k",
    "resampled_48k",
    "resampled_44k1",
    "resampled_22k05",
    "dc_offset",
) + CORNER_CASES

# (scores, embeddings): max |BMZ - upstream|
SAME_WAVEFORM_ATOL = (1e-5, 1e-4)
FILE_LOADING_ATOL = (1e-5, 1e-4)
NOISE_ATOL = 2e-5  # scores of white noise
ONE_SAMPLE_ATOL = 1e-2  # scores; a piece starts one sample early
# last frame of a resampled file: see "Known differences"
LAST_FRAME_ATOL = (2e-4, 2e-3)
SOXR_LAST_FRAME_ATOL = (2e-2, 6e-2)
LONG_RESAMPLED_ATOL = (1e-5, 1e-4)


@pytest.fixture(scope="module")
def upstream():
    """(model, class names) from the original code and yamnet.h5"""
    # the upstream modules have generic names and import each other by them
    names = ("params", "features", "yamnet")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(YAMNET_DIR))
    try:
        params = importlib.import_module("params")
        yamnet = importlib.import_module("yamnet")
    finally:
        sys.path.remove(str(YAMNET_DIR))
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    model = yamnet.yamnet_frames_model(params.Params())
    model.load_weights(str(YAMNET_DIR / "yamnet.h5"))
    return model, list(yamnet.class_names(str(YAMNET_DIR / "yamnet_class_map.csv")))


@pytest.fixture(scope="module")
def bmz_model():
    from bioacoustics_model_zoo import YAMNet

    return YAMNet()


def load_mono_16k(path, res_type="kaiser_best"):
    """Mono float32 at 16 kHz; by default resampled as upstream's inference.py does"""
    import librosa
    import resampy
    import soundfile as sf

    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        if res_type == "kaiser_best":
            y = resampy.resample(y, sr, SR)
        else:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type=res_type)
    return y.astype("float32")


def run_upstream(upstream, waveform):
    """(scores, embeddings, log mel spectrogram) per frame, as arrays"""
    return [np.asarray(x) for x in upstream[0](waveform)]


def run_bmz(model, samples):
    """(scores, embeddings) DataFrames, indexed by file, start_time, end_time"""
    embeddings, scores = model.embed(samples, return_preds=True, progress_bar=False)
    return scores, embeddings


def compare(label, audio_key, bmz, upstream_out, atol, last_atol=None):
    """Compare frame by frame over upstream's frames

    last_atol: tolerance for the last frame, if different
    """
    scores, embeddings = (x.to_numpy() for x in bmz)
    up_scores, up_embeddings = upstream_out[:2]
    n = len(up_scores)
    record_score_diffs(label, audio_key, scores, up_scores, scale="sigmoid")
    print(
        f"\n[diff] {label} {audio_key}: scores {np.abs(scores - up_scores).max():.3g}, "
        f"embeddings {np.abs(embeddings - up_embeddings).max():.3g} "
        f"(upstream max {up_embeddings.max():.3g}), top class differs in "
        f"{(scores.argmax(1) != up_scores.argmax(1)).sum()}/{n} frames"
    )
    for part, tol in ((slice(None, -1), atol), (slice(-1, None), last_atol or atol)):
        assert_allclose_report(
            scores[part], up_scores[part], tol[0], name=f"{audio_key} scores"
        )
        assert_allclose_report(
            embeddings[part],
            up_embeddings[part],
            tol[1],
            name=f"{audio_key} embeddings",
        )
    return scores, up_scores


def test_classes(bmz_model, upstream):
    assert len(bmz_model.classes) == 521
    assert list(bmz_model.classes) == upstream[1]


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_same_waveform(bmz_model, upstream, audio_files, audio_key, tmp_path):
    import soundfile as sf

    waveform = load_mono_16k(audio_files[audio_key])
    # float WAVs can hold resampling overshoot past +/-1: keep it out of this test
    waveform = np.clip(waveform, -1, 1)
    path = str(tmp_path / "16k.wav")
    sf.write(path, waveform, SR, subtype="FLOAT")
    expected = run_upstream(upstream, waveform)
    scores, up_scores = compare(
        "YAMNet same 16k",
        audio_key,
        run_bmz(bmz_model, [path]),
        expected,
        SAME_WAVEFORM_ATOL,
    )
    if audio_key != "silence":
        assert_same_top_k(scores, up_scores, k=3)
    # front end, over upstream's unpadded spectrogram frames
    n = (len(waveform) - 400) // 160 + 1
    mel = bmz_model.generate_logmelspecs([path])
    assert_allclose_report(mel[:n], expected[2][:n], 1e-3, name="log mel spectrogram")


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_upstream_recipe(bmz_model, upstream, audio_files, audio_key):
    path = audio_files[audio_key]
    scores, up_scores = compare(
        "YAMNet",
        audio_key,
        run_bmz(bmz_model, [path]),
        run_upstream(upstream, load_mono_16k(path)),
        FILE_LOADING_ATOL,
        last_atol=LAST_FRAME_ATOL,
    )
    if audio_key != "silence":
        assert_same_top_k(scores, up_scores, k=3)


@pytest.fixture(scope="module")
def bmz_model_soxr():
    from bioacoustics_model_zoo import YAMNet

    return YAMNet(resample_type="soxr_hq")


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_soxr_hq(bmz_model_soxr, upstream, audio_files, audio_key):
    path = audio_files[audio_key]
    compare(
        "YAMNet soxr_hq",
        audio_key,
        run_bmz(bmz_model_soxr, [path]),
        run_upstream(upstream, load_mono_16k(path, "soxr_hq")),
        FILE_LOADING_ATOL,
        last_atol=SOXR_LAST_FRAME_ATOL,
    )


## Recordings longer than input_duration, several files, and clips ##


@pytest.fixture(scope="module")
def long_file(audio_files, tmp_path_factory):
    """130 s at 16 kHz (the test recording repeated), so no resampling"""
    import soundfile as sf

    y = load_mono_16k(audio_files["native_32k"])
    y = np.tile(y, 130 * SR // len(y) + 1)[: 130 * SR]
    path = tmp_path_factory.mktemp("yamnet_long") / "long.wav"
    sf.write(path, y, SR, subtype="FLOAT")
    return str(path)


def assert_index(df, files_starts_and_n):
    """df has n frames every 0.48 s from each start, in order"""
    expected = [
        (f, start + i * HOP) for f, start, n in files_starts_and_n for i in range(n)
    ]
    index = df.index.to_frame(index=False)
    assert len(index) == len(expected), f"BMZ {len(index)} frames, not {len(expected)}"
    assert list(index["file"]) == [f for f, _ in expected]
    starts = np.array([t for _, t in expected])
    np.testing.assert_allclose(index["start_time"], starts, atol=1e-6)
    np.testing.assert_allclose(index["end_time"], starts + FRAME, atol=1e-6)


def check_against_whole_file(model, upstream, path, label):
    """BMZ gives upstream's frames, scores, embeddings and spectrogram"""
    up = run_upstream(upstream, load_mono_16k(path))
    scores, embeddings = run_bmz(model, [path])
    assert_index(scores, [(path, 0, len(up[0]))])
    assert_index(embeddings, [(path, 0, len(up[0]))])
    record_score_diffs("YAMNet long", label, scores, up[0], scale="sigmoid")
    return scores, embeddings, up


@pytest.fixture(scope="module")
def long_file_32k(audio_files, tmp_path_factory):
    """130 s at 32 kHz: each piece is resampled separately"""
    import soundfile as sf

    y, sr = sf.read(audio_files["native_32k"], dtype="float32")
    y = np.tile(y, 130 * sr // len(y) + 1)[: 130 * sr]
    path = tmp_path_factory.mktemp("yamnet_long32") / "long32.wav"
    sf.write(path, y, sr, subtype="FLOAT")
    return str(path)


def test_long_recording(bmz_model, upstream, long_file):
    """A file processed in pieces gives the same as upstream on the whole file"""
    scores, embeddings, up = check_against_whole_file(
        bmz_model, upstream, long_file, "130 s, 16 kHz"
    )
    assert_allclose_report(scores, up[0], 1e-5, name="scores")
    assert_allclose_report(embeddings, up[1], 1e-4, name="embeddings")
    mel = bmz_model.generate_logmelspecs([long_file])
    assert_allclose_report(mel, up[2], 1e-3, name="log mel spectrogram")


def test_long_recording_resampled(bmz_model, upstream, long_file_32k):
    """As above, but each piece is resampled separately, which alters its edges"""
    scores, embeddings, up = check_against_whole_file(
        bmz_model, upstream, long_file_32k, "130 s, 32 kHz"
    )
    assert_allclose_report(scores, up[0], LONG_RESAMPLED_ATOL[0], name="scores")
    assert_allclose_report(embeddings, up[1], LONG_RESAMPLED_ATOL[1], name="embeddings")


@pytest.mark.parametrize(
    "n_samples",
    [
        # around the lengths at which upstream, or BMZ's splitting, adds a frame
        1,
        15600,
        15601,
        23280,
        23281,
        944639,
        944640,
        944641,
        944640 + 7920,
        944640 + 7921,
        960000,
        960001,
        944640 + 15600,
        944640 + 15601,
        2 * 944640 + 7920,
        2 * 944640 + 7921,
    ],
)
def test_number_of_frames(bmz_model, upstream, tmp_path, n_samples):
    import soundfile as sf

    path = str(tmp_path / "noise.wav")
    y = np.random.default_rng(0).normal(0, 0.1, n_samples).astype("float32")
    sf.write(path, y, SR, subtype="FLOAT")
    scores, _, up = check_against_whole_file(bmz_model, upstream, path, "noise")
    assert_allclose_report(scores, up[0], NOISE_ATOL, name="scores")


@pytest.mark.parametrize("input_duration", [0.975, 1, 5, 7.3])
def test_input_duration(upstream, long_file, input_duration):
    """The length of the pieces doesn't change the results"""
    from bioacoustics_model_zoo import YAMNet

    scores, _, up = check_against_whole_file(
        YAMNet(input_duration=input_duration),
        upstream,
        long_file,
        f"{input_duration} s pieces",
    )
    assert_allclose_report(scores, up[0], ONE_SAMPLE_ATOL, name="scores")


def test_multiple_files(bmz_model, upstream, audio_files, long_file):
    files = [audio_files["short_0s2"], long_file, audio_files["native_32k"]]
    ups = [run_upstream(upstream, load_mono_16k(f))[0] for f in files]
    df = bmz_model.predict(files, progress_bar=False)
    assert_index(df, [(f, 0, len(u)) for f, u in zip(files, ups)])
    assert_allclose_report(df, np.vstack(ups), 1e-5, name="scores")


@pytest.mark.parametrize("as_columns", [False, True])
def test_clips(bmz_model, upstream, long_file, as_columns):
    """Each clip is scored as upstream scores the clip's audio alone"""
    # not multiples of the hop; the last is longer than input_duration
    clips = [(5.0, 10.0), (20.3, 25.3), (20.3, 21.26), (30.0, 110.0)]
    y = load_mono_16k(long_file)
    ups = [
        run_upstream(upstream, y[round(s * SR) : round(e * SR)])[0] for s, e in clips
    ]
    df = pd.DataFrame(
        [(long_file, s, e) for s, e in clips],
        columns=["file", "start_time", "end_time"],
    )
    if not as_columns:
        df = df.set_index(["file", "start_time", "end_time"])
    scores = bmz_model.predict(df, progress_bar=False)
    assert_index(scores, [(long_file, s, len(u)) for (s, _), u in zip(clips, ups)])
    assert_allclose_report(scores, np.vstack(ups), 1e-5, name="scores")

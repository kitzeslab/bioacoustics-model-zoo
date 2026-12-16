"""HOWLish: BMZ `HOWLish` vs the authors' detection pipeline v1.0.0

Upstream reference: https://github.com/CamposRF/HOWLish, detection_pipeline/ at
commit 84954ba. HOWLish_pipeline.py is a script (paths are set at the top of the
file), so the test imports its vggish_input.py and copies the three short steps it
runs per file: `wrap_frozen_graph` (load the graph), `my_func` (scale an example to
[-1, 1] and score it) and `moving_average`. Both sides run the same frozen graph,
HOWLish_fg_100.pb, downloaded by BMZ.

Upstream's preprocessing (vggish_input.wavfile_to_examples): read the whole file as
int16 / 32768, mix to mono by averaging channels, resample to 8 kHz with resampy
(kaiser_best), log mel spectrogram of the whole file, then consecutive groups of
96 spectrogram frames as examples; a partial group at the end is dropped. The test
reads float32 instead of int16, which is the same for 16-bit files and also
supports the float test recordings.

BMZ loads each example (1.0 s of audio, one every 0.96 s) separately with
opensoundscape, which mixes to mono and resamples each example with soxr_hq.

Requires: tensorflow, resampy, and a clone of https://github.com/CamposRF/HOWLish:
    git clone https://github.com/CamposRF/HOWLish
    HOWLISH_REPO=/path/to/HOWLish pytest parity_tests/test_howlish_parity.py -v
Optional: the authors' toy dataset (2 recordings from the north of Portugal with
wolf howls; link in their README), unzipped, given as
HOWLISH_TOY_DATA=/path/to/toy_data/input/toy_data. The standard test audio has
no howls, so only the toy data has scores > 0.5.

Known differences:
- Resampling: upstream resamples the whole file with resampy, BMZ each example
  with soxr_hq. Audio already at 8 kHz is not resampled.
- Start of an example: the audio loader (librosa) truncates start_time *
  sample_rate, so floating-point error starts some examples one sample early
  (k = 67, 134, 268, 273, 536, ...: 11 of 1,828 examples in a 29 min file).
- Digital silence: upstream's scaling to [-1, 1] divides by zero and gives NaN;
  BMZ scales an all-constant example to -1 and gives a score.

Measured agreement (tensorflow 2.21.0, opensoundscape 0.13.5, resampy 0.4.3,
HOWLish 84954ba, WSL Ubuntu x86_64), max |BMZ - upstream| in scores (0 to 1):
- test audio: 6e-6 per example (1.9e-5 at 48 kHz, resampling), 8e-6 averaged;
  silence: NaN upstream, so not compared
- toy recordings: 0.066 and 0.016 per example (11 of 1,828 and 13 of 1,869
  examples, all starting one sample early; the rest within 1e-5), 0.022 and
  0.0054 averaged over 3 examples
"""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

from conftest import CORNER_CASES, assert_allclose_report, record_score_diffs

import bioacoustics_model_zoo  # imports torch, which must load before tensorflow

pytest.importorskip("resampy", reason="resampy not installed")
tf = pytest.importorskip("tensorflow", reason="tensorflow not installed")

REPO = os.environ.get("HOWLISH_REPO")
if not REPO:
    pytest.skip(
        "set HOWLISH_REPO to a clone of https://github.com/CamposRF/HOWLish",
        allow_module_level=True,
    )
PIPELINE_DIR = Path(REPO) / "detection_pipeline"
TOY_DATA = os.environ.get("HOWLISH_TOY_DATA")

# max |BMZ - upstream| in per-example scores, set from measured differences
TOLERANCES = {
    "native_32k": 1e-5,
    "resampled_48k": 3e-5,  # resampling, measured 1.9e-5
    "resampled_44k1": 1e-5,
    "resampled_22k05": 1e-5,
    "dc_offset": 1e-5,
    "short_0s2": 1e-5,
    "silence": 1e-5,
    "stereo": 1e-5,
    "clipped": 1e-5,
    "nonstandard_37k": 1e-5,
}
# examples that start one sample early differ by up to 0.066 (measured), 0.022
# after the moving average; test_toy_data checks that only those differ
TOY_TOLERANCE = (0.08, 0.03)  # per example, moving average


@pytest.fixture(scope="module")
def checkpoint():
    from bioacoustics_model_zoo.howlish import CHECKPOINTS
    from bioacoustics_model_zoo.utils import download_cached_file, verify_file_sha256

    url, sha256 = CHECKPOINTS["v1.0.0"]
    path = download_cached_file(
        url,
        filename=url.split("/")[-1],
        model_name="howlish",
        model_version="v1.0.0",
        sha256=sha256,
    )
    assert verify_file_sha256(path, sha256)
    return str(path)


@pytest.fixture(scope="module")
def bmz_model(checkpoint):
    from bioacoustics_model_zoo import HOWLish

    return HOWLish(checkpoint_path=checkpoint)


@pytest.fixture(scope="module")
def upstream(checkpoint):
    """(vggish_input module, scoring function) as HOWLish_pipeline.py sets them up"""
    # vggish_input imports mel_features and vggish_params by these names
    sys.path.insert(0, str(PIPELINE_DIR))
    try:
        import vggish_input
    finally:
        sys.path.remove(str(PIPELINE_DIR))

    # wrap_frozen_graph and its call, HOWLish_pipeline.py
    with tf.io.gfile.GFile(checkpoint, "rb") as f:
        graph_def = tf.compat.v1.GraphDef()
        graph_def.ParseFromString(f.read())
    wrapped = tf.compat.v1.wrap_function(
        lambda: tf.compat.v1.import_graph_def(graph_def, name=""), []
    )
    frozen_func = wrapped.prune(
        [wrapped.graph.as_graph_element("x:0")],
        [wrapped.graph.as_graph_element("Identity:0")],
    )

    def my_func(img):  # HOWLish_pipeline.py, unchanged
        img = 2 * ((img - np.min(img)) / (np.max(img) - np.min(img))) - 1
        img = img.astype("float32").reshape(96, -1)
        img = img[np.newaxis, :, :, np.newaxis]
        img_tensor = tf.convert_to_tensor(img)
        prediction = frozen_func(x=img_tensor)
        return prediction[0].numpy()[0, 0]

    return vggish_input, my_func


def moving_average(a, n=3):  # HOWLish_pipeline.py, unchanged
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1 :] / n


def run_upstream(upstream, path):
    """per-example scores, as HOWLish_pipeline.py computes `predictions`"""
    import soundfile as sf

    vggish_input, my_func = upstream
    data, sr = sf.read(path, dtype="float32")
    examples = vggish_input.waveform_to_examples(data, sr)
    with np.errstate(invalid="ignore"):  # silence: 0 / 0, see "Known differences"
        return np.array([my_func(e) for e in examples.reshape(-1, 96 * 64)])


def compare(bmz_model, upstream, path, label, atol, smoothed_atol=None):
    expected = run_upstream(upstream, path)
    raw = bmz_model.predict([path], score_smoothing_window=1, progress_bar=False)
    smoothed = bmz_model.predict([path], progress_bar=False)

    # same examples: as many, one every 0.96 s
    assert len(raw) == len(expected)
    if len(expected) == 0:  # shorter than one example
        assert len(smoothed) == 0
        return
    starts = raw.index.get_level_values("start_time").to_numpy()
    np.testing.assert_allclose(starts, np.arange(len(expected)) * 0.96, atol=1e-9)

    scores = raw["wolf_howl"].to_numpy()
    assert np.isfinite(scores).all()
    finite = np.isfinite(expected)  # upstream gives NaN on digital silence
    if finite.any():
        record_score_diffs(
            "HOWLish", label, scores[finite, None], expected[finite, None], "sigmoid"
        )
        assert_allclose_report(
            scores[finite], expected[finite], atol, name=f"{label} scores"
        )
    if finite.all() and len(expected) >= 3:
        assert_allclose_report(
            smoothed["wolf_howl"],
            moving_average(expected),
            atol if smoothed_atol is None else smoothed_atol,
            name=f"{label} moving average",
        )
    diff = np.abs(scores - expected)[finite]
    if finite.all() and len(expected) >= 3:
        smooth_diff = np.abs(smoothed["wolf_howl"] - moving_average(expected)).max()
    else:
        smooth_diff = 0
    print(
        f"\n[diff] HOWLish {label}: {len(expected)} examples, "
        f"{(~finite).sum()} NaN upstream, max diff {diff.max() if len(diff) else 0:.3g}"
        f" (over 1e-5: examples {np.flatnonzero(diff > 1e-5).tolist()}),"
        f" smoothed {smooth_diff:.3g}"
    )
    return diff


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_test_audio(bmz_model, upstream, audio_files, audio_key):
    compare(
        bmz_model, upstream, audio_files[audio_key], audio_key, TOLERANCES[audio_key]
    )


def test_tolerances_cover_corner_cases():
    assert set(CORNER_CASES) <= set(TOLERANCES)


@pytest.mark.skipif(TOY_DATA is None, reason="set HOWLISH_TOY_DATA")
@pytest.mark.parametrize("name", ["L080_20230522_195840", "L094_20230722_230000"])
def test_toy_data(bmz_model, upstream, name):
    diff = compare(bmz_model, upstream, f"{TOY_DATA}/{name}.WAV", name, *TOY_TOLERANCE)
    # the loader starts example k at int(k * 0.96 * 8000), one sample early
    # where floating point lands just below k * 7680
    k = np.arange(len(diff))
    early = np.round(k * 0.96, 10) * 8000 < k * 7680
    assert set(np.flatnonzero(diff > 1e-5)) <= set(np.flatnonzero(early))

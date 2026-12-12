r"""Nighthawk: BMZ `Nighthawk` vs the upstream `nighthawk` package

Upstream reference: https://github.com/bmvandoren/Nighthawk at tag v0.3.1,
nighthawk/detector.py. `_get_model_predictions` loads the recording with librosa
(mono mix, soxr_hq to 22.05 kHz) 64 windows at a time, slices it into 1 s windows
and runs the SavedModel on each one, giving order, family, group and species
logits. `run_detector_on_files` (what the `nighthawk` command runs) then turns
logits into calibrated probabilities and a table of detections.

BMZ: `Nighthawk().predict(path, clip_step=hop)`, which loads and resamples each
1 s clip separately with opensoundscape (soxr_hq) and returns the logits.

The tests:
1. Weights, class lists and the species-to-group table are upstream's.
2. Logits match with 1 s windows and with the default 0.2 s hop, on the shared recordings, upstream's own test recordings (real
   flight calls) and a 70 s file that spans several of upstream's loading chunks.
3. Clips that BMZ pads match the upstream model on zero-padded audio.
4. Upstream's detection tables are the same when computed from BMZ's logits.

Requires tensorflow and a clone of Nighthawk (the model is in the repository):
    git clone --branch v0.3.1 https://github.com/bmvandoren/Nighthawk
    NIGHTHAWK_REPO=/path/to/Nighthawk pytest parity_tests/test_nighthawk_parity.py -v
Don't pip install upstream: it pins Python 3.10 and TensorFlow 2.12.

Known differences:
- Output: BMZ returns uncalibrated logits for every window and class, with no
  calibration, masking of poorly performing taxa, threshold or merging.
- End of file: upstream drops a trailing partial window, and raises IndexError on
  a recording shorter than 1 s. BMZ pads with zeros (final_clip="extend").
- 0.2 s hop: opensoundscape truncates start_time * sample_rate, so a start time
  stored just below its true value is loaded one sample early. At 22.05 kHz
  these are the only windows whose logits differ at all: with 1e-6 s added to
  every start time, logits and detections are identical to upstream's.

Measured agreement in logits (tensorflow 2.21.0, opensoundscape 0.13.4,
librosa 0.11.0, CPU, macOS arm64), over all four taxonomic levels:
    1 s windows: identical (0) at 22.05 kHz; 6.3e-5 when resampled, 1.7e-4 on
        the 70 s file
    0.2 s hop: 0.097 on upstream's 22.05 kHz recordings, 0.027 on the others
    detections: same rows; probabilities within 3e-4 with upstream's default
        settings, 8.3e-3 with threshold 50 and no masking or merging
"""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import (
    CORNER_CASES,
    SOURCE_AUDIO,
    assert_allclose_report,
    assert_same_top_k,
    record_score_diffs,
)

pytest.importorskip("tensorflow", reason="tensorflow not installed")

REPO = os.environ.get("NIGHTHAWK_REPO")
if not REPO:
    pytest.skip(
        "set NIGHTHAWK_REPO to a clone of https://github.com/bmvandoren/Nighthawk",
        allow_module_level=True,
    )
REPO = Path(REPO).expanduser().resolve()
if not (REPO / "nighthawk" / "detector.py").exists():
    pytest.skip(f"{REPO} has no nighthawk/detector.py", allow_module_level=True)

VERSION = "v0.3.1"
SR = 22050
LEVELS = ("order", "family", "group", "species")  # the order the model returns them
LEVEL_FILES = {
    "order": "orders",
    "family": "families",
    "group": "groups",
    "species": "species",
}
UPSTREAM_RECORDINGS = ("test1", "test2", "test3", "test3_32000")
AUDIO_KEYS = (
    (
        "native_32k",
        "resampled_48k",
        "resampled_44k1",
        "resampled_22k05",
        "dc_offset",
        "long_70s",
    )
    + tuple(k for k in CORNER_CASES if k != "short_0s2")  # upstream fails on < 1 s
    + UPSTREAM_RECORDINGS
)
KEYS_22K05 = ("resampled_22k05", "test1", "test2", "test3")

# max |BMZ - upstream| in logits
SAME_SAMPLES_ATOL = 1e-5  # no resampling, same samples
RESAMPLED_ATOL = 5e-4  # BMZ resamples per clip, upstream per 64-window chunk
SHIFTED_ATOL = 0.15  # 0.2 s hop: some windows start one sample early
PADDED_ATOL = 5e-4
# calibrated probability of a detection. Only the shifted windows differ by more
# than 2e-5; calibration makes probabilities change quickly near the threshold
PROB_ATOL = 0.02


@pytest.fixture(scope="module")
def detector():
    sys.path.insert(0, str(REPO))
    try:
        from nighthawk import detector
    finally:
        sys.path.remove(str(REPO))
    assert Path(detector.__file__).resolve().is_relative_to(REPO)
    return detector


@pytest.fixture(scope="module")
def upstream_model(detector):
    return detector._load_model()


@pytest.fixture(scope="module")
def bmz_model():
    from bioacoustics_model_zoo import Nighthawk

    return Nighthawk(version=VERSION)


@pytest.fixture(scope="module")
def recordings(audio_files, tmp_path_factory):
    """The shared recordings, upstream's test recordings, and a 70 s recording"""
    import soundfile as sf

    files = dict(audio_files)
    for name in UPSTREAM_RECORDINGS:
        files[name] = str(REPO / "test_inputs" / f"{name}.wav")
    y, sr = sf.read(SOURCE_AUDIO, dtype="float32")
    path = tmp_path_factory.mktemp("nighthawk") / "long_70s.wav"
    sf.write(path, np.tile(y, 7), sr, subtype="FLOAT")
    files["long_70s"] = str(path)
    return files


def run_upstream(detector, model, path, hop):
    """Upstream logits: {level: (n_windows, n_classes)}"""
    predictions, _, _ = detector._get_model_predictions(model, path, 1, hop)
    return dict(zip(LEVELS, predictions))


def run_bmz(model, path, hop):
    return model.predict(str(path), progress_bar=False, clip_step=hop)


def start_times(result):
    return result["species"].index.get_level_values("start_time").to_numpy()


def compare(detector, upstream_model, bmz_model, path, hop, audio_key):
    """Check segmentation, record differences; return BMZ and upstream logits and start times

    BMZ's results are cut to upstream's windows. Any further BMZ windows must be
    the ones padded past the end of the file.
    """
    import soundfile as sf

    expected = run_upstream(detector, upstream_model, path, hop)
    result = run_bmz(bmz_model, path, hop)
    n = len(expected["species"])
    starts = start_times(result)
    np.testing.assert_allclose(starts[:n], np.arange(n) * hop, atol=1e-6)
    assert (starts[n:] + 1 > sf.info(path).duration - 1e-6).all()

    actual = {}
    for level in LEVELS:
        assert result[level].index.equals(result["species"].index)
        actual[level] = result[level].to_numpy()[:n]
        assert np.isfinite(actual[level]).all()
        record_score_diffs(
            f"Nighthawk hop {hop:g}s",
            audio_key,
            actual[level],
            expected[level],
            scale="logit",
            name=level,
        )
    return actual, expected, starts[:n]


def test_same_weights():
    from bioacoustics_model_zoo.cache import get_model_cache_dir

    # BMZ must have downloaded the model already, whichever test runs first
    from bioacoustics_model_zoo import Nighthawk

    Nighthawk(version=VERSION)
    name = "saved_model_with_preprocessing"
    bmz_dir = Path(get_model_cache_dir("nighthawk", model_version=VERSION)) / name
    upstream_dir = REPO / "nighthawk" / name
    for file in (
        "saved_model.pb",
        "variables/variables.index",
        "variables/variables.data-00000-of-00001",
    ):
        bmz_hash, upstream_hash = (
            hashlib.sha256((d / file).read_bytes()).hexdigest()
            for d in (bmz_dir, upstream_dir)
        )
        assert bmz_hash == upstream_hash, f"{file} differs from upstream's"


def test_same_classes(bmz_model, recordings):
    taxonomy = REPO / "nighthawk" / "taxonomy"
    result = run_bmz(bmz_model, recordings["test1"], 1.0)
    for level, file in LEVEL_FILES.items():
        expected = (taxonomy / f"{file}.txt").read_text().split()
        assert list(bmz_model.classes[file]) == expected
        assert list(result[level].columns) == expected
    pd.testing.assert_frame_equal(
        bmz_model.species_to_groups, pd.read_csv(taxonomy / "groups_ebird_codes.csv")
    )


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_logits(detector, upstream_model, bmz_model, recordings, audio_key):
    """1 s windows, no overlap"""
    actual, expected, _ = compare(
        detector, upstream_model, bmz_model, recordings[audio_key], 1.0, audio_key
    )
    atol = SAME_SAMPLES_ATOL if audio_key in KEYS_22K05 else RESAMPLED_ATOL
    for level in LEVELS:
        name = f"{audio_key} {level}"
        assert_allclose_report(actual[level], expected[level], atol=atol, name=name)
        assert_same_top_k(actual[level], expected[level], k=3, name=name)


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_logits_overlapping(detector, upstream_model, bmz_model, recordings, audio_key):
    """Upstream's default 0.2 s hop"""
    actual, expected, starts = compare(
        detector, upstream_model, bmz_model, recordings[audio_key], 0.2, audio_key
    )
    for level in LEVELS:
        assert_allclose_report(
            actual[level],
            expected[level],
            atol=SHIFTED_ATOL,
            name=f"{audio_key} {level}",
        )
    if audio_key in KEYS_22K05:
        # everything but the windows that start one sample early must be identical
        exact = (starts * SR).astype(int) == np.round(starts * SR).astype(int)
        assert exact.mean() > 0.7
        for level in LEVELS:
            assert_allclose_report(
                actual[level][exact],
                expected[level][exact],
                atol=SAME_SAMPLES_ATOL,
                name=f"{audio_key} {level}, unshifted windows",
            )


@pytest.mark.parametrize("audio_key", ["short_0s2", "native_32k", "test3"])
def test_padded_clip(upstream_model, bmz_model, recordings, audio_key):
    """BMZ's final, padded clip vs the upstream model on zero-padded audio"""
    import librosa
    import soundfile as sf

    path = recordings[audio_key]
    result = run_bmz(bmz_model, path, 1.0)
    start = start_times(result)[-1]
    assert start + 1 > sf.info(path).duration
    y, sr = sf.read(path, dtype="float32")
    y = y[int(start * sr) :]
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    # BMZ pads after resampling; the other order differs by 0.03 logits
    y = librosa.util.fix_length(y, size=SR)
    for level, logits in zip(LEVELS, upstream_model(y)):
        assert_allclose_report(
            result[level].to_numpy()[-1:],
            np.asarray(logits),
            atol=PADDED_ATOL,
            name=f"{audio_key} {level}",
        )


DETECTION_SETTINGS = {
    "defaults": {},
    "permissive": dict(
        threshold=50, merge_overlaps=False, drop_uncertain=False, mask_ap_threshold=0
    ),
}


@pytest.mark.parametrize("settings", DETECTION_SETTINGS)
@pytest.mark.parametrize("audio_key", UPSTREAM_RECORDINGS)
def test_detections(
    detector, bmz_model, recordings, tmp_path, monkeypatch, audio_key, settings
):
    """Upstream's detection CSVs, from upstream's logits and from BMZ's"""
    path = Path(recordings[audio_key])

    def detections(name):
        detector.run_detector_on_files(
            [path],
            output_dir_path=tmp_path / name,
            quiet=True,
            **DETECTION_SETTINGS[settings],
        )
        return pd.read_csv(tmp_path / name / f"{path.stem}_detections.csv")

    expected = detections("upstream")
    n_windows = len(
        list(detector._generate_model_inputs(str(path), 1, 0.2))
    )  # BMZ has extra, padded windows

    calls = []

    def bmz_predictions(model, file_path, input_dur, hop_dur, target_sr=SR):
        calls.append(hop_dur)
        result = run_bmz(bmz_model, file_path, hop_dur)
        predictions = [result[level].to_numpy()[:n_windows] for level in LEVELS]
        return predictions, [], n_windows

    monkeypatch.setattr(detector, "_get_model_predictions", bmz_predictions)
    actual = detections("bmz")
    assert calls == [0.2], "upstream did not use BMZ's predictions"

    assert len(expected) > 0
    probs = [c for c in expected if c.startswith("prob")]
    pd.testing.assert_frame_equal(
        actual.drop(columns=probs), expected.drop(columns=probs)
    )
    for c in probs:
        a, e = actual[c].to_numpy(float), expected[c].to_numpy(float)
        assert (np.isnan(a) == np.isnan(e)).all()
        ok = ~np.isnan(e)
        if ok.any():
            assert_allclose_report(a[ok], e[ok], atol=PROB_ATOL, name=c)
            print(f"[diff] {audio_key} {settings} {c}: {np.abs(a - e)[ok].max():.2g}")


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="BMZ bug: a clip that can't be loaded gets the scores of the first clip",
)
def test_unreadable_clip_is_nan(bmz_model, recordings):
    """A clip that fails to load must not get scores (upstream raises an error)"""
    clips = pd.MultiIndex.from_tuples(
        [(recordings["test1"], 3.0, 4.0), ("/does/not/exist.wav", 0.0, 1.0)],
        names=["file", "start_time", "end_time"],
    )
    result = bmz_model.predict(pd.DataFrame(index=clips), progress_bar=False)
    for level in LEVELS:
        assert np.isfinite(result[level].iloc[0]).all()
        assert result[level].iloc[1].isna().all()

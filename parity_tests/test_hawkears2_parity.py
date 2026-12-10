"""HawkEars v2: BMZ `HawkEars2` vs the upstream `hawkears` package

Upstream reference: hawkears.commands._analyze.analyze, the function behind the
`hawkears analyze` command, run on the same checkpoints and config as BMZ
(data_root = the BMZ cache directory):

    analyze(input_path=..., recording_paths=[...], rtype=None, return_results=True,
            label_field="names", data_root=..., region=..., date=..., ...)

BMZ runs HawkEars' own Analyzer, so differences can only come from the BMZ
wrapper: config overrides (low-band classifier, ensemble size, label field,
heuristics), file handling, and how frame maps and labels are turned into
DataFrames. These tests check that wrapper.

Upstream per recording: the ensemble scores 0.25 s frames from staggered 3 s
spectrograms; the low-band model adds grouse scores; the heuristics manager
adjusts the frame map; `_update_frame_map` sets excluded classes and classes
that are rare at the location and date to a filler value; labels are built
from the frame map. The test temporarily wraps upstream
`Analyzer._update_frame_map` to record the frame map before that step and
which classes the step filters. The wrapper does not change upstream output.

What is compared:
- `label()` against the detections upstream returns: same rows, same scores.
- `predict_frames()` against the upstream frame map before `_update_frame_map`.
  With a location, classes that upstream filtered as rare must be NaN in BMZ
  and all other classes must be unchanged. (BMZ does not apply the exclude
  list to frame scores; that is documented behavior.)
- `predict()` clip scores against the maximum of the upstream frame map over
  each clip.
- `heuristics=False` with the low-band classifier off, against upstream with
  `heuristics_manager: null` in the config.

Not compared: `heuristics=False` with the low-band classifier on. BMZ then runs
only the low-band heuristic, which upstream cannot be configured to do.

Requires: pip install "hawkears>=2.3.0" (the BMZ HawkEars2 dependency)

Recordings: native_32k, resampled_48k and the corner cases in
conftest.CORNER_CASES (0.2 s file, silence, stereo, clipped 16-bit, 37 kHz).
Upstream skips the 0.2 s file (too short for one spectrogram); BMZ returns no
rows for it, which the tests check.

Measured agreement (hawkears 2.3.0, britekit 1.8.4, BMZ 0.13.4+, MPS, macOS arm64):
    every recording and case: max |diff| 0 for labels, frame scores and clip
    scores (on the sigmoid and logit scales). Tests use SCORE_ATOL = 1e-5.
    Note: both sides score digital silence above 0.5 for some classes (13 frame
    scores by default).
    An earlier one-off check of predict_frames(heuristics=True) against the
    stock Analyzer found max |diff| 0.
"""

import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from conftest import CORNER_CASES, assert_allclose_report, record_score_diffs

pytest.importorskip("hawkears", reason="upstream `hawkears` package not installed")

# BMZ and upstream run the same code on the same device; allow only float noise
SCORE_ATOL = 1e-5

AUDIO_KEYS = ("native_32k", "resampled_48k") + CORNER_CASES

# Each case is (BMZ keyword arguments, matching upstream analyze() keyword
# arguments, upstream config overrides written to a YAML file)
CASES = {
    "default": ({}, {}, None),
    "no_lowband": (
        {"include_lowband_classifier": False},
        {"low_band": False},
        None,
    ),
    "no_heuristics_2_models": (
        {"heuristics": False, "include_lowband_classifier": False, "max_models": 2},
        {"low_band": False, "max_models": 2},
        "hawkears:\n  heuristics_manager: null\n",
    ),
    "region_date": (
        {"region": "CA-ON", "date": "0601"},
        {"region": "CA-ON", "date": "0601"},
        None,
    ),
    "latlon_winter": (
        {"lat": 45.4, "lon": -75.7, "date": "0115"},
        {"lat": 45.4, "lon": -75.7, "date": "0115"},
        None,
    ),
}


@pytest.fixture(scope="module")
def bmz_model():
    from bioacoustics_model_zoo import HawkEars2

    return HawkEars2()


@pytest.fixture(scope="module")
def recordings(audio_files, tmp_path_factory):
    """The test recordings in one folder: upstream takes a folder plus a path list"""
    folder = tmp_path_factory.mktemp("hawkears_audio")
    paths = []
    for key in AUDIO_KEYS:
        dest = folder / f"{key}.wav"
        shutil.copy(audio_files[key], dest)
        paths.append(str(dest))
    return folder, paths


@contextmanager
def capture_upstream_frame_maps():
    """Record each recording's frame map before `_update_frame_map`, and which
    classes `_update_frame_map` filters (excluded or rare)"""
    from hawkears.core.analyzer import Analyzer

    original = Analyzer._update_frame_map
    captured = {}

    def wrapper(self, frame_map, recording_path):
        # upstream overwrites filtered classes with 0 or -1, so a probe of 2s
        # shows every class it filters, even ones whose scores are already 0
        probe = np.full((1, frame_map.shape[1]), 2.0, dtype=frame_map.dtype)
        original(self, probe, recording_path)
        filtered = probe[0] != 2.0
        captured[str(recording_path)] = (frame_map.copy(), filtered)
        return original(self, frame_map, recording_path)

    Analyzer._update_frame_map = wrapper
    try:
        yield captured
    finally:
        Analyzer._update_frame_map = original


def run_upstream(bmz_model, folder, paths, analyze_kwargs, cfg_yaml, tmp_path):
    """Upstream detections DataFrame and {path: (frames, filtered_classes)}"""
    import pandas as pd
    from hawkears.commands._analyze import analyze

    cfg_path = None
    if cfg_yaml is not None:
        cfg_path = tmp_path / "upstream_cfg.yaml"
        cfg_path.write_text(cfg_yaml)

    with capture_upstream_frame_maps() as frame_maps:
        result = analyze(
            cfg_path=None if cfg_path is None else str(cfg_path),
            input_path=str(folder),
            output_path=str(tmp_path / "upstream_out"),
            rtype=None,  # no output files
            recording_paths=paths,
            return_results=True,
            label_field="names",
            data_root=bmz_model.cache_dir,
            quiet=True,
            raise_errors=True,
            **analyze_kwargs,
        )
    assert result is not None, "upstream analyze() returned no result"
    detections = pd.DataFrame(
        [
            {
                "file": str(d.recording_path),
                "start_time": d.start_time,
                "end_time": d.end_time,
                "class": d.species,
                "score": d.score,
            }
            for d in result.detections
        ],
        columns=["file", "start_time", "end_time", "class", "score"],
    )
    return detections, frame_maps


@pytest.fixture(scope="module", params=list(CASES))
def case(request, bmz_model, recordings, tmp_path_factory):
    """Run upstream once per case; BMZ runs inside each test"""
    bmz_kwargs, analyze_kwargs, cfg_yaml = CASES[request.param]
    folder, paths = recordings
    tmp_path = tmp_path_factory.mktemp(f"upstream_{request.param}")
    detections, frame_maps = run_upstream(
        bmz_model, folder, paths, analyze_kwargs, cfg_yaml, tmp_path
    )
    return {
        "name": request.param,
        "bmz_kwargs": bmz_kwargs,
        "paths": paths,
        "detections": detections,
        "frame_maps": frame_maps,
    }


def _sorted(df):
    return df.sort_values(["file", "class", "start_time"]).reset_index(drop=True)


def test_same_checkpoints_and_classes(bmz_model):
    """BMZ and upstream load the same config, so they share checkpoints and classes"""
    from hawkears.core.config_loader import get_config

    upstream_cfg = get_config(data_root=bmz_model.cache_dir)
    assert bmz_model.cfg.misc.ckpt_folder == upstream_cfg.misc.ckpt_folder
    upstream_cfg.infer.label_field = "names"
    assert list(bmz_model.classes) == bmz_model._class_names(upstream_cfg)


def test_labels_match(bmz_model, case):
    bmz = bmz_model.label(case["paths"], progress_bar=False, **case["bmz_kwargs"])
    up = case["detections"]
    if case["name"] == "default":
        assert (
            len(up) > 0
        ), "upstream produced no detections; test audio is not informative"
    # with location filtering, no detections can remain (latlon_winter); BMZ must agree

    bmz, up = _sorted(bmz), _sorted(up)
    assert len(bmz) == len(up), f"BMZ has {len(bmz)} labels, upstream {len(up)}"
    if len(up) == 0:
        return
    for col in ["file", "class"]:
        mismatched = (bmz[col] != up[col]).to_numpy()
        assert not mismatched.any(), (
            f"{col} differs in {mismatched.sum()} rows, first:\n"
            f"BMZ {bmz[mismatched].head(3).to_dict('records')}\n"
            f"upstream {up[mismatched].head(3).to_dict('records')}"
        )
    np.testing.assert_allclose(bmz["start_time"], up["start_time"], atol=1e-9)
    np.testing.assert_allclose(bmz["end_time"], up["end_time"], atol=1e-9)
    assert_allclose_report(
        bmz["score"], up["score"], atol=SCORE_ATOL, name="label scores"
    )


def test_frame_scores_match(bmz_model, case):
    kwargs = {"heuristics": True, **case["bmz_kwargs"]}
    bmz = bmz_model.predict_frames(case["paths"], progress_bar=False, **kwargs)
    for path in case["paths"]:
        if _skipped_upstream(case, path, bmz):
            continue
        before, filtered = case["frame_maps"][path]
        frames = bmz.loc[path].to_numpy(dtype=np.float64)
        assert (
            frames.shape == before.shape
        ), f"{path}: BMZ {frames.shape} frames vs upstream {before.shape}"

        # classes upstream filters as rare (filtered, but not on the exclude
        # list) must be NaN in BMZ; nothing else may be NaN
        rare = filtered & _included_classes(bmz_model)
        nan_cols = np.isnan(frames).all(axis=0)
        assert not (np.isnan(frames) & ~nan_cols).any(), "partial-NaN columns in BMZ"
        assert np.array_equal(nan_cols, rare), (
            f"{path}: NaN classes in BMZ {list(bmz.columns[nan_cols & ~rare])} "
            f"not filtered upstream; filtered upstream but not NaN in BMZ "
            f"{list(bmz.columns[rare & ~nan_cols])}"
        )
        if case["name"] in ("region_date", "latlon_winter"):
            assert rare.any(), "location case filtered no classes; check region data"

        record_score_diffs(
            f"HawkEars2 frames ({case['name']})",
            Path(path).stem,
            frames[:, ~nan_cols],
            before[:, ~nan_cols],
            "sigmoid",
            name="frame scores",
        )
        assert_allclose_report(
            frames[:, ~nan_cols],
            before[:, ~nan_cols],
            atol=SCORE_ATOL,
            name=f"frame scores ({case['name']})",
        )


def _skipped_upstream(case, path, bmz):
    """True if upstream made no frame map for `path`; BMZ must then return no rows

    Upstream skips recordings too short for one spectrogram (the 0.2 s file).
    """
    if path in case["frame_maps"]:
        return False
    files = bmz.index.get_level_values(0)
    assert path not in set(files), f"{path}: upstream skipped it, BMZ returned rows"
    return True


def _included_classes(bmz_model):
    """Boolean mask of classes not on the config's exclude list"""
    from hawkears.core.class_manager import ClassManager

    class_mgr = ClassManager(bmz_model.cfg)
    n_classes = len(bmz_model.classes)
    return np.array(
        [class_mgr.class_info_by_index(i).include for i in range(n_classes)]
    )


def test_clip_scores_are_frame_maxima(bmz_model, case):
    """predict() scores each 3 s clip with the maximum upstream frame score in it"""
    if case["name"] != "default":
        pytest.skip("clip aggregation does not depend on the inference settings")
    bmz = bmz_model.predict(case["paths"], progress_bar=False, heuristics=True)
    fps = bmz_model.cfg.train.sed_fps
    for path in case["paths"]:
        if _skipped_upstream(case, path, bmz):
            continue
        before, _ = case["frame_maps"][path]
        clips = bmz.loc[path]
        starts = clips.index.get_level_values("start_time").to_numpy()
        ends = clips.index.get_level_values("end_time").to_numpy()
        np.testing.assert_allclose(starts, np.arange(len(clips)) * 3.0)
        expected = np.stack(
            [
                before[int(round(s * fps)) : int(round(e * fps))].max(axis=0)
                for s, e in zip(starts, ends)
            ]
        )
        record_score_diffs(
            "HawkEars2 clips (default)",
            Path(path).stem,
            clips.to_numpy(dtype=np.float64),
            expected,
            "sigmoid",
            name="clip scores",
        )
        assert_allclose_report(
            clips.to_numpy(dtype=np.float64),
            expected,
            atol=SCORE_ATOL,
            name="clip scores",
        )

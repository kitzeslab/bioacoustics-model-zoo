"""HawkEars v2: OpenVINO (and, once BMZ supports them, ONNX Runtime / CoreML) vs PyTorch

HawkEars2 runs britekit models. britekit picks the runtime itself: with
`openvino` installed and device "cpu" it runs the `.onnx` files that ship next to the
checkpoints through OpenVINO; otherwise it runs the `.ckpt` files with PyTorch.
No BMZ code is involved in that choice, so this test needs no patching.

Reference: PyTorch on CPU (`openvino` hidden from britekit's import check), the
same device as the OpenVINO run, so only the runtime differs.

Compared, with heuristics and the low-band classifier on (the default pipeline):
- `predict_frames()`: frame scores (sigmoid scale)
- `predict()`: clip scores
- `label()`: detections (same rows; scores)

ONNX Runtime and CoreML are not in this file yet: HawkEars2 has no `format`
argument, and britekit has no hook to run them without patching its classes.

Requires: pip install openvino (an `openvino` that is not installed skips the test)
"""

import sys
from contextlib import contextmanager

import numpy as np
import pytest

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    record_score_diffs,
)

pytest.importorskip("hawkears", reason="upstream `hawkears` package not installed")
pytest.importorskip("openvino", reason="openvino not installed")

AUDIO_KEYS = ("native_32k", "resampled_48k") + CORNER_CASES

# score tolerance on the sigmoid scale
SCORE_ATOL = 2e-2


@contextmanager
def openvino_hidden():
    """Make britekit's `find_spec("openvino")` check fail, so it runs PyTorch"""
    saved = sys.modules.get("openvino", "absent")
    sys.modules["openvino"] = None
    try:
        yield
    finally:
        if saved == "absent":
            del sys.modules["openvino"]
        else:
            sys.modules["openvino"] = saved


@pytest.fixture(scope="module")
def model():
    from bioacoustics_model_zoo import HawkEars2

    return HawkEars2()


@pytest.fixture(scope="module")
def paths(audio_files):
    return [str(audio_files[k]) for k in AUDIO_KEYS]


def _run_both(fn):
    """(torch result, openvino result) of fn(), both on CPU"""
    with openvino_hidden():
        ref = fn()
    return ref, fn()


def _skipped(df, path):
    """True if a recording has no rows (too short for one spectrogram)"""
    return path not in set(df.index.get_level_values(0))


def test_frame_scores(model, paths):
    ref, ov = _run_both(
        lambda: model.predict_frames(
            paths, device="cpu", heuristics=True, progress_bar=False
        )
    )
    assert ref.shape == ov.shape
    for path in paths:
        if _skipped(ref, path):
            assert _skipped(ov, path)
            continue
        a, b = ov.loc[path].to_numpy(np.float64), ref.loc[path].to_numpy(np.float64)
        record_score_diffs(
            "HawkEars2 openvino vs torch (frames)",
            path.rsplit("/", 1)[-1],
            a,
            b,
            "sigmoid",
            name="frame scores",
        )
        assert_allclose_report(a, b, atol=SCORE_ATOL, name="frame scores")


def test_clip_scores(model, paths):
    ref, ov = _run_both(
        lambda: model.predict(paths, device="cpu", heuristics=True, progress_bar=False)
    )
    assert ref.shape == ov.shape
    for path in paths:
        if _skipped(ref, path):
            continue
        a, b = ov.loc[path].to_numpy(np.float64), ref.loc[path].to_numpy(np.float64)
        record_score_diffs(
            "HawkEars2 openvino vs torch (clips)",
            path.rsplit("/", 1)[-1],
            a,
            b,
            "sigmoid",
            name="clip scores",
        )
        assert_allclose_report(a, b, atol=SCORE_ATOL, name="clip scores")


def test_labels(model, paths):
    ref, ov = _run_both(lambda: model.label(paths, device="cpu", progress_bar=False))
    key = ["file", "class", "start_time"]
    ref = ref.sort_values(key).reset_index(drop=True)
    ov = ov.sort_values(key).reset_index(drop=True)
    assert len(ref) > 0, "no detections: test audio is not informative"
    assert len(ov) == len(ref), f"openvino {len(ov)} labels, torch {len(ref)}"
    assert (ov["class"] == ref["class"]).all()
    assert (ov["file"] == ref["file"]).all()
    assert_allclose_report(ov["score"], ref["score"], atol=SCORE_ATOL, name="labels")

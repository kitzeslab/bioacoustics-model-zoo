"""Shared fixtures and helpers for source-parity tests.

Parity tests run a Bioacoustics Model Zoo (BMZ) model and the model's original
(upstream) implementation on the same audio and compare the numeric outputs.
See parity_tests/README.md.
"""

from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_AUDIO = REPO_ROOT / "tests" / "data" / "birds_10s.wav"  # 32 kHz mono, 10.13 s


@pytest.fixture(scope="session")
def audio_files(tmp_path_factory):
    """Test recordings keyed by name, all derived from tests/data/birds_10s.wav

    - "native_32k": the original 32 kHz file (no resampling for BirdNET V3 or Perch v2)
    - "resampled_48k", "resampled_44k1": downsampling paths
    - "resampled_22k05": upsampling path
    - "dc_offset": original audio plus a constant offset of 0.02 (exercises
      DC removal/normalization steps)

    Corner cases (see CORNER_CASES):
    - "short_0s2": 0.2 s of the original (0.8-1.0 s, the loudest part), far
      shorter than any model's clip, so it is padded
    - "silence": 5 s of digital silence (all zeros) at 32 kHz
    - "stereo": 2 channels at 32 kHz: left is the original, right is the
      original at half amplitude delayed by 0.25 s, so the mono mix differs
      from either channel
    - "clipped": the original amplified so that about 2% of samples clip at
      +/-1, written as 16-bit PCM like a recorder would
    - "nonstandard_37k": resampled to 37 kHz, a rate no model uses

    Derived files are written as 32-bit float WAV so no quantization is added.
    """
    import librosa
    import soundfile as sf

    out = tmp_path_factory.mktemp("parity_audio")
    y, sr = sf.read(SOURCE_AUDIO, dtype="float32")
    files = {"native_32k": str(SOURCE_AUDIO)}
    for name, target_sr in [
        ("resampled_48k", 48000),
        ("resampled_44k1", 44100),
        ("resampled_22k05", 22050),
    ]:
        z = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_vhq")
        path = out / f"{name}.wav"
        sf.write(path, z, target_sr, subtype="FLOAT")
        files[name] = str(path)
    path = out / "dc_offset.wav"
    sf.write(path, y + 0.02, sr, subtype="FLOAT")
    files["dc_offset"] = str(path)

    def write(name, data, rate, subtype="FLOAT"):
        path = out / f"{name}.wav"
        sf.write(path, data, rate, subtype=subtype)
        files[name] = str(path)

    write("short_0s2", y[int(0.8 * sr) : int(1.0 * sr)], sr)
    write("silence", np.zeros(5 * sr, dtype=np.float32), sr)
    delay = int(0.25 * sr)
    right = np.concatenate([np.zeros(delay, dtype=np.float32), 0.5 * y[:-delay]])
    write("stereo", np.stack([y, right], axis=1), sr)
    gain = 1.0 / np.percentile(np.abs(y), 98)
    write("clipped", np.clip(y * gain, -1.0, 1.0), sr, subtype="PCM_16")
    z = librosa.resample(y, orig_sr=sr, target_sr=37000, res_type="soxr_vhq")
    write("nonstandard_37k", z, 37000)
    return files


# the corner-case recordings in `audio_files`; see its docstring
CORNER_CASES = ("short_0s2", "silence", "stereo", "clipped", "nonstandard_37k")


def perch_hoplite_input(model, audio_path, audio_key, like_bmz):
    """Audio array to pass to a perch_hoplite model's .embed()

    With like_bmz=False this is what perch_hoplite does itself
    (audio_io.load_audio). With like_bmz=True, "stereo" is given as the channel
    mean, as BMZ prepares it: perch_hoplite cannot process stereo (frame_audio
    pads the channel axis to a full window and runs out of memory).
    """
    import soundfile as sf
    from perch_hoplite import audio_io

    if like_bmz and audio_key == "stereo":
        audio, sr = sf.read(audio_path, dtype="float32")
        assert sr == model.sample_rate, "corner-case files are at the model rate"
        return audio.mean(axis=1)
    return audio_io.load_audio(audio_path, model.sample_rate)


## Score-difference report, printed at the end of the pytest run ##

_SCORE_REPORT = []
_PROB_EPS = 1e-7  # probabilities are clipped to [eps, 1-eps] before taking logits


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(p, _PROB_EPS, 1 - _PROB_EPS)
    return np.log(p) - np.log1p(-p)


def record_score_diffs(model, audio_key, actual, expected, scale, name="scores"):
    """Record BMZ vs upstream score differences on both the logit and sigmoid scales

    Args:
        model: label for the report, e.g. "BirdNET_V2 fp32 scipy"
        audio_key: which test recording
        actual, expected: BMZ and upstream scores, (n_clips, n_classes)
        scale: "logit" if the scores are logits, "sigmoid" if they are
            probabilities (logits are then recovered with probabilities
            clipped to [1e-7, 1 - 1e-7], so the logit difference is not
            meaningful for scores near 0 or 1)
        name: which output, e.g. "scores" or "clip scores"

    Records, for each scale, the max |difference| over all scores and over the
    "positive" scores only: those where BMZ or upstream has logit > 0
    (sigmoid > 0.5), which are the ones a user would act on.

    Returns:
        the recorded row (a dict)
    """
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    assert a.shape == e.shape, f"{name}: shape {a.shape} vs {e.shape}"
    if scale == "logit":
        a_logit, e_logit = a, e
        a_sig, e_sig = _sigmoid(a), _sigmoid(e)
    elif scale == "sigmoid":
        a_sig, e_sig = a, e
        a_logit, e_logit = _logit(a), _logit(e)
    else:
        raise ValueError(f"scale must be 'logit' or 'sigmoid', got {scale!r}")
    positive = (a_logit > 0) | (e_logit > 0)

    def max_abs(x, y, mask=None):
        d = np.abs(x - y)
        if mask is not None:
            d = d[mask]
        return float(d.max()) if d.size else float("nan")

    row = {
        "model": model,
        "audio": audio_key,
        "output": name,
        "native scale": scale,
        "logit max": max_abs(a_logit, e_logit),
        "logit max (pos)": max_abs(a_logit, e_logit, positive),
        "sigmoid max": max_abs(a_sig, e_sig),
        "sigmoid max (pos)": max_abs(a_sig, e_sig, positive),
        "n pos": int(positive.sum()),
    }
    _SCORE_REPORT.append(row)
    return row


def pytest_terminal_summary(terminalreporter):
    """Print every recorded score difference as a table"""
    if not _SCORE_REPORT:
        return
    import pandas as pd

    df = pd.DataFrame(_SCORE_REPORT).drop_duplicates()
    terminalreporter.write_sep("=", "BMZ vs upstream score differences (max |diff|)")
    terminalreporter.write_line(
        "(pos) = only scores where BMZ or upstream has logit > 0, i.e. sigmoid > 0.5"
    )
    with pd.option_context(
        "display.max_rows", None, "display.width", 250, "display.max_columns", None
    ):
        terminalreporter.write_line(
            df.to_string(index=False, float_format=lambda x: f"{x:.2g}")
        )


def assert_allclose_report(actual, expected, atol, rtol=0.0, name="output"):
    """np.testing-style closeness check with a diagnostic failure message

    Reports max abs difference, where it occurs, and the fraction of elements
    outside tolerance, which is more useful than a raw array dump when
    deciding whether a discrepancy is numerical noise or a real divergence.
    """
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert (
        actual.shape == expected.shape
    ), f"{name}: shape mismatch, BMZ {actual.shape} vs upstream {expected.shape}"
    diff = np.abs(actual - expected)
    bad = diff > atol + rtol * np.abs(expected)
    if bad.any():
        loc = np.unravel_index(np.argmax(diff), diff.shape)
        raise AssertionError(
            f"{name}: {bad.sum()} / {bad.size} elements ({bad.mean():.2%}) exceed "
            f"atol={atol}, rtol={rtol}. Max abs diff {diff.max():.3g} at index {loc} "
            f"(BMZ {actual[loc]:.6g}, upstream {expected[loc]:.6g}). "
            f"Upstream value range [{expected.min():.4g}, {expected.max():.4g}]."
        )


def assert_same_top_k(actual, expected, k=5, name="scores"):
    """Each row's top-k class indices must be identical and in the same order"""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    top_a = np.argsort(-actual, axis=1, kind="stable")[:, :k]
    top_e = np.argsort(-expected, axis=1, kind="stable")[:, :k]
    mismatched = np.where((top_a != top_e).any(axis=1))[0]
    assert len(mismatched) == 0, (
        f"{name}: top-{k} classes differ in rows {mismatched.tolist()}: "
        f"BMZ {top_a[mismatched].tolist()} vs upstream {top_e[mismatched].tolist()}"
    )

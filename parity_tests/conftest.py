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
    return files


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

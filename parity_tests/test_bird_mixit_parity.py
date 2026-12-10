"""Bird MixIT: BMZ `BirdMixIT` (PyTorch port) vs BMZ `SeparationModel` (Google's TF checkpoints)

Upstream reference: Google's bird MixIT TensorFlow checkpoints
(google-research/sound-separation, models/bird_mixit), run through the TF1
graph with BMZ's `SeparationModel`, which follows Google's
models/tools/process_wav.py:

    SeparationModel(checkpoint).separate_waveform(waveform)

`BirdMixIT` is a PyTorch port (github.com/matijama/bird-mixit-pytorch) whose
weights are converted from those checkpoints, so the two should agree to float
round-off when given the same waveform. Both models take a raw 22.05 kHz
waveform with no further preprocessing, so the comparison feeds the identical
float32 array to both, and also covers lengths that are not a multiple of the
11-sample hop (exercises end padding and trimming).

Requires: tensorflow, safetensors, and the TF checkpoints, downloaded with
    gsutil -m cp -r gs://gresearch/sound_separation/bird_mixit_model_checkpoints .
into resources/bird_mixit_model_checkpoints/ (or set BIRD_MIXIT_TF_CHECKPOINTS
to the folder containing output_sources4/ and output_sources8/).

Measured agreement (tensorflow 2.21.0, torch 2.11.0, CPU, macOS arm64), 5 s of
tests/data/birds_10s.wav:
    4 sources: max |diff| 3.6e-7, per-source SNR of TF output vs difference 86-105 dB
    8 sources: max |diff| 1.1e-6, per-source SNR 86-109 dB
(peak output amplitude ~3e-2). Sources come out in the same order.
Corner cases (4 / 8 sources): 0.2 s input 6e-7 / 1.6e-6; silence identical
(all zeros); clipped input (output peak ~1.3) 2.3e-5 / 1.8e-5, i.e. the same
relative error as the 5 s clip.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT, SOURCE_AUDIO, assert_allclose_report

pytest.importorskip("tensorflow", reason="tensorflow not installed")
pytest.importorskip("safetensors", reason="safetensors not installed")

CHECKPOINT_DIR = Path(
    os.environ.get(
        "BIRD_MIXIT_TF_CHECKPOINTS",
        REPO_ROOT / "resources" / "bird_mixit_model_checkpoints",
    )
)
TF_CHECKPOINTS = {
    4: CHECKPOINT_DIR / "output_sources4" / "model.ckpt-3223090",
    8: CHECKPOINT_DIR / "output_sources8" / "model.ckpt-2178900",
}
if not (CHECKPOINT_DIR / "output_sources4" / "inference.meta").exists():
    pytest.skip(
        f"bird MixIT TF checkpoints not found in {CHECKPOINT_DIR}",
        allow_module_level=True,
    )

# max abs difference allowed; outputs peak around 3e-2 on the test clip
ATOL = 1e-5

# (start s, duration s): 5 s matches typical use; the others are not multiples of the hop
SEGMENTS = {"5s": (0.0, 5.0), "odd_length": (2.0, 3.0 + 7 / 22050)}

# corner cases (see conftest.CORNER_CASES), as 22.05 kHz waveforms; stereo and
# sample rate do not apply because both models take the same mono waveform
CORNER_WAVEFORMS = {
    # 0.2 s from 0.8 s, the loudest part
    "short_0s2": lambda w: w[int(0.8 * 22050) : int(1.0 * 22050)],
    "silence": lambda w: np.zeros(5 * 22050, dtype=np.float32),
    # amplified so that about 2% of samples clip at +/-1
    "clipped": lambda w: np.clip(
        w[: 5 * 22050] / np.percentile(np.abs(w), 98), -1.0, 1.0
    ).astype(np.float32),
}


@pytest.fixture(scope="module")
def waveform():
    from opensoundscape import Audio

    return Audio.from_file(SOURCE_AUDIO, sample_rate=22050).samples.astype(np.float32)


@pytest.fixture(scope="module", params=[4, 8])
def models(request):
    from bioacoustics_model_zoo import BirdMixIT, SeparationModel

    n = request.param
    return n, SeparationModel(str(TF_CHECKPOINTS[n])), BirdMixIT(n, device="cpu")


@pytest.mark.parametrize("segment", list(SEGMENTS))
def test_separated_sources_match(models, waveform, segment):
    n, tf_model, pt_model = models
    start, dur = SEGMENTS[segment]
    x = waveform[int(start * 22050) : int(start * 22050) + int(round(dur * 22050))]

    expected = tf_model.separate_waveform(x)  # (num_sources, num_samples)
    actual = pt_model.separate_waveform(x)

    assert expected.shape == (n, len(x))
    assert_allclose_report(actual, expected, atol=ATOL, name=f"{n}-source {segment}")


@pytest.mark.parametrize("case", list(CORNER_WAVEFORMS))
def test_corner_cases_match(models, waveform, case):
    n, tf_model, pt_model = models
    x = CORNER_WAVEFORMS[case](waveform)

    expected = tf_model.separate_waveform(x)
    actual = pt_model.separate_waveform(x)

    assert expected.shape == (n, len(x))
    assert np.isfinite(actual).all(), f"{n}-source {case}: non-finite BMZ output"
    # outputs scale with the input, so the clipped case gets a relative tolerance
    atol = ATOL * max(1.0, float(np.abs(expected).max()) / 3e-2)
    assert_allclose_report(actual, expected, atol=atol, name=f"{n}-source {case}")

"""BirdNET 2.4: BMZ `BirdNET_V2` vs the upstream `birdnet` package (TFLite backend)

Upstream reference: `birdnet` (birdnet-team/birdnet), the inference library
that BirdNET-Analyzer 3.x calls for analysis. BirdNET-Analyzer's `analyze`
loads 2.4 as `birdnet.load("acoustic", "2.4", "tf")`, which is the FP32 TFLite
model. This test calls:

    birdnet.load("acoustic", "2.4", "tf", precision=...).predict(..., apply_sigmoid=False)
    birdnet.load("acoustic", "2.4", "tf", precision=...).encode(...)

Upstream preprocessing (birdnet 1.6.0, defaults): read audio with soundfile, mix
to mono, cut 3 s segments with no overlap, resample each segment to 48 kHz
with scipy.signal.resample (FFT), zero-pad the final partial segment, and skip
the bandpass because the default 0-15 kHz band equals the model's native band.
No normalization. `apply_sigmoid=False` returns the raw logits; with the
default sensitivity of 1.0 upstream's sigmoid is a plain sigmoid.

Requires: pip install birdnet  (downloads its own copies of the TFLite models from Zenodo)

Known differences:
- Resampler. Upstream resamples each 3 s segment with scipy.signal.resample (an
  FFT resample) and computes the final partial segment's length with Python's
  round(). BMZ's default, resample_type="soxr_hq", resamples each clip with
  soxr. On the test recordings this changes logits by up to about 1 (0.17 for
  logits > 0) and sigmoid scores by up to 0.04; on real recordings at lower
  sample rates the difference is larger.
  On 21 Xeno-canto recordings (16 kHz: XC370051, XC377797, XC820293, XC956792,
  XC1050718, XC1069266; 22.05 kHz: XC1143, XC1286, XC1372, XC112631,
  XC282214, XC971940; 44.1 kHz: XC1046111, XC1070196, XC1078487, XC1091456,
  XC1134120, XC1195205; 48 kHz: XC1187535, XC1194599, XC1198512), soxr_hq vs
  upstream, max |diff| ("pos" = either side positive):
      16 kHz:    logits 3.1 (pos 0.71), sigmoid 0.11; top-1 class differs
                 on up to half the clips (XC820293)
      22.05 kHz: logits 4.9 (pos 1.4; XC282214 at 12 s)
      44.1 kHz:  logits 0.84 (pos 0.03)
      48 kHz:    3e-5 (no resampling)
  With resample_type="scipy" every recording matched to 4e-5.
  Against a whole-file soxr_vhq reference, BMZ's default clips differ by 0.03 logits and upstream's by 0.73,
  so the FFT resample is the less accurate one. BMZ's
  `BirdNET_V2(resample_type="scipy")` resamples exactly like upstream;
  `test_scores_match_with_scipy_resampling` checks it on every recording, and
  `test_default_resampler` checks the default. Tracked upstream in
  https://github.com/birdnet-team/BirdNET-Analyzer/issues/1116
- Precision: BMZ, upstream and BirdNET-Analyzer all load the FP32 TFLite model
  by default (BMZ defaulted to FP16 through 0.13.5). The FP16 and FP32
  checkpoints differ by up to about 1.2 logits (about 0.3 in embeddings) on the
  same input and can reorder the top-5 classes. The scipy-resampling test runs
  BMZ at both precisions against upstream at the same precision, and
  `test_default_checkpoint_is_fp32` checks the default.

Corner cases (conftest.CORNER_CASES): a 0.2 s file, digital silence, stereo,
clipped 16-bit audio and a 37 kHz file. Both sides give the same number of
clips for each, mix stereo to mono the same way (channel mean), and pad short
clips with zeros.

Measured agreement (birdnet 1.6.0, BMZ 0.13.4+, ai-edge-litert 2.1.3, CPU,
macOS arm64), max |diff| over all clips and classes; "pos" = scores with
logit > 0 on either side:
    resample_type="scipy", every recording, FP32 or FP16: logits 2e-5,
        sigmoid 2e-6, embeddings 0
    default resample_type="soxr_hq", FP32:
        48 kHz (no resampling):       logits 2e-5, embeddings 0
        32 kHz (native_32k, dc_offset, stereo, clipped): logits 0.76
            (pos 0.012), sigmoid 0.009 (pos 0.002), embeddings 0.29
        44.1 kHz / 37 kHz:            logits 0.81 (pos 1e-4), sigmoid 0.018
        22.05 kHz:                    logits 1.0 (pos 0.17), sigmoid 0.042
            (pos 0.042), embeddings 0.27
        0.2 s file (32 kHz):          logits 0.10 (pos 0.05), sigmoid 0.013
        silence:                      logits 1e-5
    top-1 class identical in every clip in every case
The test run prints a table of these differences at the end.
"""

import hashlib

import numpy as np
import pytest

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    assert_same_top_k,
    record_score_diffs,
)

birdnet = pytest.importorskip(
    "birdnet", reason="upstream `birdnet` package not installed"
)

N_CLASSES = 6522
PRECISIONS = ("fp32", "fp16")
BMZ_CHECKPOINT_KEYS = {
    "fp32": "tflite_FP32_checkpoint",
    "fp16": "tflite_FP16_checkpoint",
}
AUDIO_KEYS = (
    "native_32k",
    "dc_offset",
    "resampled_48k",
    "resampled_44k1",
    "resampled_22k05",
) + CORNER_CASES

# resample_type="scipy": (logit atol, embedding atol), every clip of every recording
SCIPY_TOLERANCES = (5e-4, 1e-4)

# default resample_type="soxr_hq" vs upstream, every clip:
# (logit atol, embedding atol, top-k that must match exactly)
NO_RESAMPLING = (5e-4, 1e-4, 5)
RESAMPLED = (1.5, 0.5, 1)
DEFAULT_RESAMPLER_TOLERANCES = {
    key: NO_RESAMPLING if key in ("resampled_48k", "silence") else RESAMPLED
    for key in AUDIO_KEYS
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bmz_checkpoint(precision):
    import huggingface_hub
    from bioacoustics_model_zoo.birdnet import BIRDNET_HF_HANDLES

    handle = BIRDNET_HF_HANDLES["2.4"]
    return huggingface_hub.hf_hub_download(
        handle["repo_id"], handle[BMZ_CHECKPOINT_KEYS[precision]]
    )


@pytest.fixture(scope="module")
def upstream_models():
    return {p: birdnet.load("acoustic", "2.4", "tf", precision=p) for p in PRECISIONS}


@pytest.fixture(scope="module")
def bmz_default_model():
    """BirdNET_V2() with every default: FP32 checkpoint, soxr_hq resampling"""
    from bioacoustics_model_zoo import BirdNET_V2

    return BirdNET_V2()


@pytest.fixture(scope="module")
def bmz_scipy_models():
    """BMZ models at each precision, resampling like upstream"""
    from bioacoustics_model_zoo import BirdNET_V2

    return {
        p: BirdNET_V2(tflite_path=_bmz_checkpoint(p), resample_type="scipy")
        for p in PRECISIONS
    }


def run_upstream(model, audio_path):
    """Dense (n_segments, n_classes) logits and (n_segments, 1024) embeddings from upstream"""
    res = model.predict(
        audio_path,
        top_k=None,  # all classes
        default_confidence_threshold=None,  # no thresholding
        apply_sigmoid=False,  # raw logits
        n_workers=1,
        batch_size=1,
    )
    ids = res.species_ids[0].astype(int)  # (n_segments, n_classes), per-row class order
    logits = np.zeros((ids.shape[0], N_CLASSES), dtype=np.float32)
    np.put_along_axis(logits, ids, res.species_probs[0], axis=1)

    enc = model.encode(audio_path, n_workers=1, batch_size=1)
    embeddings = np.asarray(enc.embeddings)[0]
    return logits, embeddings


def run_bmz(model, audio_path):
    logits = model.predict([audio_path], activation_layer=None, progress_bar=False)
    embeddings = model.embed([audio_path], progress_bar=False)
    return logits, embeddings


def _check_segmentation(bmz_logits, n_upstream):
    """3 s clips from t=0, final partial clip kept and padded, as upstream"""
    assert len(bmz_logits) == n_upstream
    starts = bmz_logits.index.get_level_values("start_time").to_numpy()
    np.testing.assert_allclose(starts, np.arange(n_upstream) * 3.0)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_checkpoint_is_identical(upstream_models, precision):
    """The BMZ Hugging Face mirror must be byte-identical to the upstream checkpoint"""
    assert _sha256(_bmz_checkpoint(precision)) == _sha256(
        upstream_models[precision].model_path
    )


def test_default_checkpoint_is_fp32(upstream_models, monkeypatch):
    """BMZ downloads upstream's default checkpoint (FP32) when no path is given"""
    import huggingface_hub
    from bioacoustics_model_zoo import BirdNET_V2

    downloaded = []
    real_download = huggingface_hub.hf_hub_download

    def recording_download(*args, **kwargs):
        path = real_download(*args, **kwargs)
        downloaded.append(path)
        return path

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", recording_download)
    BirdNET_V2()
    checkpoints = [p for p in downloaded if str(p).endswith(".tflite")]
    assert len(checkpoints) == 1
    assert _sha256(checkpoints[0]) == _sha256(upstream_models["fp32"].model_path)


def test_class_list_matches(upstream_models, bmz_default_model):
    # both use "<scientific name>_<common name>" labels
    assert list(bmz_default_model.classes) == list(upstream_models["fp32"].species_list)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_scores_match_with_scipy_resampling(
    upstream_models, bmz_scipy_models, audio_files, audio_key, precision
):
    """With resample_type="scipy", every clip matches upstream at the same precision"""
    audio_path = audio_files[audio_key]
    logit_atol, emb_atol = SCIPY_TOLERANCES

    up_logits, up_emb = run_upstream(upstream_models[precision], audio_path)
    bmz_logits, bmz_emb = run_bmz(bmz_scipy_models[precision], audio_path)
    _check_segmentation(bmz_logits, len(up_logits))

    record_score_diffs(
        f"BirdNET_V2 {precision} scipy",
        audio_key,
        bmz_logits.values,
        up_logits,
        "logit",
    )
    assert_allclose_report(bmz_logits.values, up_logits, atol=logit_atol, name="logits")
    assert_allclose_report(bmz_emb.values, up_emb, atol=emb_atol, name="embeddings")
    if audio_key != "silence":  # near-tied scores; order is not meaningful
        assert_same_top_k(bmz_logits.values, up_logits, k=5)


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_default_resampler(upstream_models, bmz_default_model, audio_files, audio_key):
    """BirdNET_V2() (FP32, soxr_hq) stays close to upstream on every clip"""
    audio_path = audio_files[audio_key]
    logit_atol, emb_atol, top_k = DEFAULT_RESAMPLER_TOLERANCES[audio_key]

    up_logits, up_emb = run_upstream(upstream_models["fp32"], audio_path)
    bmz_logits, bmz_emb = run_bmz(bmz_default_model, audio_path)
    _check_segmentation(bmz_logits, len(up_logits))

    record_score_diffs(
        "BirdNET_V2 fp32 soxr_hq (default)",
        audio_key,
        bmz_logits.values,
        up_logits,
        "logit",
    )
    assert_allclose_report(bmz_logits.values, up_logits, atol=logit_atol, name="logits")
    assert_allclose_report(bmz_emb.values, up_emb, atol=emb_atol, name="embeddings")
    if audio_key != "silence":
        assert_same_top_k(bmz_logits.values, up_logits, k=top_k)

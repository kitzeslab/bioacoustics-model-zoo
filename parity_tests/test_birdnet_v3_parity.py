"""BirdNET V3 (BirdNET+ 3.0): BMZ `BirdNET_V3` vs the upstream `birdnet` package

Upstream reference: `birdnet` (birdnet-team/birdnet; the inference library
behind BirdNET-Analyzer 3.x), using its PyTorch backend so that both sides run
the same TorchScript checkpoint:

    birdnet.load("acoustic", "3.0", "pt").predict(...) / .encode(...)

Upstream preprocessing (birdnet 1.6.0, defaults): read audio with soundfile, mix
to mono (channel mean), cut 3 s segments with no overlap, resample each segment
to 32 kHz with scipy.signal.resample (FFT), zero-pad the final partial segment,
and skip the bandpass because the default 0-15 kHz band equals the model's
native band. The model applies the sigmoid inside its graph, so the scores are
probabilities; the report also gives logit differences, recovered from the
probabilities.

Requires: pip install birdnet  (downloads its own copy of the checkpoint from Zenodo)

Known difference: the resampler. BMZ's default, resample_type="soxr_hq",
resamples each clip with soxr; upstream uses an FFT resample per segment (see
test_birdnet_v2_parity.py, which found the FFT resample to be the less accurate
one). `BirdNET_V3(resample_type="scipy")` resamples exactly like upstream.
On 21 Xeno-canto recordings (16 kHz: XC370051, XC377797, XC820293, XC956792,
XC1050718, XC1069266; 22.05 kHz: XC1143, XC1286, XC1372, XC112631,
XC282214, XC971940; 44.1 kHz: XC1046111, XC1070196, XC1078487, XC1091456,
XC1134120, XC1195205; 48 kHz: XC1187535, XC1194599, XC1198512), soxr_hq vs
upstream, max |diff| ("pos" = either side positive):
    16 kHz:    sigmoid 0.35 (pos 0.35), logits 2.7; XC377797 at 21 s: BMZ 0.59,
               upstream 0.23
    22.05 kHz: sigmoid 0.17 (pos 0.05), logits 2.8; top-1 class differs on 4 of
               13 clips of XC971940
    44.1 kHz:  sigmoid 0.04 (pos 0.008), logits 0.74
    48 kHz:    sigmoid 0.06 (pos 0.013), logits 0.54
With resample_type="scipy" every recording matched to 3e-5.
Tracked upstream in https://github.com/birdnet-team/BirdNET-Analyzer/issues/1116

Corner cases (conftest.CORNER_CASES): a 0.2 s file, digital silence, stereo,
clipped 16-bit audio and a 37 kHz file. Both sides give the same number of
clips for each, mix stereo to mono the same way, and pad short clips with zeros.

Measured agreement (birdnet 1.6.0, BMZ 0.13.4+, CPU, macOS arm64), max |diff|
over all clips and classes; "pos" = scores > 0.5 on either side:
    resample_type="scipy", every recording: sigmoid scores 1e-5, logits 1e-4
        (pos 1e-5), embeddings 5e-5 (silence; 3e-6 otherwise)
    default resample_type="soxr_hq":
        32 kHz files (no resampling): same as scipy
        48 / 44.1 kHz:   sigmoid 1e-3 (pos 1e-3), logits 0.014 (pos 0.004),
                         embeddings 1.4e-3
        37 kHz:          sigmoid 6e-4, logits 0.012 (pos 0.002), embeddings 5e-4
        22.05 kHz:       sigmoid 0.078 (pos 0.044), logits 2.5 (pos 0.2),
                         embeddings 0.086; lower-ranked classes swap order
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

AUDIO_KEYS = (
    "native_32k",
    "dc_offset",
    "resampled_48k",
    "resampled_44k1",
    "resampled_22k05",
) + CORNER_CASES

# resample_type="scipy": (score atol, embedding atol), every clip of every recording
SCIPY_TOLERANCES = (1e-4, 2e-4)

# default resample_type="soxr_hq" vs upstream:
# (score atol, embedding atol, top-k that must match exactly)
NO_RESAMPLING = (1e-4, 2e-4, 5)
DEFAULT_RESAMPLER_TOLERANCES = {
    key: NO_RESAMPLING
    for key in ("native_32k", "dc_offset") + CORNER_CASES
    if key != "nonstandard_37k"
}
DEFAULT_RESAMPLER_TOLERANCES.update(
    {
        "resampled_48k": (5e-3, 5e-3, 5),
        "resampled_44k1": (5e-3, 5e-3, 5),
        "nonstandard_37k": (5e-3, 5e-3, 5),
        # upsampling: resampler choice matters more; lower-ranked classes swap order
        "resampled_22k05": (0.15, 0.15, 1),
    }
)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@pytest.fixture(scope="module")
def upstream_model():
    return birdnet.load("acoustic", "3.0", "pt")


@pytest.fixture(scope="module")
def bmz_models():
    from bioacoustics_model_zoo import BirdNET_V3

    # format="torch": the TorchScript checkpoint that upstream's "pt" backend runs
    # (the default format="auto" would pick CoreML or OpenVINO; see
    # test_birdnet_v3_formats_parity.py for those)
    return {
        "soxr_hq": BirdNET_V3(format="torch"),
        "scipy": BirdNET_V3(format="torch", resample_type="scipy"),
    }


def run_upstream(model, audio_path):
    """Dense (n_segments, n_classes) scores and (n_segments, 1280) embeddings from upstream"""
    res = model.predict(
        audio_path,
        top_k=None,  # all classes
        default_confidence_threshold=None,  # no thresholding
        n_workers=1,
        batch_size=4,
    )
    ids = res.species_ids[0].astype(int)  # (n_segments, n_classes), per-row class order
    probs = res.species_probs[0]
    scores = np.zeros((ids.shape[0], model.n_species), dtype=np.float32)
    np.put_along_axis(scores, ids, probs, axis=1)

    enc = model.encode(audio_path, n_workers=1, batch_size=4)
    embeddings = np.asarray(enc.embeddings)[0]
    return scores, embeddings


def test_checkpoint_is_identical(upstream_model):
    """The BMZ Hugging Face mirror must be byte-identical to the upstream checkpoint"""
    import huggingface_hub
    from bioacoustics_model_zoo.birdnet import BIRDNET_HF_HANDLES

    handle = BIRDNET_HF_HANDLES["3.0"]
    bmz_ckpt = huggingface_hub.hf_hub_download(
        handle["repo_id"], handle["pt_checkpoint"]
    )
    assert _sha256(bmz_ckpt) == _sha256(upstream_model.model_path)


def test_class_list_matches(upstream_model, bmz_models):
    # upstream labels are "<scientific name>_<common name>"
    upstream_sci = [s.split("_", 1)[0] for s in upstream_model.species_list]
    assert list(bmz_models["soxr_hq"].classes) == upstream_sci


def _compare(upstream_model, bmz_model, label, audio_path, audio_key, tolerances):
    score_atol, emb_atol, top_k = tolerances
    up_scores, up_emb = run_upstream(upstream_model, audio_path)

    # BirdNET V3 outputs sigmoid probabilities already, so no activation is applied here
    bmz_scores = bmz_model.predict(
        [audio_path], activation_layer=None, progress_bar=False
    )
    bmz_emb = bmz_model.embed([audio_path], progress_bar=False)

    # same segmentation: 3 s clips from t=0, final partial clip kept and padded
    n = len(up_scores)
    assert len(bmz_scores) == n
    starts = bmz_scores.index.get_level_values("start_time").to_numpy()
    np.testing.assert_allclose(starts, np.arange(n) * 3.0)

    record_score_diffs(label, audio_key, bmz_scores.values, up_scores, "sigmoid")
    assert_allclose_report(bmz_scores.values, up_scores, atol=score_atol, name="scores")
    assert_allclose_report(bmz_emb.values, up_emb, atol=emb_atol, name="embeddings")
    if audio_key != "silence":  # near-tied scores; order is not meaningful
        assert_same_top_k(bmz_scores.values, up_scores, k=top_k)


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_scores_match_with_scipy_resampling(
    upstream_model, bmz_models, audio_files, audio_key
):
    """With resample_type="scipy", every clip matches upstream"""
    _compare(
        upstream_model,
        bmz_models["scipy"],
        "BirdNET_V3 scipy",
        audio_files[audio_key],
        audio_key,
        SCIPY_TOLERANCES + (5,),
    )


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_default_resampler(upstream_model, bmz_models, audio_files, audio_key):
    """BirdNET_V3() (soxr_hq) stays close to upstream on every clip"""
    _compare(
        upstream_model,
        bmz_models["soxr_hq"],
        "BirdNET_V3 soxr_hq (default)",
        audio_files[audio_key],
        audio_key,
        DEFAULT_RESAMPLER_TOLERANCES[audio_key],
    )

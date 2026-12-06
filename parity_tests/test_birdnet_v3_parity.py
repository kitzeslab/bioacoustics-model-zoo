"""BirdNET V3 (BirdNET+ 3.0): BMZ `BirdNET_V3` vs the upstream `birdnet` package

Upstream reference: `birdnet` (birdnet-team/birdnet; the inference library
behind BirdNET-Analyzer 3.x), using its PyTorch backend so that both sides run
the same TorchScript checkpoint:

    birdnet.load("acoustic", "3.0", "pt").predict(...) / .encode(...)

Upstream preprocessing (birdnet 1.6.0, defaults): read audio with soundfile, mix
to mono, cut 3 s segments with no overlap, resample each segment to 32 kHz with
scipy.signal.resample (FFT), zero-pad the final partial segment, and skip the
bandpass because the default 0-15 kHz band equals the model's native band. The
model applies the sigmoid inside its graph, so the scores are probabilities.

Requires: pip install birdnet  (downloads its own copy of the checkpoint from Zenodo)

Measured agreement (birdnet 1.6.0, BMZ 0.13.4, CPU, macOS arm64):
    native 32 kHz:        scores max |diff| 8e-6,  embeddings 3e-6
    48 / 44.1 kHz:        scores max |diff| 1e-3,  embeddings 1.5e-3
    22.05 kHz (upsample): scores max |diff| 0.08,  embeddings 0.09
The resampled cases differ only by resampler (OpenSoundscape resamples each clip
with soxr; upstream uses an FFT resample on each segment). Top-5 classes were
identical except for the 22.05 kHz case, where lower-ranked classes swap order.
"""

import hashlib

import numpy as np
import pytest

from conftest import assert_allclose_report, assert_same_top_k

birdnet = pytest.importorskip("birdnet", reason="upstream `birdnet` package not installed")

# (score atol, embedding atol, top-k that must match exactly) per test recording;
# see module docstring for measured values
TOLERANCES = {
    "native_32k": (1e-4, 1e-4, 5),
    "dc_offset": (1e-4, 1e-4, 5),  # no normalization in either pipeline
    "resampled_48k": (5e-3, 5e-3, 5),
    "resampled_44k1": (5e-3, 5e-3, 5),
    # upsampling: resampler choice matters more; lower-ranked classes swap order
    "resampled_22k05": (0.15, 0.15, 1),
}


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
def bmz_model():
    from bioacoustics_model_zoo import BirdNET_V3

    return BirdNET_V3()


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


def test_class_list_matches(upstream_model, bmz_model):
    # upstream labels are "<scientific name>_<common name>"
    upstream_sci = [s.split("_", 1)[0] for s in upstream_model.species_list]
    assert list(bmz_model.classes) == upstream_sci


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_scores_and_embeddings_match(upstream_model, bmz_model, audio_files, audio_key):
    audio_path = audio_files[audio_key]
    score_atol, emb_atol, top_k = TOLERANCES[audio_key]

    up_scores, up_emb = run_upstream(upstream_model, audio_path)

    # BirdNET V3 outputs sigmoid probabilities already, so no activation is applied here
    bmz_scores = bmz_model.predict([audio_path], activation_layer=None)
    bmz_emb = bmz_model.embed([audio_path])

    # same segmentation: 3 s clips from t=0, final partial clip kept and padded
    n = len(up_scores)
    starts = bmz_scores.index.get_level_values("start_time").to_numpy()
    np.testing.assert_allclose(starts, np.arange(n) * 3.0)

    assert_allclose_report(bmz_scores.values, up_scores, atol=score_atol, name="scores")
    assert_allclose_report(bmz_emb.values, up_emb, atol=emb_atol, name="embeddings")
    assert_same_top_k(bmz_scores.values, up_scores, k=top_k)

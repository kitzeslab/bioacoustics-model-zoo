"""Perch v1 (Google Bird Vocalization Classifier): BMZ `Perch` vs `perch_hoplite`

Upstream reference: perch_hoplite.zoo (google-research/perch-hoplite), the
inference code split out of google-research/perch ("chirp"), which loads the
same Kaggle SavedModels as BMZ:

    model = TaxonomyModelTF.from_config(config)  # tfhub_path=hub.PERCH_V1_SLUG
    audio = perch_hoplite.audio_io.load_audio(path, 32000)
    outputs = model.embed(audio)

For version 8 the config is the `perch_8` preset
(`model_configs.load_model_by_name("perch_8")`); version 4 uses the same
config with tfhub_version=4.

Upstream preprocessing: load the whole file with soundfile, resample the whole
file to 32 kHz with librosa (res_type="polyphase"), frame into 5 s windows with
a 5 s hop (a trailing partial window is dropped), then for each window subtract
the mean and peak-normalize to 0.25.

Requires: pip install perch-hoplite  (also needs tensorflow)

Known differences:
- BMZ also returns the trailing partial clip (zero-padded); upstream drops it.
  Only the clips that both produce are compared.
- BMZ resamples each 5 s clip, upstream the whole file (both with librosa's
  "polyphase"). This only matters for resampled inputs.
- BMZ's trailing partial clip is zero-padded on both sides, like upstream's
  file shorter than one window (librosa.util.pad_center), so a 0.2 s file and
  the final clip of any file are centered. (Before 2026-12 BMZ padded at the
  end; for the 0.2 s file that changed logits by up to 9.2 and sigmoid scores by
  up to 0.66, and changed the top class.)
- Stereo: upstream does not support it. perch_hoplite's load_audio returns a
  (samples, channels) array and frame_audio then pads the channel axis to a
  full window, which for a 10 s stereo file allocates about 200 GB and gets the
  process killed. BMZ mixes to mono (channel mean), so the test gives upstream
  that mono mix.
- Silence: upstream's normalize_audio divides with np.divide(..., where=peak > 0)
  and no `out` array, so an all-zero window's normalized samples are
  uninitialized memory rather than zeros. In our runs they came out as zeros and
  matched BMZ, but upstream's output for silence is not guaranteed.

Versions 4 and 8 on Kaggle hold the same weights (identical variables files);
version 8 is a re-export that adds the order, family and genus heads. Their
outputs are identical, but BMZ handles their outputs differently (v4 returns a
(logits, embeddings) tuple), so both are tested.

Measured agreement (perch-hoplite 1.0.0.dev8, BMZ 0.13.4+, tensorflow 2.21.0,
CPU, macOS arm64), same for version 8 and version 4; max |diff| over shared
clips, "pos" = logit > 0 on either side:
    native 32 kHz, dc_offset, clipped, stereo (upstream given the mono mix):
                          logits 5e-5, sigmoid 1e-6, embeddings 3e-7
    48 / 44.1 / 37 kHz:   logits 5e-3 (pos 6e-4), sigmoid 3e-5, embeddings 3e-4
    22.05 kHz (upsample): logits 4e-3 (pos 2e-4), sigmoid 7e-5, embeddings 2e-4
    silence:              identical (logits > 0 for 172 classes on both sides)
    0.2 s file:           identical (both centered)
Top-5 classes were identical in every case.
The test run prints a table of these differences at the end.
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    perch_hoplite_input,
    assert_same_top_k,
    record_score_diffs,
)

pytest.importorskip(
    "perch_hoplite", reason="upstream `perch_hoplite` package not installed"
)
pytest.importorskip("tensorflow", reason="tensorflow not installed")

VERSIONS = (8, 4)

# (logit atol, embedding atol) per test recording; see module docstring for measured values
NO_RESAMPLING = (5e-4, 1e-5)
RESAMPLED = (0.02, 1e-3)  # BMZ resamples each clip, upstream the whole file
TOLERANCES = {
    "native_32k": NO_RESAMPLING,
    "dc_offset": NO_RESAMPLING,
    "resampled_48k": RESAMPLED,
    "resampled_44k1": RESAMPLED,
    "resampled_22k05": RESAMPLED,
    "short_0s2": NO_RESAMPLING,  # both pad centered
    "silence": NO_RESAMPLING,
    "stereo": NO_RESAMPLING,  # against upstream given the mono mix
    "clipped": NO_RESAMPLING,
    "nonstandard_37k": RESAMPLED,
}
assert set(CORNER_CASES) <= set(TOLERANCES)


def _load_upstream(version):
    from perch_hoplite.zoo import hub, model_configs
    from perch_hoplite.zoo.taxonomy_model_tf import TaxonomyModelTF

    if version == 8:
        return model_configs.load_model_by_name("perch_8")
    config = model_configs.get_preset_model_config("perch_8").model_config
    config = config.copy_and_resolve_references()
    config.tfhub_path = hub.PERCH_V1_SLUG
    config.tfhub_version = version
    return TaxonomyModelTF.from_config(config)


@pytest.fixture(scope="module")
def upstream_models():
    return {v: _load_upstream(v) for v in VERSIONS}


@pytest.fixture(scope="module")
def bmz_models():
    from bioacoustics_model_zoo import Perch

    return {v: Perch(version=v) for v in VERSIONS}


def _bmz_model_dir(version):
    import kagglehub

    handle = (
        "google/bird-vocalization-classifier/TensorFlow2/"
        f"bird-vocalization-classifier/{version}"
    )
    return Path(kagglehub.model_download(handle))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_upstream(model, audio_path, audio_key, like_bmz=True):
    """Upstream logits and embeddings; see conftest.perch_hoplite_input for like_bmz"""
    outputs = model.embed(perch_hoplite_input(model, audio_path, audio_key, like_bmz))
    logits = outputs.logits["label"]  # (n_frames, n_classes)
    embeddings = outputs.embeddings[:, 0, :]  # (n_frames, channel=1, 1280)
    return logits, embeddings


@pytest.mark.parametrize("version", VERSIONS)
def test_same_checkpoint_and_classes(upstream_models, bmz_models, version):
    upstream = upstream_models[version]
    bmz = bmz_models[version]

    # kagglehub may cache the two slug spellings separately; the files must match
    up_dir = Path(upstream.model_path)
    bmz_dir = _bmz_model_dir(version)
    assert _sha256(bmz_dir / "saved_model.pb") == _sha256(up_dir / "saved_model.pb")
    assert _sha256(bmz_dir / "variables" / "variables.index") == _sha256(
        up_dir / "variables" / "variables.index"
    )

    assert list(bmz.classes) == list(upstream.class_list["label"].classes)
    for bmz_key, up_key in [
        ("order", "order"),
        ("family", "family"),
        ("genus", "genus"),
    ]:
        if up_key in upstream.class_list:
            assert list(bmz.taxonomic_classes[bmz_key]) == list(
                upstream.class_list[up_key].classes
            )
    assert bmz.sample_duration == upstream.window_size_s
    assert bmz.preprocessor.sample_rate == upstream.sample_rate


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_logits_and_embeddings_match(
    upstream_models, bmz_models, audio_files, audio_key, version
):
    upstream = upstream_models[version]
    bmz = bmz_models[version]
    audio_path = audio_files[audio_key]
    logit_atol, emb_atol = TOLERANCES[audio_key]

    out = bmz.forward([audio_path], targets=("label", "embedding"), progress_bar=False)
    bmz_logits, bmz_emb = out["label"], out["embedding"]

    up_logits, up_emb = run_upstream(upstream, audio_path, audio_key)

    # BMZ keeps the trailing partial clip that upstream drops; compare shared clips
    n = len(up_logits)
    assert len(bmz_logits) in (n, n + 1)
    starts = bmz_logits.index.get_level_values("start_time").to_numpy()[:n]
    np.testing.assert_allclose(starts, np.arange(n) * 5.0)

    record_score_diffs(
        f"Perch v{version}", audio_key, bmz_logits.values[:n], up_logits, "logit"
    )
    assert_allclose_report(
        bmz_logits.values[:n], up_logits, atol=logit_atol, name="logits"
    )
    assert_allclose_report(bmz_emb.values[:n], up_emb, atol=emb_atol, name="embeddings")
    if audio_key != "silence":  # near-tied scores; order is not meaningful
        assert_same_top_k(bmz_logits.values[:n], up_logits, k=5)

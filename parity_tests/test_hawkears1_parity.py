"""HawkEars v1: BMZ `HawkEars`, `HawkEars_Low_Band`, `HawkEars_Embedding` and
`HawkEars_v010` vs the HawkEars1 repository code at the matching release tag

Upstream reference: https://github.com/jhuus/HawkEars1 is not a package, so this
test needs a clone of it (any branch; the test extracts each tag it needs with
`git archive`) and its requirements (pytorch-lightning, timm, librosa, ...):

    git clone https://github.com/jhuus/HawkEars1
    HAWKEARS1_REPO=/path/to/HawkEars1 pytest parity_tests/test_hawkears1_parity.py -v

Main ensemble: the test runs upstream's own `analyze.Analyzer._get_predictions`
(padding, 3 s spectrograms every 1.5 s, `_call_models` score averaging), with
stub class records in place of the Initializer's, and with `cfg.audio.power`
set to `cfg.infer.audio_exponent` as `analyze.py` does from its `--power`
default. Heuristics, filters and location/date processing come after this and
are not compared (BMZ does not apply them).

Low band: upstream `Audio.get_spectrograms(offsets, low_band=True)` and the
low-band model's `get_predictions`, with the activation `species_handlers.py`
uses at that tag (softmax before 1.0.8, Platt-scaled sigmoid from 1.0.8).
Embeddings: `MainModel.get_embeddings` on upstream's spectrograms, as
`analyze.py --embed` does.

Upstream preprocessing: librosa.load resamples the whole file to 37120 Hz
(soxr_hq); spectrograms are max-normalized, and a short last clip is padded with
zero spectrogram columns. BMZ resamples each clip (also soxr_hq) and pads the
last clip's audio, so resampled files and the last clip differ slightly.

BMZ outputs are logits whose sigmoid is upstream's score, so the test compares
`predict(..., activation_layer="sigmoid")` with upstream's scores.

Known differences:
- Clips that run past the end of the recording: upstream cuts the short signal,
  normalizes its spectrogram and adds zero columns; BMZ pads the audio with
  zeros first. Scores differ by up to 3.5e-2 and the top-5 can differ, so these
  clips are compared at PARTIAL_CLIP_ATOL only. Low-band partial clips are not
  compared: from 1.0.8 upstream stretches them in time to the full width.
- BMZ resamples each clip, upstream the whole file. This matters most when
  upsampling (22.05 kHz), at clip edges.
- Heuristics, filters, location/date filtering and the drumming-score exponent
  of older versions are upstream post-processing, not applied by BMZ.

Measured agreement on full clips (HawkEars1 tags 0.1.0, 1.0.3, 1.0.5, 1.0.7,
1.0.8; BMZ 0.13.4, opensoundscape 0.13.2, torch 2.11, librosa 0.11, CPU,
macOS arm64): on upstream's own spectrograms, every version's scores match to
1.2e-7 (weights are identical). End to end, scores match to 2.1e-4 at 32 kHz,
48 and 44.1 kHz for every version and model (main, low band, embeddings,
v0.1.0), and top-5 classes are identical; 22.05 kHz differs by up to 2.8e-2
in clip 0 at 1.0.8. Per-case values are in the TOLERANCES comments.
"""

import os
import subprocess
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from conftest import assert_allclose_report, assert_same_top_k

REPO = os.environ.get("HAWKEARS1_REPO")
if not REPO:
    pytest.skip(
        "set HAWKEARS1_REPO to a clone of https://github.com/jhuus/HawkEars1",
        allow_module_level=True,
    )
pytest.importorskip(
    "pytorch_lightning", reason="HawkEars1 code needs pytorch-lightning"
)

import torch  # noqa: E402

OVERLAP = 1.5  # upstream default cfg.infer.spec_overlap_seconds
CLIP_SECONDS = 3

# One tag from each range of inference settings (see
# bioacoustics_model_zoo.bmz_hawkears.bmz_hawkears._HAWKEARS1_INFERENCE_SETTINGS)
MAIN_VERSIONS = ["1.0.8", "1.0.7", "1.0.5", "1.0.3"]
LOW_BAND_VERSIONS = ["1.0.8", "1.0.7", "1.0.5"]

# activation species_handlers.py applies to low-band outputs at each tag
LOW_BAND_SOFTMAX = {"1.0.3": True, "1.0.5": True, "1.0.7": True, "1.0.8": False}

# Tolerances apply to full clips. Clips that run past the end of the recording
# (the last two of the 10.13 s test file) are padded differently and are compared
# at PARTIAL_CLIP_ATOL, without spectrogram or top-k checks.

# (score atol, spectrogram atol) per audio key, for the main ensemble at 1.0.8
TOLERANCES = {
    "native_32k": (1e-3, 5e-3),  # measured 1.1e-4, 1.0e-3
    "dc_offset": (1e-3, 5e-3),  # 3.8e-4, 2.2e-3
    "resampled_48k": (1e-3, 5e-3),  # 1.3e-4, 1.9e-3
    "resampled_44k1": (1e-3, 5e-3),  # 1.1e-4, 1.6e-3
    # upsampling each clip vs the whole file changes clip 0 most
    "resampled_22k05": (4e-2, 5e-2),  # 2.8e-2, 3.2e-2
}
VERSION_SCORE_ATOL = 1e-3  # other versions, native_32k; measured up to 2.1e-4
PARTIAL_CLIP_ATOL = 5e-2  # measured up to 3.5e-2
LOW_BAND_ATOL = 1e-3
EMBEDDING_ATOL = 1e-3
ON_SAME_SPECS_ATOL = 1e-5  # identical spectrograms: measured 1.2e-7


# ---------------------------------------------------------------- upstream code


_UPSTREAM_MODULES = ("core", "model", "analyze", "species_handlers")


@contextmanager
def _upstream_import_path(tag_dir):
    """Import HawkEars1 modules from `tag_dir` without clashing with other tags"""
    saved = {
        name: mod
        for name, mod in sys.modules.items()
        if name.split(".")[0] in _UPSTREAM_MODULES
    }
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, str(tag_dir))
    try:
        yield
    finally:
        sys.path.remove(str(tag_dir))
        for name in list(sys.modules):
            if name.split(".")[0] in _UPSTREAM_MODULES:
                del sys.modules[name]
        sys.modules.update(saved)


@pytest.fixture(scope="session")
def upstream_factory(tmp_path_factory):
    """Returns get(tag): a namespace with the tag's upstream modules and models"""
    cache = {}

    def get(tag):
        if tag in cache:
            return cache[tag]
        tag_dir = tmp_path_factory.mktemp(f"hawkears1_{tag}")
        paths = [
            "core",
            "model",
            "analyze.py",
            "species_handlers.py",
            "data/ckpt",
            "data/ckpt-search",
            "data/low_band.ckpt",
        ]
        archive = subprocess.run(
            ["git", "-C", REPO, "archive", tag, "--", *paths],
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(tag_dir)], input=archive, check=True)

        with _upstream_import_path(tag_dir):
            import analyze
            from core import cfg
            from core.audio import Audio
            from model import main_model

        def load(path):
            return main_model.MainModel.load_from_checkpoint(
                str(path), map_location=torch.device("cpu")
            ).eval()

        ckpts = sorted((tag_dir / "data" / "ckpt").glob("*.ckpt"))
        search = sorted((tag_dir / "data" / "ckpt-search").glob("*.ckpt"))
        cache[tag] = types.SimpleNamespace(
            tag=tag,
            dir=tag_dir,
            analyze=analyze,
            cfg=cfg,
            Audio=Audio,
            models=[load(p) for p in ckpts],
            low_band_model=load(tag_dir / "data" / "low_band.ckpt"),
            embedding_model=load(search[0]) if search else None,
        )
        return cache[tag]

    return get


def upstream_audio(up, path):
    """Upstream Audio object with the recording loaded at inference power"""
    up.cfg.audio.power = up.cfg.infer.audio_exponent  # analyze.py --power default
    audio = up.Audio(device="cpu")
    audio.load(path)
    return audio


def run_upstream_main(up, path):
    """Upstream ensemble scores (clips x classes), offsets and spectrograms"""
    audio = upstream_audio(up, path)
    n_classes = len(up.models[0].hparams.train_class_names)

    analyzer = up.analyze.Analyzer.__new__(up.analyze.Analyzer)
    analyzer.audio = audio
    analyzer.models = up.models
    analyzer.device = "cpu"
    analyzer.use_openvino = False
    analyzer.overlap = OVERLAP
    analyzer.start_seconds = None
    analyzer.end_seconds = None
    analyzer.debug_mode = False
    analyzer.embed = False
    analyzer.class_info_list = [
        types.SimpleNamespace(scores=[], is_label=[], has_label=False, ignore=False)
        for _ in range(n_classes)
    ]
    analyzer.class_infos = analyzer.class_info_list  # name before 1.0.4
    analyzer._get_predictions(audio.signal, up.cfg.audio.sampling_rate)
    scores = np.array([c.scores for c in analyzer.class_info_list]).T

    specs = analyzer._get_specs(0, analyzer.offsets[-1])  # same offsets again
    return {"scores": scores, "offsets": np.array(analyzer.offsets), "specs": specs}


def upstream_low_band_specs(up, path, offsets):
    audio = upstream_audio(up, path)
    specs = audio.get_spectrograms(list(offsets), low_band=True)
    h, w = up.cfg.audio.low_band_spec_height, up.cfg.audio.spec_width
    return np.stack([s.reshape(1, h, w) for s in specs]).astype(np.float32)


# --------------------------------------------------------------------- BMZ side


def on_cpu(model):
    model.device = torch.device("cpu")
    model.network.to("cpu")
    # tests call the network directly; predict() would set eval mode itself
    model.network.eval()
    return model


@pytest.fixture(scope="session")
def bmz_factory():
    cache = {}

    def get(cls_name, version=None):
        key = (cls_name, version)
        if key not in cache:
            import bioacoustics_model_zoo as bmz

            cls = getattr(bmz, cls_name)
            model = cls() if version is None else cls(version=version)
            cache[key] = on_cpu(model)
        return cache[key]

    return get


def bmz_scores(model, path):
    return model.predict(
        [path], clip_overlap=OVERLAP, activation_layer="sigmoid", progress_bar=False
    )


def bmz_specs(model, path):
    samples = model.generate_samples([path], clip_overlap=OVERLAP)
    return np.stack([s.data.numpy() for s in samples])


def assert_same_weights(bmz_networks, upstream_models):
    assert len(bmz_networks) == len(upstream_models)
    for i, (b, u) in enumerate(zip(bmz_networks, upstream_models)):
        bs, us = b.state_dict(), u.base_model.state_dict()
        assert set(bs) == set(us), f"network {i}: state dict keys differ"
        differing = [k for k in us if not torch.equal(bs[k], us[k])]
        assert not differing, f"network {i}: weights differ in {differing[:5]}"


def shared_clips(bmz_df, offsets, path):
    """(clips both produce, of which full clips); start times must agree"""
    import soundfile as sf

    n = min(len(bmz_df), len(offsets))
    assert n >= len(offsets) - 1, f"BMZ {len(bmz_df)} clips, upstream {len(offsets)}"
    starts = bmz_df.index.get_level_values("start_time").to_numpy()[:n]
    np.testing.assert_allclose(starts, offsets[:n], atol=1e-9)
    n_full = int(
        np.sum(np.asarray(offsets[:n]) + CLIP_SECONDS <= sf.info(path).duration)
    )
    assert n_full >= 1
    return n, n_full


def compare_scores(
    bmz_values, up_scores, n, n_full, atol, name, top_k=True, partial_atol=None
):
    """Full clips at `atol`; partial clips at `partial_atol` (None: not compared)"""
    assert_allclose_report(
        bmz_values[:n_full], up_scores[:n_full], atol=atol, name=name
    )
    if top_k:
        assert_same_top_k(bmz_values[:n_full], up_scores[:n_full], k=5)
    if n > n_full and partial_atol is not None:
        assert_allclose_report(
            bmz_values[n_full:n],
            up_scores[n_full:n],
            atol=partial_atol,
            name=f"{name}, partial clips",
        )


# ------------------------------------------------------------- main ensemble


@pytest.fixture(scope="module", params=MAIN_VERSIONS)
def main_version(request, upstream_factory, bmz_factory, audio_files):
    tag = request.param
    up = upstream_factory(tag)
    return {
        "tag": tag,
        "up": up,
        "bmz": bmz_factory("HawkEars", tag),
        "native": run_upstream_main(up, audio_files["native_32k"]),
    }


def test_main_same_checkpoints_and_classes(main_version):
    up, bmz = main_version["up"], main_version["bmz"]
    assert_same_weights(bmz.network.models, up.models)
    assert list(bmz.classes) == list(up.models[0].hparams.train_class_names)


def test_main_scores_on_same_spectrograms(main_version):
    """BMZ network + score calibration on upstream's spectrograms"""
    bmz, ref = main_version["bmz"], main_version["native"]
    with torch.no_grad():
        logits = bmz.network(torch.from_numpy(ref["specs"]).float())
    assert_allclose_report(
        torch.sigmoid(logits).numpy(),
        ref["scores"],
        atol=ON_SAME_SPECS_ATOL,
        name=f"scores on upstream spectrograms ({main_version['tag']})",
    )


def test_main_scores_match_native(main_version, audio_files):
    bmz, ref = main_version["bmz"], main_version["native"]
    path = audio_files["native_32k"]
    scores = bmz_scores(bmz, path)
    n, n_full = shared_clips(scores, ref["offsets"], path)
    atol = (
        TOLERANCES["native_32k"][0]
        if main_version["tag"] == "1.0.8"
        else VERSION_SCORE_ATOL
    )
    compare_scores(
        scores.values,
        ref["scores"],
        n,
        n_full,
        atol,
        f"scores ({main_version['tag']})",
        partial_atol=PARTIAL_CLIP_ATOL,
    )


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_main_1_0_8_matches(upstream_factory, bmz_factory, audio_files, audio_key):
    """Default version, every test recording: spectrograms and scores"""
    score_atol, spec_atol = TOLERANCES[audio_key]
    up, bmz = upstream_factory("1.0.8"), bmz_factory("HawkEars", "1.0.8")
    path = audio_files[audio_key]
    ref = run_upstream_main(up, path)

    scores = bmz_scores(bmz, path)
    n, n_full = shared_clips(scores, ref["offsets"], path)
    specs = bmz_specs(bmz, path)
    assert_allclose_report(
        specs[:n_full], ref["specs"][:n_full], atol=spec_atol, name="spectrograms"
    )
    compare_scores(
        scores.values,
        ref["scores"],
        n,
        n_full,
        score_atol,
        "scores",
        partial_atol=PARTIAL_CLIP_ATOL,
    )


def test_default_version_is_1_0_8(bmz_factory):
    import bioacoustics_model_zoo as bmz

    assert bmz.HawkEars().version == "1.0.8"


# ------------------------------------------------------------------ low band


@pytest.mark.parametrize("tag", LOW_BAND_VERSIONS)
def test_low_band_matches(tag, upstream_factory, bmz_factory, audio_files):
    up = upstream_factory(tag)
    bmz = bmz_factory("HawkEars_Low_Band", tag)
    path = audio_files["native_32k"]
    assert_same_weights([bmz.network], [up.low_band_model])
    assert list(bmz.classes) == list(up.low_band_model.hparams.train_class_names)

    offsets = run_upstream_main(up, path)["offsets"]
    up_specs = upstream_low_band_specs(up, path, offsets)
    up_scores = up.low_band_model.get_predictions(
        up_specs, "cpu", use_softmax=LOW_BAND_SOFTMAX[tag]
    )

    with torch.no_grad():
        same = torch.sigmoid(bmz.network(torch.from_numpy(up_specs))).numpy()
    assert_allclose_report(
        same,
        up_scores,
        atol=ON_SAME_SPECS_ATOL,
        name="low-band scores on upstream spectrograms",
    )

    scores = bmz_scores(bmz, path)
    n, n_full = shared_clips(scores, offsets, path)
    specs = bmz_specs(bmz, path)
    assert_allclose_report(
        specs[:n_full],
        up_specs[:n_full],
        atol=5e-3,
        name=f"low-band spectrograms ({tag})",
    )
    # few classes, so top-k is not informative. Partial clips are not compared:
    # from 1.0.8 upstream stretches a partial clip's spectrogram to full width
    # (bilinear resize in time), which BMZ cannot do because it pads the audio.
    compare_scores(
        scores.values,
        up_scores,
        n,
        n_full,
        LOW_BAND_ATOL,
        f"low-band scores ({tag})",
        top_k=False,
    )


# ----------------------------------------------------------------- embedding


def test_embeddings_match(upstream_factory, bmz_factory, audio_files):
    up = upstream_factory("1.0.8")
    bmz = bmz_factory("HawkEars_Embedding", "1.0.8")
    path = audio_files["native_32k"]
    assert_same_weights([bmz.network], [up.embedding_model])

    ref = run_upstream_main(up, path)
    up_emb = up.embedding_model.get_embeddings(ref["specs"], "cpu")
    emb = bmz.embed([path], clip_overlap=OVERLAP, progress_bar=False)
    n, n_full = shared_clips(emb, ref["offsets"], path)
    compare_scores(
        emb.values,
        up_emb,
        n,
        n_full,
        EMBEDDING_ATOL,
        "embeddings",
        top_k=False,
        partial_atol=PARTIAL_CLIP_ATOL,
    )


# --------------------------------------------------------------- v0.1.0


def test_v010_matches(upstream_factory, bmz_factory, audio_files):
    up = upstream_factory("0.1.0")
    bmz = bmz_factory("HawkEars_v010")
    path = audio_files["native_32k"]
    assert_same_weights(bmz.network.models, up.models)
    ref = run_upstream_main(up, path)

    with torch.no_grad():
        same = torch.sigmoid(
            bmz.network(torch.from_numpy(ref["specs"]).float())
        ).numpy()
    assert_allclose_report(
        same,
        ref["scores"],
        atol=ON_SAME_SPECS_ATOL,
        name="v0.1.0 scores on upstream spectrograms",
    )

    scores = bmz_scores(bmz, path)
    n, n_full = shared_clips(scores, ref["offsets"], path)
    compare_scores(
        scores.values,
        ref["scores"],
        n,
        n_full,
        VERSION_SCORE_ATOL,
        "v0.1.0 scores",
        partial_atol=PARTIAL_CLIP_ATOL,
    )

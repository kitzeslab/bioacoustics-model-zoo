"""BirdSet: BMZ `BirdSetConvNeXT` and `BirdSetEfficientNetB1` vs BirdSet's own
inference wrappers

Upstream reference: `birdset.ConvNextBirdSet` and `birdset.EfficientNetBirdSet`
(birdset/modules/models/birdset_models/{convnext,efficientnet}_bs.py), used as
BirdSet's inference tutorial (notebooks/tutorials/model_inference.ipynb) does:

    model = ConvNextBirdSet()             # or EfficientNetBirdSet()
    logits = model(model.preprocess(waveform))  # waveform: (1, n) at 32 kHz

BirdSet is not on PyPI, and the `birdset` package cannot be imported on
Python >= 3.11 (birdset.configs uses mutable dataclass defaults) or without its
training stack (`datasets`, `torch_audiomentations`, lightning, hydra). So this
test needs a clone of the BirdSet repository, and loads only the upstream files
the inference path uses, unchanged, from it: the two `*_bs.py` wrappers,
`modules/models/{convnext,efficientnet}.py` (`ConvNextClassifier`,
`EfficientNetClassifier`), and the `PowerToDB` class from
`datamodule/components/augmentations.py`. `birdset.configs` and `datasets` are
replaced by stubs; they are only used when training (`pretrain_info`).

    git clone https://github.com/DBD-research-group/BirdSet
    BIRDSET_REPO=/path/to/BirdSet pytest parity_tests/test_birdset_parity.py -v

Needs `torchvision` (upstream normalizes with `transforms.Normalize`), which
BMZ's BirdSet models also need.

Upstream preprocessing (per 5 s clip; the wrappers take audio already at
32 kHz): torchaudio Spectrogram (ConvNeXT: n_fft 1024, hop 320; EfficientNet:
n_fft 2048, hop 256; power 2) -> MelScale (128 / 256 mels) -> PowerToDB
(top_db 80, relative to the max of the whole input tensor) -> normalize with
mean -4.268, std 4.569. The tutorial loads with `torchaudio.load`, crops 5 s and
resamples the clip with `torchaudio.transforms.Resample`; this test does the
same for every 5 s clip. A clip shorter than 5 s (the end of a file) is
zero-padded at the end after resampling, as BirdSet's datamodule does
(`DefaultFeatureExtractor`, padding="max_length"). Stereo files are given to
upstream as the channel mean, as BMZ (OpenSoundscape) mixes them: the upstream
wrappers would treat 2 channels as a batch of 2.

BMZ (OpenSoundscape): loads each 5 s clip at the file's rate, zero-pads it to
5 s, resamples it with the same torchaudio Resample, then the same spectrogram,
mel, PowerToDB and normalization steps (bmz_birdset/birdset_preprocessing.py).
Embeddings: ConvNeXT "convnext.layernorm" (= the HF model's pooler_output),
EfficientNet "efficientnet.pooler" (average-pooled to 1280 values, = the HF
model's pooler_output).

Known differences:
- Trailing partial clip of a resampled file: BMZ pads before resampling,
  upstream (BirdSet's datamodule) after, so the audio near the end of the real
  signal differs slightly.
- PowerToDB clips at 80 dB below the max of the whole tensor it is given. BMZ
  preprocesses each clip separately; if upstream's `preprocess` is given a
  batch of clips, the floor depends on the loudest clip in the batch. This test
  calls upstream one clip at a time, as the tutorial does.

Observed in both implementations (not a BMZ difference): BirdSetEfficientNetB1
gives extreme outputs on clips that are mostly digital silence, such as the
0.13 s trailing clip of tests/data/birds_10s.wav padded to 5 s (logits down to
-5.5e5, embedding values up to 9e3) and 5 s of zeros (logits -1e7 to -3e7,
embedding values up to 8.5e5). Their sigmoid scores are 0. ConvNeXT gives
ordinary values on the same clips. Tolerances are therefore relative to the
largest |upstream value| compared (at least 1).

Measured agreement (BirdSet main at 86a0777, transformers 4.53.3, torch and
torchaudio 2.11, BMZ 0.13.4, opensoundscape 0.13.2, CPU, macOS arm64), as
max |BMZ - upstream| / max(1, max |upstream|):
    full 5 s clips, every recording, both models: logits <= 7e-7, embeddings
        <= 3e-7 (ConvNeXT embeddings identical). Absolute: logits <= 1.3e-5.
    trailing partial clip, 32 kHz files: the same float32 noise (EfficientNet
        1.8e-5 on the near-silent clip of the native file)
    trailing partial clip, resampled files (pad before vs after resampling):
        ConvNeXT logits 3.2e-4 (48 / 44.1 kHz), 3.9e-3 (22.05 kHz; 0.049
        absolute), 9.8e-5 (37 kHz). EfficientNet logits up to 4.3e-3, on
        scores that are all far below 0.
    Scores > 0.5 differ by <= 1e-5 in logits everywhere. Top-5 classes per
    clip are identical everywhere.
Per-case values are in the TOLERANCES comments.
"""

import ast
import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    assert_same_top_k,
    record_score_diffs,
)

REPO = os.environ.get("BIRDSET_REPO")
if not REPO:
    pytest.skip(
        "set BIRDSET_REPO to a clone of https://github.com/DBD-research-group/BirdSet",
        allow_module_level=True,
    )
REPO = Path(REPO)
if not (REPO / "birdset/modules/models/birdset_models/convnext_bs.py").exists():
    pytest.skip(
        f"{REPO} has no birdset/modules/models/birdset_models/ (check out "
        "DBD-research-group/BirdSet main)",
        allow_module_level=True,
    )
pytest.importorskip("transformers", reason="BirdSet models need transformers")
pytest.importorskip(
    "torchvision", reason="upstream BirdSet normalizes with torchvision"
)

import torch  # noqa: E402
import torchaudio  # noqa: E402

SR = 32000
CLIP_SECONDS = 5

MODELS = ("BirdSetConvNeXT", "BirdSetEfficientNetB1")
UPSTREAM_CLS = {
    "BirdSetConvNeXT": "ConvNextBirdSet",
    "BirdSetEfficientNetB1": "EfficientNetBirdSet",
}

# Tolerances are relative to the largest |upstream value| among the clips
# compared, or 1 if that is smaller: EfficientNetB1 gives logits down to -3e7
# and embedding values up to 8e5 on clips that are mostly digital silence (see
# module docstring), where only relative differences are meaningful.

# full 5 s clips, every recording: (logits, embeddings)
FULL_CLIP_TOL = (1e-5, 1e-5)

# clips that run past the end of the file (zero-padded), per recording:
# (logits, embeddings); measured values in the comments
TOLERANCES = {
    "BirdSetConvNeXT": {
        "native_32k": (1e-5, 1e-5),  # 1.5e-7, 0
        "dc_offset": (1e-5, 1e-5),  # 1.5e-7, 0
        # BMZ pads before resampling, upstream after
        "resampled_48k": (1e-3, 2e-3),  # 3.1e-4, 5.8e-4
        "resampled_44k1": (1e-3, 2e-3),  # 3.2e-4, 6.1e-4
        "resampled_22k05": (1e-2, 3e-2),  # 3.9e-3, 1.1e-2
        "short_0s2": (1e-5, 1e-5),  # 1.3e-7, 0
        "silence": (1e-5, 1e-5),  # no partial clip
        "stereo": (1e-5, 1e-5),  # 1.6e-7, 0
        "clipped": (1e-5, 1e-5),  # 1.4e-7, 0
        "nonstandard_37k": (3e-4, 5e-4),  # 9.8e-5, 2e-4
    },
    "BirdSetEfficientNetB1": {
        # the 0.13 s trailing clip is mostly silence: logits to -5.5e5, and
        # float32 noise is amplified accordingly
        "native_32k": (1e-4, 1e-4),  # 1.8e-5, 2.4e-5
        "dc_offset": (1e-5, 1e-5),  # 2.8e-7, 2.2e-7
        # BMZ pads before resampling, upstream after
        "resampled_48k": (2e-3, 3e-3),  # 4.9e-4, 7.9e-4
        "resampled_44k1": (2e-3, 5e-3),  # 3.8e-4, 1.9e-3
        "resampled_22k05": (1e-2, 3e-2),  # 4.3e-3, 1e-2
        "short_0s2": (1e-5, 1e-5),  # 4.2e-7, 1.5e-7
        "silence": (1e-5, 1e-5),  # no partial clip
        "stereo": (1e-5, 1e-5),  # 6.6e-7, 7.2e-7
        "clipped": (1e-5, 1e-5),  # 2.7e-7, 2e-7
        "nonstandard_37k": (1e-4, 1e-3),  # 3e-5, 1.9e-4
    },
}
for _tol in TOLERANCES.values():
    assert set(CORNER_CASES) <= set(_tol)
AUDIO_KEYS = list(TOLERANCES["BirdSetConvNeXT"])


## Loading upstream's code from the clone ##


def _load_file_as(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _class_from_source(path, class_name, namespace):
    """Execute one class definition from a source file, without the file's imports"""
    tree = ast.parse(Path(path).read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[class_name]


def load_upstream_classes(repo):
    """Upstream's ConvNextBirdSet and EfficientNetBirdSet classes, loaded from
    the clone's source files with stubs for training-only imports

    sys.modules is restored afterwards; the loaded classes keep their own
    module globals.
    """
    import warnings

    root = Path(repo) / "birdset"
    stubs = [  # empty modules standing in for upstream packages
        "birdset",
        "birdset.configs",
        "birdset.modules",
        "birdset.modules.models",
        "birdset.modules.models.birdset_models",
        "birdset.datamodule",
        "birdset.datamodule.components",
        "birdset.datamodule.components.augmentations",
    ]
    stub_names = stubs + [
        "birdset.modules.models.convnext",
        "birdset.modules.models.efficientnet",
        "birdset.modules.models.birdset_models.convnext_bs",
        "birdset.modules.models.birdset_models.efficientnet_bs",
        "datasets",
    ]
    saved = {k: sys.modules[k] for k in stub_names if k in sys.modules}
    try:
        for name in stubs:
            mod = types.ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
        # used only with pretrain_info (training); None is the default
        sys.modules["birdset.configs"].PretrainInfoConfig = None
        if "datasets" not in saved:
            sys.modules["datasets"] = types.ModuleType("datasets")
        # augmentations.py needs torch_audiomentations; take PowerToDB alone
        aug = sys.modules["birdset.datamodule.components.augmentations"]
        aug.PowerToDB = _class_from_source(
            root / "datamodule/components/augmentations.py",
            "PowerToDB",
            {"torch": torch, "nn": torch.nn, "warnings": warnings},
        )
        _load_file_as(
            "birdset.modules.models.convnext", root / "modules/models/convnext.py"
        )
        _load_file_as(
            "birdset.modules.models.efficientnet",
            root / "modules/models/efficientnet.py",
        )
        bs = root / "modules/models/birdset_models"
        convnext_bs = _load_file_as(
            "birdset.modules.models.birdset_models.convnext_bs", bs / "convnext_bs.py"
        )
        efficientnet_bs = _load_file_as(
            "birdset.modules.models.birdset_models.efficientnet_bs",
            bs / "efficientnet_bs.py",
        )
        return {
            "ConvNextBirdSet": convnext_bs.ConvNextBirdSet,
            "EfficientNetBirdSet": efficientnet_bs.EfficientNetBirdSet,
        }
    finally:
        for name in stub_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


## Running upstream ##


def upstream_clips(path):
    """5 s clips at 32 kHz, each (1, 160000), prepared as BirdSet's tutorial
    and datamodule do (see module docstring), and whether each is partial

    Clips start every 5 s; the last clip is kept if it is partial, as BMZ's
    default final_clip="extend" does.
    """
    audio, sr = torchaudio.load(path)  # (channels, n), float32
    audio = audio.mean(dim=0, keepdim=True)  # stereo -> channel mean, like BMZ
    n = audio.shape[1]
    clip_len = CLIP_SECONDS * sr
    n_clips = max(1, int(np.ceil(n / clip_len - 1e-9)))
    resample = torchaudio.transforms.Resample(orig_freq=sr, new_freq=SR)
    clips = []
    partial = np.array([(i + 1) * clip_len > n for i in range(n_clips)])
    for i in range(n_clips):
        clip = audio[:, i * clip_len : (i + 1) * clip_len]
        if sr != SR:
            clip = resample(clip)
        clip = clip[:, : CLIP_SECONDS * SR]
        clip = torch.nn.functional.pad(clip, (0, CLIP_SECONDS * SR - clip.shape[1]))
        clips.append(clip)
    return clips, partial


def hf_model(upstream_model):
    """The transformers ...ForImageClassification inside the upstream wrapper"""
    return upstream_model.model.model


@torch.no_grad()
def run_upstream(model, path):
    """Upstream logits (n_clips, n_classes), embeddings (n_clips, dim), and
    whether each clip runs past the end of the file"""
    hf = hf_model(model)
    base = hf.convnext if hasattr(hf, "convnext") else hf.efficientnet
    logits, embeddings = [], []
    clips, partial = upstream_clips(path)
    for clip in clips:
        x = model.preprocess(clip)  # (1, 1, n_mels, n_frames)
        logits.append(model(x).numpy())
        embeddings.append(base(x).pooler_output.reshape(1, -1).numpy())
    return np.concatenate(logits), np.concatenate(embeddings), partial


def assert_close_scaled(actual, expected, tol, name):
    """|BMZ - upstream| <= tol * max(1, max |upstream|), element-wise"""
    if len(expected) == 0:
        return
    scale = max(1.0, float(np.abs(expected).max()))
    assert_allclose_report(
        actual, expected, atol=tol * scale, name=f"{name} (scale {scale:.3g})"
    )


## Fixtures ##


@pytest.fixture(scope="module")
def upstream_classes():
    return load_upstream_classes(REPO)


@pytest.fixture(scope="module", params=MODELS)
def model_name(request):
    return request.param


_MODEL_CACHE = {}


@pytest.fixture(scope="module")
def models(model_name, upstream_classes):
    """(BMZ model, upstream model) for model_name, loaded once per session"""
    if model_name not in _MODEL_CACHE:
        import bioacoustics_model_zoo as bmz

        bmz_model = getattr(bmz, model_name)()
        bmz_model.device = torch.device("cpu")
        bmz_model.network.to("cpu").eval()
        upstream = upstream_classes[UPSTREAM_CLS[model_name]]().eval()
        _MODEL_CACHE[model_name] = (bmz_model, upstream, {})
    return _MODEL_CACHE[model_name]


def outputs(models, audio_files, audio_key):
    """BMZ and upstream logits and embeddings for one recording, cached"""
    bmz_model, upstream, cache = models
    if audio_key not in cache:
        path = audio_files[audio_key]
        up_logits, up_emb, partial = run_upstream(upstream, path)
        bmz_logits = bmz_model.predict([path], progress_bar=False)
        bmz_emb = bmz_model.embed([path], progress_bar=False)
        cache[audio_key] = (bmz_logits, bmz_emb, up_logits, up_emb, partial)
    return cache[audio_key]


## Tests ##


def test_same_weights_and_classes(models):
    bmz_model, upstream, _ = models
    hf = hf_model(upstream)
    assert list(bmz_model.classes) == [
        hf.config.id2label[i] for i in range(hf.config.num_labels)
    ]
    up_state = hf.state_dict()
    bmz_state = bmz_model.network.state_dict()
    assert set(up_state) == set(bmz_state), (
        f"missing {sorted(set(up_state) - set(bmz_state))[:5]}, "
        f"extra {sorted(set(bmz_state) - set(up_state))[:5]}"
    )
    differing = [
        k for k in up_state if not torch.equal(up_state[k], bmz_state[k].cpu())
    ]
    assert not differing, f"weights differ in {differing[:5]}"


def test_same_spectrogram_settings(models):
    """The preprocessing parameters BMZ hard-codes match upstream's wrapper"""
    bmz_model, upstream, _ = models
    p = bmz_model.preprocessor.pipeline
    spec, mel = upstream.spectrogram_converter, upstream.mel_converter
    assert p.to_spec.params["n_fft"] == spec.n_fft
    assert p.to_spec.params["hop_length"] == spec.hop_length
    assert p.to_spec.params["power"] == spec.power
    assert p.to_mel.params["n_mels"] == mel.n_mels
    assert p.to_mel.params["sample_rate"] == mel.sample_rate
    assert p.power_to_db.params["top_db"] == upstream.powerToDB.top_db
    assert p.rescale.params["input_mean"] == -4.268
    assert p.rescale.params["input_std"] == 4.569
    assert bmz_model.preprocessor.sample_duration == CLIP_SECONDS


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_logits_match(models, model_name, audio_files, audio_key):
    bmz, _, up, _, partial = outputs(models, audio_files, audio_key)
    starts = bmz.index.get_level_values("start_time").to_numpy()
    np.testing.assert_allclose(starts, np.arange(len(up)) * CLIP_SECONDS)
    bmz = bmz.values
    record_score_diffs(model_name, audio_key, bmz, up, "logit", name="logits")
    if partial.any():
        record_score_diffs(
            model_name,
            audio_key,
            bmz[partial],
            up[partial],
            "logit",
            name="logits, partial clip",
        )
    assert_close_scaled(
        bmz[~partial], up[~partial], FULL_CLIP_TOL[0], "logits, full clips"
    )
    assert_close_scaled(
        bmz[partial],
        up[partial],
        TOLERANCES[model_name][audio_key][0],
        "logits, partial clip",
    )
    if audio_key != "silence":  # constant input: ranking ties are not meaningful
        assert_same_top_k(bmz, up, k=5, name="logits")


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_embeddings_match(models, model_name, audio_files, audio_key):
    _, bmz, _, up, partial = outputs(models, audio_files, audio_key)
    assert bmz.shape == up.shape, f"BMZ {bmz.shape} vs upstream {up.shape}"
    bmz = bmz.values
    assert_close_scaled(
        bmz[~partial], up[~partial], FULL_CLIP_TOL[1], "embeddings, full clips"
    )
    assert_close_scaled(
        bmz[partial],
        up[partial],
        TOLERANCES[model_name][audio_key][1],
        "embeddings, partial clip",
    )

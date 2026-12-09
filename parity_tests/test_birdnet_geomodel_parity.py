"""BirdNET+ Geomodel V4.0: BMZ `BirdNETGeomodel` vs the geomodel repository's predict.py

Upstream reference: https://github.com/birdnet-team/geomodel at tag v4.0, the
code the release notes give for inference:

    from model.io import load
    from predict import species_list
    predictor = load("BirdNET+_Geomodel_V4.0_Global_17K_FP32.pt")  # release checkpoint
    scores = species_list(predictor, lat, lon, week)  # week -1: whole year

`load` rebuilds the network from the training-code classes and the checkpoint's
state dict, and `Predictor.scores` applies the release's score curve, floors and
caps to the logits. `species_list` returns one score per output in label order;
for week -1 or 0 it runs weeks 1-48 and takes the maximum per species.
`predict.py`'s command line keeps species with score >= threshold (default 0.1).

BMZ runs the release's TorchScript export (`..._TorchScript.pt`, which has the
score curve, floors and caps built in) on a batch of [lat, lon, week] rows, and
computes year-round the same way (max over weeks 1-48). The test also runs BMZ
on the release's FP32 ONNX export through `checkpoint_path`.

Requires: a clone of https://github.com/birdnet-team/geomodel (any checkout; the
test extracts tag v4.0 with `git archive`), given as

    GEOMODEL_REPO=/path/to/geomodel pytest parity_tests/test_birdnet_geomodel_parity.py -v

The reference code needs only numpy and torch. The reference checkpoint
(`..._FP32.pt`) and BMZ's files are downloaded from the sammlapp/BirdNET_GeoModel
Hugging Face repo and checked against the release's SHA256SUMS.txt.

There is no audio, so the `audio_files` fixture does not apply. Test cases are
(latitude, longitude, week) queries in `QUERIES`: sites on several continents,
weeks 1 and 48, year-round, the poles, both sides of the antimeridian, open ocean,
Antarctica and 200 random queries (some year-round).

Known differences: none. A v4.0 export given week 0 or -1 computes week 48 or
47, not year-round; BMZ never passes those to the model (it runs weeks 1-48 and
takes the maximum, like predict.py). BMZ checks that lat is in [-90, 90], lon in
[-180, 180] and week is 1-48, None, -1 or 0; the reference checks only the week,
and only on the command line.

Measured agreement (geomodel v4.0, torch 2.11.0, onnxruntime 1.23.2, CPU, macOS
arm64), max |diff| in scores over all species:
    TorchScript (BMZ default): 3.2e-6 (batched queries; 2.4e-7 one at a time)
    ONNX FP32:                 2.4e-6
    species lists at 0.1:      identical
The test run prints a table of these differences at the end.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import assert_allclose_report, record_score_diffs

REPO = os.environ.get("GEOMODEL_REPO")
if not REPO:
    pytest.skip(
        "set GEOMODEL_REPO to a clone of https://github.com/birdnet-team/geomodel",
        allow_module_level=True,
    )

TAG = "v4.0"
VERSION = "4.0"
N_CLASSES = 17612
THRESHOLD = 0.1  # predict.py and BMZ default
SCORE_ATOL = 2e-5  # measured 3.2e-6

# from the v4.0 release's SHA256SUMS.txt
RELEASE_SHA256 = {
    "BirdNET+_Geomodel_V4.0_Global_17K_FP32.pt": "8b03b1bd575f3d77677c3a89f4598a0dd76fb7715577af5e13bc0c08e47b583f",
    "BirdNET+_Geomodel_V4.0_Global_17K_TorchScript.pt": "2c15e4b50011f062ce032e14f23c3a8e9f50e15e9e5f9c5e13e9e257c4ff7d2d",
    "BirdNET+_Geomodel_V4.0_Global_17K_FP32.onnx": "2e33a2b002ce476b8428cd9775ab9100aa590949aa3aa9679bc5797fa738b633",
}

# (latitude, longitude, week); week None = year-round (reference: week -1)
QUERIES = {
    "ithaca_wk20": [(42.44, -76.50, 20)],
    "sierra_nevada_wk1": [(37.42, -119.15, 1)],
    "berlin_wk48": [(52.52, 13.40, 48)],
    "cape_town_wk26": [(-33.92, 18.42, 26)],
    "amazon_wk30": [(-3.47, -62.37, 30)],
    "year_round": [(42.44, -76.50, None)],
    "open_pacific_wk10": [(-30.0, -140.0, 10)],
    "antarctica_wk2": [(-80.0, 30.0, 2)],
    "north_pole": [(90.0, 0.0, 24)],
    "south_pole": [(-90.0, 0.0, 24)],
    "antimeridian": [(10.0, 180.0, 12), (10.0, -180.0, 12)],
    "random_200": None,  # filled below
}
_rng = np.random.default_rng(0)
QUERIES["random_200"] = [
    (
        float(_rng.uniform(-90, 90)),
        float(_rng.uniform(-180, 180)),
        None if w == 0 else int(w),
    )
    for w in _rng.integers(0, 49, size=200)  # 0 -> year-round
]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _hf_file(name):
    import huggingface_hub
    from bioacoustics_model_zoo.birdnet_geomodel import GEOMODEL_REPO_ID

    return huggingface_hub.hf_hub_download(GEOMODEL_REPO_ID, name)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """(predictor, species_list function) from the geomodel repo at TAG"""
    tag_dir = tmp_path_factory.mktemp("geomodel_" + TAG)
    archive = subprocess.run(
        ["git", "-C", REPO, "archive", TAG, "--", "model", "predict.py"],
        check=True,
        capture_output=True,
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(tag_dir)], input=archive, check=True)

    saved = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k in ("model", "predict") or k.startswith("model.")
    }
    sys.path.insert(0, str(tag_dir))
    try:
        import predict
        from model.io import load

        predictor = load(_hf_file("BirdNET+_Geomodel_V4.0_Global_17K_FP32.pt"))
        yield predictor, predict.species_list
    finally:
        sys.path.remove(str(tag_dir))
        for k in list(sys.modules):
            if k in ("model", "predict") or k.startswith("model."):
                del sys.modules[k]
        sys.modules.update(saved)


@pytest.fixture(scope="module")
def bmz_default_model():
    from bioacoustics_model_zoo import BirdNETGeomodel

    return BirdNETGeomodel()


@pytest.fixture(scope="module")
def bmz_onnx_model():
    pytest.importorskip("onnxruntime")
    from bioacoustics_model_zoo import BirdNETGeomodel

    return BirdNETGeomodel(
        checkpoint_path=_hf_file("BirdNET+_Geomodel_V4.0_Global_17K_FP32.onnx")
    )


def run_reference(reference, queries):
    """(n_queries, n_classes) scores, label order"""
    predictor, species_list = reference
    return np.stack(
        [
            species_list(predictor, lat, lon, -1 if week is None else week)
            for lat, lon, week in queries
        ]
    )


def run_bmz(model, queries):
    lat, lon, week = zip(*queries)
    return model(list(lat), list(lon), list(week)).to_numpy()


@pytest.mark.parametrize("name", list(RELEASE_SHA256))
def test_hf_files_match_release(name):
    """BMZ's and the reference's checkpoints are the v4.0 release files"""
    assert _sha256(_hf_file(name)) == RELEASE_SHA256[name]


def test_default_checkpoint(bmz_default_model):
    from bioacoustics_model_zoo.birdnet_geomodel import GEOMODEL_HF_FILES

    assert bmz_default_model.version == VERSION
    assert bmz_default_model.backend == "torchscript"
    assert (
        GEOMODEL_HF_FILES[VERSION]["checkpoint"]
        == "BirdNET+_Geomodel_V4.0_Global_17K_TorchScript.pt"
    )


def test_classes_match(reference, bmz_default_model):
    predictor, _ = reference
    assert len(predictor.species) == N_CLASSES
    assert bmz_default_model.species_ids == predictor.species
    assert len(bmz_default_model.classes) == N_CLASSES


@pytest.mark.parametrize("query_key", list(QUERIES))
@pytest.mark.parametrize("backend", ["torchscript", "onnx"])
def test_scores(query_key, backend, reference, request):
    model = request.getfixturevalue(
        "bmz_default_model" if backend == "torchscript" else "bmz_onnx_model"
    )
    queries = QUERIES[query_key]
    expected = run_reference(reference, queries)
    actual = run_bmz(model, queries)
    record_score_diffs(
        f"BirdNETGeomodel 4.0 {backend}", query_key, actual, expected, "sigmoid"
    )
    assert_allclose_report(actual, expected, atol=SCORE_ATOL, name="scores")


@pytest.mark.parametrize("query_key", [k for k in QUERIES if len(QUERIES[k]) == 1])
def test_species_list(query_key, reference, bmz_default_model):
    """get_species_list() (threshold 0.1) keeps predict.py's species, in its order

    Species within SCORE_ATOL of the threshold may land on either side, and
    species with scores within SCORE_ATOL of each other may swap; neither counts.
    """
    (lat, lon, week) = QUERIES[query_key][0]
    ref = run_reference(reference, [(lat, lon, week)])[0]
    df = bmz_default_model.get_species_list(lat, lon, week)

    clear = np.abs(ref - THRESHOLD) > SCORE_ATOL
    ids = np.array(bmz_default_model.species_ids)
    expected = set(ids[(ref >= THRESHOLD) & clear])
    got = set(df["species_id"]) & set(ids[clear])
    assert got == expected, (
        f"only BMZ: {sorted(got - expected)[:10]}; "
        f"only reference: {sorted(expected - got)[:10]}"
    )
    # sorted by score, matching the reference's scores
    assert df["probability"].is_monotonic_decreasing
    idx = {s: i for i, s in enumerate(ids)}
    np.testing.assert_allclose(
        df["probability"], ref[[idx[s] for s in df["species_id"]]], atol=SCORE_ATOL
    )

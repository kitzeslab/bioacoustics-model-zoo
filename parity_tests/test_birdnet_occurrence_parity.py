"""BirdNET 2.4 occurrence (geo/meta) model: BMZ `BirdNETOccurrenceModel` vs upstream `birdnet`

Upstream reference: the `birdnet` package's geo model 2.4, which BirdNET-Analyzer
3.x runs for location-based species lists (`run_geomodel(version="2.4")` calls
`birdnet.load("geo", "2.4", "tf")`). This test calls:

    birdnet.load("geo", "2.4", "tf").predict_session(min_confidence=0.0).run(
        latitude, longitude, week=week)          # week=None for year-round

and compares `species_probs` (all 6522 classes, in label order) with
`BirdNETOccurrenceModel.species_probabilities(lat, lon, week)`.

Upstream preprocessing: none. The input is one float32 row
[latitude, longitude, week]; week=None is passed to the model as -1
(year-round). The output is one sigmoid-scale score per class, read from
output tensor 62 of upstream's FP32 TFLite file. No post-processing besides
masking scores below `min_confidence` (0.03 by default; set to 0 here).
Upstream checks latitude in [-90, 90], longitude in [-180, 180] and week in
1..48 or None; BMZ does not check its inputs.

Requires: pip install birdnet  (downloads its own copy of the geo model from
Zenodo record 15050749, BirdNET_v2.4_tflite_int8.zip, member meta-model.tflite)

There is no audio, so the `audio_files` fixture does not apply. Instead the
test cases are (latitude, longitude, week) queries in `QUERIES`: sites on
several continents, the first and last weeks, year-round, the poles, both
sides of the antimeridian, (0, 0), (-1, -1) and 200
random queries.

Known differences:
- No location: `get_species_list(lat=None, lon=None)` returns every class
  with relative_probability NaN, without running the model (as BirdNET-Analyzer
  2.x did for lat=lon=-1). Upstream `birdnet` requires a location. -1/-1 is an
  ordinary location for both (a point in the Gulf of Guinea), and the queries
  include it. `test_species_list_no_location` checks the None case.
- Year-round: both take week=None and feed the model -1 (BMZ also accepts
  week=-1). The model gives the same output for any week <= 0.
- Input checks: upstream rejects latitude outside [-90, 90], longitude outside
  [-180, 180] and weeks outside 1..48 (or None); BMZ does not check.

Fixed (BMZ 0.13.x): checkpoint. BMZ used to download
`V2.4/BirdNET_GLOBAL_6K_V2.4_MData_Model_FP16.tflite`, byte-identical to
BirdNET-Analyzer's original 2.4 meta-model (commit b32cdc5, June 2023), a
smaller network (6522-512-256-128-144 dense layers). BirdNET-Analyzer replaced
it in January 2024 (commit 9e23983, "species range model update") with
`BirdNET_GLOBAL_6K_V2.4_MData_Model_V2_FP16.tflite`, a larger network
(6522-1024-512-256-144), used by Analyzer 1.3 through 2.4, still labelled 2.4.
Upstream `birdnet` (and so Analyzer 3.x) uses the FP32 version of that newer
model (its weights equal the V2 FP16 file's to within FP16 rounding, 4.9e-4;
scores differ by up to 0.14). With the 2023 file BMZ's scores differed from
upstream by up to 0.9994, and species lists at threshold 0.03 differed (Ithaca
week 20: 119 vs 132 species; year-round at Ithaca: 200 vs 255; the poles: 13
vs 43). BMZ now downloads upstream's FP32 file
(`V2.4/geomodel_v2.4_2024_model-fp32.tflite`, byte-identical to
`model-fp32.tflite` from `birdnet`).

Measured agreement (birdnet 1.6.0, ai-edge-litert 2.1.3, CPU, macOS arm64),
max |diff| in scores over all classes:
    BMZ default checkpoint, every query:          0 (identical)
    BMZ with upstream's checkpoint, every query:  0 (identical)
    species lists at threshold 0.03:              identical
The test run prints a table of these differences at the end.
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from conftest import assert_allclose_report, assert_same_top_k, record_score_diffs

birdnet = pytest.importorskip(
    "birdnet", reason="upstream `birdnet` package not installed"
)

N_CLASSES = 6522
THRESHOLD = 0.03  # default of both BMZ get_species_list and upstream min_confidence

# (latitude, longitude, week); week None = year-round (BMZ week=-1)
QUERIES = {
    "ithaca_wk20": [(42.44, -76.50, 20)],
    "sierra_nevada_wk1": [(37.42, -119.15, 1)],
    "berlin_wk48": [(52.52, 13.40, 48)],
    "cape_town_wk26": [(-33.92, 18.42, 26)],
    "amazon_wk30": [(-3.47, -62.37, 30)],
    "year_round": [(42.44, -76.50, None)],
    "null_island": [(0.0, 0.0, 10)],
    "minus_one_location": [(-1.0, -1.0, None)],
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

# BMZ with upstream's checkpoint: same file, same interpreter, so identical
UPSTREAM_CHECKPOINT_ATOL = 1e-6
# BMZ default checkpoint vs upstream: should be identical once BMZ ships
# upstream's model
DEFAULT_ATOL = 1e-6


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bmz_week(week):
    return -1 if week is None else week


@pytest.fixture(scope="module")
def upstream_model():
    return birdnet.load("geo", "2.4", "tf")


@pytest.fixture(scope="module")
def upstream_session(upstream_model):
    with upstream_model.predict_session(min_confidence=0.0) as session:
        yield session


@pytest.fixture(scope="module")
def bmz_default_model():
    from bioacoustics_model_zoo import BirdNETOccurrenceModel

    return BirdNETOccurrenceModel()


@pytest.fixture(scope="module")
def bmz_upstream_ckpt_model(upstream_model):
    """BMZ's inference code running upstream's checkpoint file"""
    from bioacoustics_model_zoo import BirdNETOccurrenceModel

    return BirdNETOccurrenceModel(checkpoint_path=upstream_model.model_path)


def run_upstream(session, queries):
    """(n_queries, n_classes) scores, classes in label order (same as BMZ)"""
    return np.stack(
        [
            np.asarray(session.run(lat, lon, week=week).species_probs)
            for lat, lon, week in queries
        ]
    )


def run_bmz(model, queries):
    return np.stack(
        [
            model.species_probabilities(lat, lon, _bmz_week(week))
            for lat, lon, week in queries
        ]
    )


def test_classes_match(upstream_model, bmz_default_model):
    upstream_classes = np.array(list(upstream_model.species_list))
    assert len(upstream_classes) == N_CLASSES
    assert len(bmz_default_model.classes) == N_CLASSES
    np.testing.assert_array_equal(bmz_default_model.classes, upstream_classes)


def test_default_checkpoint_matches_upstream(upstream_model):
    """BMZ's default meta-model file is byte-identical to upstream's"""
    import huggingface_hub
    from bioacoustics_model_zoo.birdnet import BIRDNET_HF_HANDLES

    handle = BIRDNET_HF_HANDLES["2.4"]
    bmz_path = huggingface_hub.hf_hub_download(
        handle["repo_id"], handle["tflite_FP32_metamodel"]
    )
    upstream_path = Path(upstream_model.model_path)
    assert _sha256(bmz_path) == _sha256(upstream_path), (
        f"BMZ meta-model {Path(bmz_path).name} ({Path(bmz_path).stat().st_size} bytes) "
        f"is not upstream's {upstream_path.name} ({upstream_path.stat().st_size} bytes); "
        "see the module docstring"
    )


@pytest.mark.parametrize("query_key", list(QUERIES))
def test_scores_with_upstream_checkpoint(
    query_key, upstream_session, bmz_upstream_ckpt_model
):
    """BMZ's inference code (input layout, week, output tensor) matches upstream"""
    queries = QUERIES[query_key]
    expected = run_upstream(upstream_session, queries)
    actual = run_bmz(bmz_upstream_ckpt_model, queries)
    record_score_diffs(
        "BirdNETOccurrenceModel upstream ckpt", query_key, actual, expected, "sigmoid"
    )
    assert_allclose_report(
        actual, expected, atol=UPSTREAM_CHECKPOINT_ATOL, name="scores"
    )
    assert_same_top_k(actual, expected, k=10)


@pytest.mark.parametrize("query_key", list(QUERIES))
def test_default_scores(query_key, upstream_session, bmz_default_model):
    """BMZ as users get it vs upstream"""
    queries = QUERIES[query_key]
    expected = run_upstream(upstream_session, queries)
    actual = run_bmz(bmz_default_model, queries)
    record_score_diffs(
        "BirdNETOccurrenceModel default", query_key, actual, expected, "sigmoid"
    )
    assert_allclose_report(actual, expected, atol=DEFAULT_ATOL, name="scores")


def _species_sets(bmz_model, upstream_model, lat, lon, week):
    bmz = set(
        bmz_model.get_species_list(
            lat=lat, lon=lon, week=_bmz_week(week), threshold=THRESHOLD
        ).apply(lambda r: f"{r.scientific_name}_{r.common_name}", axis=1)
    )
    with upstream_model.predict_session(min_confidence=THRESHOLD) as session:
        up = session.run(lat, lon, week=week)
        up = set(up.species_list[~up.species_masked])
    return bmz, up


@pytest.mark.parametrize(
    "query_key",
    [k for k in QUERIES if len(QUERIES[k]) == 1],
)
def test_species_list(query_key, upstream_model, bmz_default_model):
    """get_species_list(threshold=0.03) gives upstream's species list"""
    (lat, lon, week) = QUERIES[query_key][0]
    bmz, up = _species_sets(bmz_default_model, upstream_model, lat, lon, week)
    assert (
        bmz == up
    ), f"only BMZ: {sorted(bmz - up)[:10]}; only upstream: {sorted(up - bmz)[:10]}"


def test_species_list_no_location(bmz_default_model):
    """lat=lon=None: every class, unscored (BirdNET-Analyzer 2.x's lat=lon=-1)"""
    for kwargs in ({}, {"week": 20}, {"threshold": 0.5}):
        df = bmz_default_model.get_species_list(None, None, **kwargs)
        assert len(df) == N_CLASSES, kwargs
        assert df["relative_probability"].isna().all(), kwargs

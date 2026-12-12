"""Tests for BirdNETGeomodel (BirdNET+ Geomodel V4.0, TorchScript).

Agreement with the geomodel repository's own inference code is checked in
parity_tests/test_birdnet_geomodel_parity.py.
"""

import numpy as np
import pandas as pd
import pytest

N_CLASSES = 17612
ITHACA = (42.44, -76.50)


@pytest.fixture(scope="module")
def geo():
    from bioacoustics_model_zoo import BirdNETGeomodel

    return BirdNETGeomodel()


def test_registered():
    import bioacoustics_model_zoo as bmz

    assert bmz.list_models()["BirdNETGeomodel"] is bmz.BirdNETGeomodel


def test_unknown_version_without_files():
    from bioacoustics_model_zoo import BirdNETGeomodel

    with pytest.raises(ValueError, match="available"):
        BirdNETGeomodel(version="9.9")


@pytest.mark.slow
class TestBirdNETGeomodel:
    def test_init(self, geo):
        assert geo.version == "4.0"
        assert geo.backend == "torchscript"
        assert len(geo.classes) == len(geo.species_ids) == N_CLASSES
        assert geo.species_ids[0] == "BN00001"
        assert len(set(geo.classes)) == N_CLASSES

    def test_call_single(self, geo):
        df = geo(*ITHACA, 20)
        assert df.shape == (1, N_CLASSES)
        assert list(df.columns) == list(geo.classes)
        assert df.index.names == ["lat", "lon", "week"]
        assert df.index[0] == (*ITHACA, 20)
        x = df.to_numpy()
        assert np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()

    def test_call_batch_broadcasts(self, geo):
        df = geo([42.44, 51.51], [-76.50, -0.13], 20)
        assert df.shape == (2, N_CLASSES)
        single = geo(51.51, -0.13, 20)
        np.testing.assert_allclose(
            df.iloc[[1]].to_numpy(), single.to_numpy(), atol=1e-5
        )

    def test_year_round_is_max_over_weeks(self, geo):
        weekly = geo(*ITHACA, list(range(1, 49))).to_numpy()
        for week in (None, -1, 0):
            df = geo(*ITHACA, week)
            assert df.index[0][2] == -1
            np.testing.assert_allclose(df.to_numpy()[0], weekly.max(0), atol=1e-5)
        # default week is year-round
        pd.testing.assert_frame_equal(geo(*ITHACA), geo(*ITHACA, None))

    def test_mixed_weeks(self, geo):
        df = geo(*ITHACA, [20, None])
        assert list(df.index.get_level_values("week")) == [20, -1]
        np.testing.assert_allclose(
            df.to_numpy(),
            np.concatenate([geo(*ITHACA, 20).to_numpy(), geo(*ITHACA).to_numpy()]),
            atol=1e-5,
        )

    @pytest.mark.parametrize(
        "lat, lon, week",
        [
            (42.0, -76.0, 49),
            (42.0, -76.0, 20.5),
            (42.0, -76.0, -2),
            (95.0, 0.0, 1),
            (0.0, 181.0, 1),
            (None, 0.0, 1),
        ],
    )
    def test_call_invalid(self, geo, lat, lon, week):
        with pytest.raises(ValueError):
            geo(lat, lon, week)

    def test_species_list(self, geo):
        df = geo.get_species_list(*ITHACA, 20)
        assert list(df.columns) == [
            "species_id",
            "scientific_name",
            "common_name",
            "probability",
        ]
        assert 0 < len(df) < N_CLASSES
        assert (df.probability >= 0.1).all()  # default threshold
        assert df.probability.is_monotonic_decreasing
        scores = geo(*ITHACA, 20).iloc[0]
        assert len(df) == (scores >= 0.1).sum()

    def test_species_list_threshold(self, geo):
        n01 = len(geo.get_species_list(*ITHACA, 20))
        assert len(geo.get_species_list(*ITHACA, 20, threshold=0.03)) > n01
        assert len(geo.get_species_list(*ITHACA, 20, threshold=None)) == N_CLASSES

    def test_species_list_batch(self, geo):
        lists = geo.get_species_list([42.44, 51.51], [-76.50, -0.13], [20, None])
        assert isinstance(lists, list) and len(lists) == 2
        assert set(lists[0].species_id) == set(
            geo.get_species_list(*ITHACA, 20).species_id
        )
        assert set(lists[1].species_id) == set(
            geo.get_species_list(51.51, -0.13).species_id
        )

    def test_species_list_no_location(self, geo):
        df = geo.get_species_list(None, None)
        assert len(df) == N_CLASSES
        assert df.probability.isna().all()
        assert list(df.species_id) == geo.species_ids

    @pytest.mark.parametrize("lat, lon", [(42.44, None), (None, -76.5)])
    def test_species_list_one_coordinate_raises(self, geo, lat, lon):
        with pytest.raises(ValueError, match="both lat and lon"):
            geo.get_species_list(lat, lon)


@pytest.mark.slow
def test_version_3_0_3():
    pytest.importorskip("onnxruntime")
    from bioacoustics_model_zoo import BirdNETGeomodel

    geo = BirdNETGeomodel(version="3.0.3")
    assert geo.backend == "onnx"
    assert len(geo.classes) == 12314
    assert geo(*ITHACA, 20).shape == (1, 12314)
    assert len(geo.get_species_list(*ITHACA)) > 0


def test_hf_files_are_pinned_to_a_revision(tmp_path):
    """default files come from a pinned commit of the HF repo"""
    from unittest.mock import patch
    from bioacoustics_model_zoo import birdnet_geomodel

    with patch.object(
        birdnet_geomodel, "hf_download_cached", return_value=str(tmp_path / "x")
    ) as mock_download:
        with pytest.raises(Exception):  # the fake files cannot be loaded
            birdnet_geomodel.BirdNETGeomodel()
    assert mock_download.call_count >= 1
    for call in mock_download.call_args_list:
        assert call.kwargs["revision"] == birdnet_geomodel.GEOMODEL_HF_REVISION
    assert len(birdnet_geomodel.GEOMODEL_HF_REVISION) == 40

"""Test suite for Perch model functionality."""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
import pandas as pd

# Skip all Perch tests if dependencies are not available
try:
    import tensorflow as tf
    import opensoundscape
    from bioacoustics_model_zoo import Perch

    HAS_PERCH_DEPS = True
except ImportError:
    HAS_PERCH_DEPS = False

SKIP_PERCH = not HAS_PERCH_DEPS


@pytest.fixture
def sample_audio_path():
    """Return path to test audio file."""
    return "tests/data/birds_10s.wav"


@pytest.fixture
def fake_perch_kaggle_dir(tmp_path):
    """Create the class-list assets Perch.__init__ reads from the Kaggle model folder."""
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    (assets_dir / "label.csv").write_text("ebird2021\nsp1\nsp2\n")
    (assets_dir / "order.csv").write_text("ebird2021_orders\no1\n")
    (assets_dir / "family.csv").write_text("ebird2021_families\nf1\n")
    (assets_dir / "genus.csv").write_text("ebird2021_genera\ng1\n")
    return tmp_path


@pytest.fixture
def mocked_perch(fake_perch_kaggle_dir):
    """Construct Perch with the Kaggle download and SavedModel load mocked out."""
    mock_tf_model = MagicMock()
    with (
        patch(
            "kagglehub.model_download", return_value=str(fake_perch_kaggle_dir)
        ) as mock_download,
        patch("tensorflow.saved_model.load", return_value=mock_tf_model) as mock_load,
    ):
        model = Perch()
    return model, mock_download, mock_load, mock_tf_model


@pytest.mark.skipif(SKIP_PERCH, reason="Perch dependencies not available")
class TestPerch:
    """Test Perch model functionality."""

    def test_perch_initialization(self, mocked_perch, fake_perch_kaggle_dir):
        """Test Perch model initialization."""
        model, mock_download, mock_load, mock_tf_model = mocked_perch

        # Verify the default (v8) Kaggle model was downloaded and loaded
        mock_download.assert_called_once_with(
            "google/bird-vocalization-classifier/TensorFlow2/bird-vocalization-classifier/8"
        )
        mock_load.assert_called_once_with(str(fake_perch_kaggle_dir))

        # Verify model has expected attributes
        assert model.tf_model is mock_tf_model
        assert model.version == 8
        assert list(model.classes) == ["sp1", "sp2"]
        assert hasattr(model, "preprocessor")

    def test_perch_predict_method_exists(self, mocked_perch):
        """Test that Perch has predict method."""
        model = mocked_perch[0]
        assert hasattr(model, "predict")
        assert callable(model.predict)

    def test_perch_embed_method_exists(self, mocked_perch):
        """Test that Perch has embed method."""
        model = mocked_perch[0]
        assert hasattr(model, "embed")
        assert callable(model.embed)


@pytest.mark.skipif(HAS_PERCH_DEPS, reason="Dependencies are available")
def test_perch_missing_dependencies():
    """Test that Perch raises appropriate error when dependencies are missing."""
    from bioacoustics_model_zoo import Perch

    with pytest.raises(ImportError) as exc_info:
        Perch()

    assert "requires" in str(exc_info.value).lower()

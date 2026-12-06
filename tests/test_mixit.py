"""Test suite for MixIT separation model functionality."""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np

# Skip all MixIT tests if dependencies are not available
try:
    import tensorflow as tf
    import opensoundscape
    from bioacoustics_model_zoo import SeparationModel

    HAS_MIXIT_DEPS = True
except ImportError:
    HAS_MIXIT_DEPS = False

SKIP_MIXIT = not HAS_MIXIT_DEPS


@pytest.fixture
def temp_cache_dir():
    """Create a temporary cache directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_checkpoint_path(temp_cache_dir):
    """Create a mock checkpoint file."""
    checkpoint_dir = Path(temp_cache_dir) / "model_checkpoint"
    checkpoint_dir.mkdir(parents=True)

    # Create mock checkpoint files
    for filename in [
        "model.ckpt-123.data-00000-of-00001",
        "model.ckpt-123.index",
        "inference.meta",
    ]:
        (checkpoint_dir / filename).touch()

    return str(checkpoint_dir / "model.ckpt-123")


@pytest.fixture
def mock_tf_graph():
    """Mock the TF1 graph/session calls SeparationModel uses to restore a checkpoint."""
    with (
        patch("tensorflow.compat.v1.Graph") as mock_graph,
        patch("tensorflow.compat.v1.Session") as mock_session,
        patch("tensorflow.compat.v1.train.import_meta_graph") as mock_import_meta_graph,
    ):
        yield {
            "graph": mock_graph,
            "session": mock_session,
            "import_meta_graph": mock_import_meta_graph,
        }


@pytest.fixture
def sample_audio_path():
    """Return path to test audio file."""
    return "tests/data/birds_10s.wav"


@pytest.fixture
def mock_audio_data():
    """Create mock audio data for testing."""
    # Create mock audio samples (22050 Hz * 5 seconds)
    samples = np.random.rand(22050 * 5).astype(np.float32)
    return samples


@pytest.mark.skipif(SKIP_MIXIT, reason="MixIT dependencies not available")
class TestSeparationModel:
    """Test MixIT SeparationModel functionality."""

    def test_separation_model_initialization(self, mock_tf_graph, mock_checkpoint_path):
        """Test SeparationModel initialization."""
        model = SeparationModel(checkpoint=mock_checkpoint_path)

        # metagraph is loaded from the checkpoint folder and weights restored
        meta_path = mock_tf_graph["import_meta_graph"].call_args[0][0]
        assert meta_path.name == "inference.meta"
        mock_tf_graph["import_meta_graph"].return_value.restore.assert_called_once_with(
            model.sess, mock_checkpoint_path
        )
        assert hasattr(model, "input_placeholder")
        assert hasattr(model, "output_tensor")

    def test_separation_model_separate_waveform_method(
        self, mock_tf_graph, mock_checkpoint_path
    ):
        """Test separate_waveform method exists and callable."""
        model = SeparationModel(checkpoint=mock_checkpoint_path)

        # Test separate_waveform method exists
        assert hasattr(model, "separate_waveform")
        assert callable(model.separate_waveform)

    def test_separation_model_separate_audio_method(
        self, mock_tf_graph, mock_checkpoint_path
    ):
        """Test separate_audio method exists and callable."""
        model = SeparationModel(checkpoint=mock_checkpoint_path)

        # Test separate_audio method exists
        assert hasattr(model, "separate_audio")
        assert callable(model.separate_audio)

    def test_separation_model_load_separate_write_method(
        self, mock_tf_graph, mock_checkpoint_path
    ):
        """Test load_separate_write method exists and callable."""
        model = SeparationModel(checkpoint=mock_checkpoint_path)

        # Test load_separate_write method exists
        assert hasattr(model, "load_separate_write")
        assert callable(model.load_separate_write)


@pytest.mark.skipif(HAS_MIXIT_DEPS, reason="Dependencies are available")
def test_separation_model_missing_dependencies():
    """Test that SeparationModel raises appropriate error when dependencies are missing."""
    from bioacoustics_model_zoo import SeparationModel

    with pytest.raises(ImportError) as exc_info:
        SeparationModel(checkpoint="dummy_path")

    assert "required" in str(exc_info.value).lower()

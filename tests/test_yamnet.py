"""Test suite for YAMNet model functionality."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Skip all YAMNet tests if dependencies are not available
try:
    import tensorflow as tf
    import opensoundscape
    from bioacoustics_model_zoo import YAMNet
    HAS_YAMNET_DEPS = True
except ImportError:
    HAS_YAMNET_DEPS = False

SKIP_YAMNET = not HAS_YAMNET_DEPS


@pytest.mark.skipif(SKIP_YAMNET, reason="YAMNet dependencies not available")
class TestYAMNet:
    """Test YAMNet model functionality."""
    
    @patch('tensorflow_hub.load')
    def test_yamnet_initialization(self, mock_hub_load):
        """Test YAMNet model initialization."""
        mock_model = MagicMock()
        mock_hub_load.return_value = mock_model
        
        # Initialize model
        model = YAMNet()
        
        # Verify model has expected attributes
        assert hasattr(model, 'tf_model')
        assert hasattr(model, 'classes')
        assert hasattr(model, 'preprocessor')
    
    @patch('tensorflow_hub.load')
    def test_yamnet_predict_method_exists(self, mock_hub_load):
        """Test that YAMNet has predict method."""
        mock_hub_load.return_value = MagicMock()
        
        model = YAMNet()
        
        # Verify predict method exists
        assert hasattr(model, 'predict')
        assert callable(model.predict)
    
    @patch('tensorflow_hub.load')
    def test_yamnet_embed_method_exists(self, mock_hub_load):
        """Test that YAMNet has embed method."""
        mock_hub_load.return_value = MagicMock()
        
        model = YAMNet()
        
        # Verify embed method exists
        assert hasattr(model, 'embed')
        assert callable(model.embed)


    def test_yamnet_frame_times(self, tmp_path):
        """Frames are labeled with their own file and time, and don't extend past the audio"""
        import numpy as np
        import pandas as pd
        import soundfile as sf

        files = []
        for name, duration in [("a", 3), ("b", 70)]:
            files.append(str(tmp_path / f"{name}.wav"))
            noise = np.random.default_rng(0).normal(0, 0.1, duration * 16000)
            sf.write(files[-1], noise, 16000)
        model = YAMNet()

        def starts(df, file):
            return df.loc[file].index.get_level_values("start_time").to_numpy()

        preds = model.predict(files, progress_bar=False)
        # every 0.48 s, with no gap where b is split into 60 s pieces
        np.testing.assert_allclose(starts(preds, files[0]), np.arange(6) * 0.48)
        np.testing.assert_allclose(starts(preds, files[1]), np.arange(145) * 0.48)

        clips = [(files[1], 50.0, 53.0), (files[0], 1.0, 2.0)]
        index = pd.MultiIndex.from_tuples(
            clips, names=["file", "start_time", "end_time"]
        )
        preds = model.predict(pd.DataFrame(index=index), progress_bar=False)
        np.testing.assert_allclose(
            starts(preds, files[1]), 50 + np.arange(6) * 0.48
        )
        np.testing.assert_allclose(starts(preds, files[0]), [1.0, 1.48])

    def test_yamnet_failed_sample(self, tmp_path):
        """A file that can't be read gives NaN, labeled with its own name"""
        import numpy as np
        import soundfile as sf

        good, bad = str(tmp_path / "good.wav"), str(tmp_path / "bad.wav")
        sf.write(good, np.zeros(3 * 16000), 16000)
        Path(bad).write_text("not audio")
        model = YAMNet()
        preds = model.predict([good, bad, good], progress_bar=False)
        assert list(preds.index.get_level_values("file")) == [good] * 6 + [bad] + [
            good
        ] * 6
        assert preds.loc[bad].isna().all(axis=None)
        assert preds.loc[good].notna().all(axis=None)


@pytest.mark.skipif(HAS_YAMNET_DEPS, reason="Dependencies are available")
def test_yamnet_missing_dependencies():
    """Test that YAMNet raises appropriate error when dependencies are missing."""
    from bioacoustics_model_zoo import YAMNet
    
    with pytest.raises(ImportError) as exc_info:
        YAMNet()
    
    assert "required" in str(exc_info.value).lower()
"""
Test suite for utils module functionality.
"""

import numpy as np
import pytest
import tempfile
import shutil
from pathlib import Path

from bioacoustics_model_zoo import utils


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Cleanup after test
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def test_file_content():
    """Sample file content for testing downloads."""
    return b"test file content for download testing"


class TestUtilsModule:
    """Test utils module functionality."""

    def test_list_models(self):
        """Test listing available models."""
        models = utils.list_models()
        assert isinstance(models, dict)
        assert len(models) > 0

        # Check that BirdNET is in the list (should always be available)
        model_names = list(models.keys())
        assert any("BirdNET" in name for name in model_names)

    def test_describe_models(self):
        """Test model descriptions."""
        descriptions = utils.describe_models()
        assert isinstance(descriptions, dict)
        assert len(descriptions) > 0

        # Check that all models have descriptions
        for model_name, description in descriptions.items():
            assert isinstance(description, str)
            assert len(description) > 0

    def test_register_bmz_model(self):
        """Test model registration decorator."""
        # Get initial model count
        initial_count = len(utils.BMZ_MODEL_LIST)

        @utils.register_bmz_model
        class TestModel:
            """Test model for registration."""

            pass

        # Check that model was added
        assert len(utils.BMZ_MODEL_LIST) == initial_count + 1
        assert TestModel in utils.BMZ_MODEL_LIST

        # Check it appears in list_models
        models = utils.list_models()
        assert "TestModel" in models
        assert models["TestModel"] is TestModel

        # Check that describe_models includes it
        descriptions = utils.describe_models()
        assert "TestModel" in descriptions
        assert descriptions["TestModel"] == "Test model for registration."

    def test_register_bmz_model_multiple_classes(self):
        """Test registering multiple model classes."""
        initial_count = len(utils.BMZ_MODEL_LIST)

        @utils.register_bmz_model
        class FirstTestModel:
            """First test model."""

            pass

        @utils.register_bmz_model
        class SecondTestModel:
            """Second test model."""

            pass

        # Check both models were added
        assert len(utils.BMZ_MODEL_LIST) == initial_count + 2
        assert FirstTestModel in utils.BMZ_MODEL_LIST
        assert SecondTestModel in utils.BMZ_MODEL_LIST

        # Check both appear in list_models
        models = utils.list_models()
        assert "FirstTestModel" in models
        assert "SecondTestModel" in models
        assert models["FirstTestModel"] is FirstTestModel
        assert models["SecondTestModel"] is SecondTestModel

    def test_register_bmz_model_with_init_docstring(self):
        """Test model registration when only __init__ has docstring."""
        initial_count = len(utils.BMZ_MODEL_LIST)

        @utils.register_bmz_model
        class TestModelWithInitDoc:
            def __init__(self):
                """Model with __init__ docstring only."""
                pass

        # Check description comes from __init__
        descriptions = utils.describe_models()
        assert "TestModelWithInitDoc" in descriptions
        assert (
            descriptions["TestModelWithInitDoc"]
            == "Model with __init__ docstring only."
        )

    def test_register_bmz_model_no_docstring(self):
        """Test model registration when no docstring is available."""
        initial_count = len(utils.BMZ_MODEL_LIST)

        @utils.register_bmz_model
        class TestModelNoDoc:
            pass

        # Check default description is used
        descriptions = utils.describe_models()
        assert "TestModelNoDoc" in descriptions
        assert descriptions["TestModelNoDoc"] == "no description"

    def test_download_file_skip_if_exists(self, temp_dir):
        """Test download skips if file already exists."""
        # Create existing file
        existing_file = Path(temp_dir) / "existing.txt"
        with open(existing_file, "w") as f:
            f.write("existing content")

        # This would normally try to download, but should skip since file exists
        url = "https://example.com/existing.txt"
        downloaded_path = utils.download_file(url, save_dir=temp_dir, verbose=False)

        assert downloaded_path == existing_file
        # Content should be unchanged
        with open(downloaded_path, "r") as f:
            content = f.read()
        assert content == "existing content"

    def test_github_url_conversion(self):
        """Test GitHub URL conversion logic."""
        # Test the URL conversion logic used in download_file
        github_url = "https://github.com/user/repo/blob/main/file.txt"
        expected_raw = "https://github.com/user/repo/raw/main/file.txt"

        # Simulate the conversion done in download_file
        if "github.com" in github_url:
            converted_url = str(github_url).replace("/blob/", "/raw/")
            assert converted_url == expected_raw

    def test_collate_to_np_array(self):
        """Test audio sample collation function."""
        # This test would require opensoundscape dependencies and sample data
        # For now, just verify the function exists and can be imported
        assert hasattr(utils, "collate_to_np_array")
        assert callable(utils.collate_to_np_array)

    def test_audio_sample_array_dataloader(self):
        """Test AudioSampleArrayDataloader class."""
        # Verify class exists and can be imported
        assert hasattr(utils, "AudioSampleArrayDataloader")
        assert utils.AudioSampleArrayDataloader is not None


class TestHuggingFaceCached:
    @pytest.mark.parametrize(
        "func_name, hub_name, args",
        [
            ("hf_download_cached", "hf_hub_download", ("a/b", "c.pt")),
            ("hf_snapshot_cached", "snapshot_download", ("a/b",)),
        ],
    )
    def test_cache_first_then_internet(self, monkeypatch, func_name, hub_name, args):
        from huggingface_hub.errors import LocalEntryNotFoundError

        func = getattr(utils, func_name)
        cached, calls = True, []

        def fake_hub(local_files_only=False, **kwargs):
            calls.append((local_files_only, kwargs))
            if local_files_only and not cached:
                raise LocalEntryNotFoundError("not cached")
            return "cache" if local_files_only else "downloaded"

        monkeypatch.setattr(f"huggingface_hub.{hub_name}", fake_hub)

        # cached: used without internet, and arguments such as revision are passed on
        assert func(*args, revision="r") == "cache"
        assert [c[0] for c in calls] == [True]
        assert calls[0][1]["revision"] == "r"

        # not cached: downloaded
        cached = False
        calls.clear()
        assert func(*args, revision="r") == "downloaded"
        assert [c[0] for c in calls] == [True, False]

    def test_other_errors_are_not_hidden(self, monkeypatch):
        """e.g. a bad repo id must not be retried as if it were just uncached"""

        def fake_hub(**kwargs):
            raise ValueError("bad repo id")

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_hub)
        with pytest.raises(ValueError):
            utils.hf_download_cached("a/b", "c.pt")

    def test_from_pretrained_cached(self):
        class FakeModel:
            cached = True

            @classmethod
            def from_pretrained(cls, repo_id, local_files_only=False, **kwargs):
                if local_files_only and not cls.cached:
                    raise OSError("not cached")
                return "cache" if local_files_only else "internet"

        assert utils.from_pretrained_cached(FakeModel, "a/b") == "cache"
        FakeModel.cached = False
        assert utils.from_pretrained_cached(FakeModel, "a/b") == "internet"


class TestDownloadFileInterrupted:
    def test_no_partial_file_left_under_final_name(self, tmp_path, monkeypatch):
        class Response:
            status_code = 200

            @property
            def content(self):
                return b"data"

        monkeypatch.setattr(utils.requests, "get", lambda url: Response())
        path = utils.download_file("https://example.com/f.bin", save_dir=tmp_path)
        assert Path(path).read_bytes() == b"data"
        assert not list(tmp_path.glob("*.partial"))

        # a failed write leaves nothing at the final name
        def failing_replace(*args):
            raise OSError("interrupted")

        monkeypatch.setattr(utils.os, "replace", failing_replace)
        with pytest.raises(OSError):
            utils.download_file(
                "https://example.com/g.bin", save_dir=tmp_path, redownload_existing=True
            )
        assert not (tmp_path / "g.bin").exists()


class TestCenteredAudioTrim:
    """CenteredAudioTrim pads short audio on both sides, like librosa.util.pad_center"""

    @staticmethod
    def _sample(n, sr=100, dtype="float32"):
        from opensoundscape import Audio
        from opensoundscape.sample import AudioSample

        samples = np.arange(1, n + 1, dtype=dtype)
        sample = AudioSample("x.wav", start_time=0, duration=1.0)
        sample.data = Audio(samples, sr)
        return sample

    @pytest.mark.parametrize("n", [1, 20, 37, 99, 100, 150])
    def test_matches_librosa_pad_center(self, n):
        import librosa

        sample = self._sample(n)
        utils.CenteredAudioTrim(target_duration=1.0)(sample)
        x = np.arange(1, n + 1, dtype="float32")
        expected = librosa.util.pad_center(x, size=100) if n < 100 else x[:100]
        np.testing.assert_array_equal(sample.data.samples, expected)
        assert sample.data.samples.dtype == np.float32

    def test_extend_false_raises_on_short_audio(self):
        with pytest.raises(ValueError):
            utils.CenteredAudioTrim(target_duration=1.0, extend=False)(self._sample(20))

    def test_random_trim_of_short_audio_is_centered(self):
        sample = self._sample(20)
        utils.CenteredAudioTrim(target_duration=1.0, random_trim=True)(sample)
        assert np.flatnonzero(sample.data.samples).tolist() == list(range(40, 60))

    def test_preprocessor_save_load_round_trip(self):
        from opensoundscape.preprocess.preprocessors import (
            AudioAugmentationPreprocessor,
            BasePreprocessor,
        )

        pre = AudioAugmentationPreprocessor(sample_duration=5, sample_rate=32000)
        pre.pipeline["trim_audio"] = utils.CenteredAudioTrim(target_duration=5)
        loaded = BasePreprocessor.from_dict(pre.to_dict())
        assert isinstance(loaded.pipeline["trim_audio"], utils.CenteredAudioTrim)
        assert loaded.pipeline["trim_audio"].params.to_dict() == (
            pre.pipeline["trim_audio"].params.to_dict()
        )

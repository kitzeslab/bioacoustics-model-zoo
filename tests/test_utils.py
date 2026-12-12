"""
Test suite for utils module functionality.
"""

import numpy as np
import pytest
import tempfile
import shutil
from pathlib import Path
from types import SimpleNamespace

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


class _FakeRepo:
    """Stands in for a PyGithub repo containing model/a.pb and model/variables/b.data"""

    def __init__(self):
        self.calls = []  # (path, kwargs) of each get_contents call

    def get_contents(self, path, **kwargs):
        self.calls.append((path, kwargs))
        ref = kwargs.get("ref", "main")

        def item(name, type_):
            return SimpleNamespace(
                name=name,
                path=f"{path}/{name}",
                type=type_,
                download_url=f"https://example.com/{ref}/{path}/{name}",
            )

        if path == "model":
            return [item("a.pb", "file"), item("variables", "dir")]
        return [item("b.data", "file")]


class TestDownloadSubfolder:
    @pytest.fixture
    def github(self, monkeypatch):
        """Replace GitHub access with a fake repo; record the urls downloaded"""
        repo, urls = _FakeRepo(), []
        monkeypatch.setattr(
            utils, "Github", lambda *a: SimpleNamespace(get_repo=lambda name: repo)
        )

        def fake_download(url, save_dir, **kwargs):
            urls.append(url)
            path = Path(save_dir) / url.split("/")[-1]
            path.write_text("content")
            return path

        monkeypatch.setattr(utils, "download_file", fake_download)
        return repo, urls

    @pytest.mark.parametrize("ref", ["v1.2.3", None])
    def test_ref(self, github, tmp_path, ref):
        """ref is used for the folder and its subfolders; None: default branch"""
        repo, urls = github
        utils.download_subfolder("a/b", "model", tmp_path, verbose=False, ref=ref)
        kwargs = {} if ref is None else {"ref": ref}
        assert repo.calls == [("model", kwargs), ("model/variables", kwargs)]
        branch = ref or "main"
        assert urls == [
            f"https://example.com/{branch}/model/a.pb",
            f"https://example.com/{branch}/model/variables/b.data",
        ]

    def test_cached_subfolder_passes_ref(self, github, tmp_path):
        repo, _ = github
        path = utils.download_cached_subfolder(
            "a/b",
            "model",
            model_name="m",
            model_version="v1",
            cache_dir=tmp_path,
            ref="v1.2.3",
        )
        assert path.is_relative_to(tmp_path)
        assert all(kwargs == {"ref": "v1.2.3"} for _, kwargs in repo.calls)

    @staticmethod
    def _cached(tmp_path, **kwargs):
        return utils.download_cached_subfolder(
            "a/b", "model", model_name="m", cache_dir=tmp_path, **kwargs
        )

    def test_cached_subfolder_is_loaded_offline(self, github, tmp_path, monkeypatch):
        path = self._cached(tmp_path)

        def no_internet(*args):
            raise ConnectionError("offline")

        monkeypatch.setattr(utils, "Github", no_internet)
        assert self._cached(tmp_path) == path
        # explicitly requested re-download does need internet
        with pytest.raises(ConnectionError):
            self._cached(tmp_path, redownload_existing=True)

    def test_cached_subfolder_missing_file_is_downloaded(self, github, tmp_path):
        repo, _ = github
        path = self._cached(tmp_path)
        (path / "variables" / "b.data").unlink()
        repo.calls.clear()
        self._cached(tmp_path)
        assert repo.calls
        assert (path / "variables" / "b.data").exists()

    def test_interrupted_subfolder_is_not_cached(self, github, tmp_path, monkeypatch):
        """a download that fails partway must be resumed by the next call"""
        repo, _ = github
        fake_download = utils.download_file

        def fail_on_second_file(url, **kwargs):
            if url.endswith("b.data"):
                raise ConnectionError("interrupted")
            return fake_download(url, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(utils, "download_file", fail_on_second_file)
            with pytest.raises(ConnectionError):
                self._cached(tmp_path)
        path = self._cached(tmp_path)
        assert (path / "variables" / "b.data").exists()


class TestHuggingFaceCached:
    def test_cached_file_does_not_use_internet(self, monkeypatch):
        calls = []

        def fake_download(**kwargs):
            calls.append(kwargs)
            return "path"

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        assert utils.hf_download_cached("a/b", "c.pt", revision="r") == "path"
        assert len(calls) == 1
        assert calls[0]["local_files_only"] is True
        assert calls[0]["revision"] == "r"

    def test_uncached_file_is_downloaded(self, monkeypatch):
        from huggingface_hub.errors import LocalEntryNotFoundError

        def fake_download(local_files_only=False, **kwargs):
            if local_files_only:
                raise LocalEntryNotFoundError("not cached")
            return "downloaded"

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
        assert utils.hf_download_cached("a/b", "c.pt") == "downloaded"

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

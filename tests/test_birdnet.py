"""
Test suite for BirdNET model functionality.
"""

import subprocess
import sys
import textwrap

import pytest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

# Skip all BirdNET tests if ai_edge_litert is not available
try:
    import ai_edge_litert

    HAS_TFLITE = True
except ImportError:
    HAS_TFLITE = False


SKIP_BIRDNET2 = not HAS_TFLITE

# 10 s test file in 3 s clips; the final partial clip is kept by default
N_CLIPS_10S = 4


@pytest.fixture
def sample_audio_path():
    """Return path to test audio file."""
    return "tests/data/birds_10s.wav"


@pytest.mark.skipif(SKIP_BIRDNET2, reason="BirdNET dependencies not available")
class TestBirdNET2:
    """Integration tests with the real BirdNET V2.4 checkpoint (downloaded from HF)."""

    @pytest.fixture(scope="class")
    def model(self):
        from bioacoustics_model_zoo import BirdNET_V2

        return BirdNET_V2()

    @pytest.mark.slow
    def test_classes(self, model):
        assert model.version == "2.4"
        assert len(model.classes) == 6522

    @pytest.mark.slow
    def test_birdnet_predict_with_real_audio(self, model, sample_audio_path):
        predictions = model.predict([sample_audio_path])
        assert isinstance(predictions, pd.DataFrame)
        assert predictions.shape == (N_CLIPS_10S, len(model.classes))
        assert list(predictions.columns) == list(model.classes)
        assert predictions.notna().all().all()

    @pytest.mark.slow
    def test_birdnet_embed_with_real_audio(self, model, sample_audio_path):
        embeddings = model.embed([sample_audio_path])
        assert isinstance(embeddings, pd.DataFrame)
        assert embeddings.shape == (N_CLIPS_10S, 1024)


@pytest.mark.skipif(SKIP_BIRDNET2, reason="BirdNET dependencies not available")
class TestBirdNETDeprecatedAlias:
    """`BirdNET` is a deprecated alias for `BirdNET_V2` (remove in next release)."""

    @pytest.mark.slow
    def test_alias_warns_and_is_birdnet_v2(self):
        import bioacoustics_model_zoo as bmz

        with pytest.warns(FutureWarning, match="BirdNET_V2"):
            m = bmz.BirdNET()
        assert isinstance(m, bmz.BirdNET_V2)
        assert len(m.classes) == 6522

    def test_alias_not_listed(self):
        import bioacoustics_model_zoo as bmz

        models = bmz.list_models()
        assert "BirdNET" not in models
        assert "BirdNET_V2" in models

    @pytest.mark.slow
    def test_model_saved_as_alias_reloads(self, tmp_path):
        """Models pickled as `BirdNET` must still load during the deprecation cycle."""
        import bioacoustics_model_zoo as bmz

        with pytest.warns(FutureWarning):
            m = bmz.BirdNET()
        m.initialize_custom_classifier(classes=["a", "b"], hidden_layer_sizes=(8,))
        path = tmp_path / "birdnet.model"
        m.save(path)

        loaded = bmz.BirdNET_V2.load(path)
        assert isinstance(loaded, bmz.BirdNET_V2)
        assert list(loaded.classes) == ["a", "b"]


@pytest.mark.skipif(SKIP_BIRDNET2, reason="BirdNET dependencies not available")
@pytest.mark.slow
class TestBirdNETOccurrenceModel:
    """Real BirdNET 2.4 occurrence (meta) model, downloaded from HF.
    Agreement with upstream `birdnet` is checked in parity_tests/."""

    @pytest.fixture(scope="class")
    def model(self):
        from bioacoustics_model_zoo import BirdNETOccurrenceModel

        return BirdNETOccurrenceModel()

    def test_species_probabilities(self, model):
        p = model.species_probabilities(42.44, -76.5, 20)
        assert p.shape == (len(model.classes),) == (6522,)
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()

    def test_week_none_is_year_round(self, model):
        year_round = model.species_probabilities(42.44, -76.5, -1)
        assert np.isfinite(year_round).all()
        np.testing.assert_array_equal(
            model.species_probabilities(42.44, -76.5), year_round
        )
        np.testing.assert_array_equal(
            model.species_probabilities(42.44, -76.5, None), year_round
        )
        pd.testing.assert_frame_equal(
            model.get_species_list(42.44, -76.5),
            model.get_species_list(42.44, -76.5, week=-1),
        )

    def test_species_probabilities_requires_location(self, model):
        with pytest.raises(ValueError):
            model.species_probabilities(None, None, 20)

    def test_species_list_thresholded_and_sorted(self, model):
        df = model.get_species_list(42.44, -76.5, week=20, threshold=0.1)
        assert list(df.columns) == [
            "scientific_name",
            "common_name",
            "relative_probability",
        ]
        assert 0 < len(df) < 6522
        assert (df.relative_probability >= 0.1).all()
        assert df.relative_probability.is_monotonic_decreasing

    def test_species_list_no_location(self, model):
        for kwargs in ({}, {"week": 20}, {"threshold": 0.5}):
            df = model.get_species_list(None, None, **kwargs)
            assert len(df) == 6522, kwargs
            assert df.relative_probability.isna().all(), kwargs
        assert list(df.scientific_name) == model.scientific_names

    @pytest.mark.parametrize("lat, lon", [(42.44, None), (None, -76.5)])
    def test_species_list_one_coordinate_raises(self, model, lat, lon):
        with pytest.raises(ValueError, match="both lat and lon"):
            model.get_species_list(lat, lon)

    def test_species_list_requires_lat_lon(self, model):
        with pytest.raises(TypeError):
            model.get_species_list()


def test_birdnet2_missing_dependencies():
    """Without tensorflow and ai_edge_litert, the package still imports,
    BirdNET_V2 / BirdNETOccurrenceModel raise an informative ImportError, and the
    pytorch-based BirdNET_V3 is still available.

    Runs in a subprocess with those packages blocked, so it works whether or
    not they are installed here."""
    code = textwrap.dedent(
        """
        import sys
        sys.modules["tensorflow"] = None
        sys.modules["ai_edge_litert"] = None
        import bioacoustics_model_zoo as bmz

        for cls in (bmz.BirdNET_V2, bmz.BirdNETOccurrenceModel):
            try:
                cls()
            except ImportError as e:
                assert "ai_edge_litert" in str(e), str(e)
            else:
                raise AssertionError(f"{cls.__name__} did not raise ImportError")

        assert "BirdNET_V2" in bmz.list_models()

        # deprecated alias also raises the informative error
        try:
            bmz.BirdNET()
        except ImportError as e:
            assert "ai_edge_litert" in str(e), str(e)
        else:
            raise AssertionError("BirdNET did not raise ImportError")
        from bioacoustics_model_zoo import BirdNET_V3
        print("OK")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("OK")


# ---------------------------------------------------------------------------
# BirdNET V3 (PyTorch / TorchScript)
# ---------------------------------------------------------------------------

# BirdNET_V3 needs torch + huggingface_hub (no tflite/tensorflow)
try:
    import torch
    import huggingface_hub  # noqa: F401
    from bioacoustics_model_zoo import BirdNET_V3  # noqa: F401

    HAS_BIRDNET3_DEPS = True
except ImportError:
    HAS_BIRDNET3_DEPS = False

SKIP_BIRDNET3 = not HAS_BIRDNET3_DEPS

N_FAKE_CLASSES = 5
N_EMBED = 1280


@pytest.fixture
def fake_birdnet3_files(tmp_path):
    """Write a tiny TorchScript model and labels CSV mimicking BirdNET V3's
    interface: input [batch, 96000] audio -> (logits [batch, n_classes],
    embeddings [batch, 1280])."""

    class FakeBirdNET3(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Linear(1, N_EMBED)
            self.head = torch.nn.Linear(N_EMBED, N_FAKE_CLASSES)

        def forward(self, x):
            emb = self.embed(x.mean(dim=1, keepdim=True))
            return self.head(emb), emb

    weights = tmp_path / "BirdNET+_V3.0_Global_12K_FP32.pt"
    torch.jit.script(FakeBirdNET3()).save(str(weights))

    labels = tmp_path / "BirdNET+_V3.0_Global_12K_Labels.csv"
    pd.DataFrame(
        {
            "ix": range(N_FAKE_CLASSES),
            "scientific_name": [f"Genus species{i}" for i in range(N_FAKE_CLASSES)],
            "common_name": [f"Bird {i}" for i in range(N_FAKE_CLASSES)],
            "ebird_code": [f"bird{i}" for i in range(N_FAKE_CLASSES)],
        }
    ).to_csv(labels, index=False)

    def fake_download(repo_id, filename, *args, **kwargs):
        assert repo_id == "sammlapp/BirdNET-v3.0"
        # files come from a pinned commit of the repo, not whatever is latest
        assert len(kwargs["revision"]) == 40
        return str(tmp_path / filename)

    with patch("huggingface_hub.hf_hub_download", side_effect=fake_download):
        yield tmp_path


@pytest.mark.skipif(SKIP_BIRDNET3, reason="BirdNET_V3 dependencies not available")
class TestBirdNET3Mocked:
    """Fast tests for BirdNET_V3 using a small stand-in TorchScript model."""

    def test_registered(self):
        import bioacoustics_model_zoo as bmz

        assert "BirdNET_V3" in bmz.list_models()

    def test_init(self, fake_birdnet3_files):
        from bioacoustics_model_zoo import BirdNET_V3

        model = BirdNET_V3(format="torch")
        assert model.preprocessor.sample_duration == 3
        assert model.preprocessor.sample_rate == 32000
        assert len(model.classes) == N_FAKE_CLASSES
        assert model.class_df.shape[0] == N_FAKE_CLASSES
        # default class names are scientific names, per docstring
        assert list(model.classes) == list(model.class_df["scientific_name"])

    @pytest.mark.parametrize("col", ["common_name", "ebird_code"])
    def test_class_names_option(self, fake_birdnet3_files, col):
        from bioacoustics_model_zoo import BirdNET_V3

        model = BirdNET_V3(format="torch", class_names=col)
        assert list(model.classes) == list(model.class_df[col])

    def test_invalid_class_names(self, fake_birdnet3_files):
        from bioacoustics_model_zoo import BirdNET_V3

        with pytest.raises(ValueError):
            BirdNET_V3(format="torch", class_names="not_a_column")

    def test_predict(self, fake_birdnet3_files, sample_audio_path):
        from bioacoustics_model_zoo import BirdNET_V3

        model = BirdNET_V3(format="torch")
        preds = model.predict([sample_audio_path])
        assert isinstance(preds, pd.DataFrame)
        assert len(preds) == N_CLIPS_10S
        assert list(preds.columns) == list(model.classes)

    def test_embed(self, fake_birdnet3_files, sample_audio_path):
        from bioacoustics_model_zoo import BirdNET_V3

        model = BirdNET_V3(format="torch")
        emb = model.embed([sample_audio_path])
        assert isinstance(emb, pd.DataFrame)
        assert emb.shape == (N_CLIPS_10S, N_EMBED)

    def test_batch_forward_targets(self, fake_birdnet3_files, sample_audio_path):
        from bioacoustics_model_zoo import BirdNET_V3
        from opensoundscape import Audio
        from opensoundscape.sample import AudioSample

        model = BirdNET_V3(format="torch")
        # batch_forward does not move the network; keep everything on cpu
        model.device = torch.device("cpu")
        audio = Audio.from_file(sample_audio_path, sample_rate=32000).trim(0, 3)
        samples = [
            AudioSample(sample_audio_path, labels=pd.Series(dtype=float))
            for _ in range(2)
        ]
        for s in samples:
            s.data = audio

        out = model.batch_forward(samples, targets=("logits", "embeddings"))
        assert set(out) == {"logits", "embeddings"}
        assert out["logits"].shape == (2, N_FAKE_CLASSES)
        assert out["embeddings"].shape == (2, N_EMBED)

        out = model.batch_forward(samples, targets=("embeddings",))
        assert set(out) == {"embeddings"}

        with pytest.raises(NotImplementedError):
            model.batch_forward(samples, avgpool=False)

    def test_generate_cams_not_implemented(self, fake_birdnet3_files):
        from bioacoustics_model_zoo import BirdNET_V3

        with pytest.raises(NotImplementedError):
            BirdNET_V3(format="torch").generate_cams(samples=[])


@pytest.mark.skipif(SKIP_BIRDNET3, reason="BirdNET_V3 dependencies not available")
class TestBirdNET3:
    """Integration tests with the real BirdNET V3 checkpoint (downloaded from HF)."""

    @pytest.fixture(scope="class")
    def model(self):
        from bioacoustics_model_zoo import BirdNET_V3

        try:
            return BirdNET_V3(format="torch")
        except Exception as e:
            pytest.skip(f"Could not download/load BirdNET V3: {e}")

    @pytest.mark.slow
    def test_classes(self, model):
        assert len(model.classes) == len(model.class_df) == 11725
        assert "scientific_name" in model.class_df.columns

    @pytest.mark.slow
    def test_predict_with_real_audio(self, model, sample_audio_path):
        preds = model.predict([sample_audio_path])
        assert isinstance(preds, pd.DataFrame)
        assert preds.shape == (N_CLIPS_10S, 11725)
        assert preds.notna().all().all()

    @pytest.mark.slow
    def test_embed_with_real_audio(self, model, sample_audio_path):
        emb = model.embed([sample_audio_path])
        assert isinstance(emb, pd.DataFrame)
        assert emb.shape == (N_CLIPS_10S, 1280)


class TestBirdNETResampling:
    """resample_type="scipy": per-clip FFT resampling like the upstream `birdnet` package

    These need no checkpoint. Agreement with upstream itself is checked in
    parity_tests/test_birdnet_v2_parity.py and test_birdnet_v3_parity.py.
    """

    def test_full_clip_length(self):
        from bioacoustics_model_zoo.birdnet import resample_like_birdnet

        x = np.random.default_rng(0).standard_normal(3 * 32000).astype(np.float32)
        y = resample_like_birdnet(x, 32000, 48000, (96000, 144000))
        assert y.dtype == np.float32
        assert len(y) == 144000

    def test_partial_clip_rounds_like_upstream(self):
        """The final partial clip length uses Python round(), not ceil like librosa"""
        from bioacoustics_model_zoo.birdnet import resample_like_birdnet

        x = np.zeros(36263, dtype=np.float32)  # last clip of tests/data/birds_10s.wav
        y = resample_like_birdnet(x, 32000, 48000, (96000, 144000))
        assert len(y) == round(36263 / 32000 * 48000) == 54394

    def test_same_rate_is_unchanged(self):
        from bioacoustics_model_zoo.birdnet import resample_like_birdnet

        x = np.arange(10, dtype=np.float32)
        np.testing.assert_array_equal(resample_like_birdnet(x, 32000, 32000, None), x)

    def test_matches_scipy_resample(self):
        from scipy.signal import resample
        from bioacoustics_model_zoo.birdnet import resample_like_birdnet

        x = np.random.default_rng(1).standard_normal(1000).astype(np.float32)
        np.testing.assert_array_equal(
            resample_like_birdnet(x, 22050, 48000, None),
            resample(x, round(1000 / 22050 * 48000)),
        )

    @pytest.mark.parametrize("resample_type", ["scipy", "soxr_hq"])
    @pytest.mark.parametrize("start_time", [0.0, 9.0])  # full clip, partial clip
    def test_clip_loader(self, sample_audio_path, resample_type, start_time):
        """Clips come out at the target rate and, after padding, the full clip length"""
        from opensoundscape.preprocess.preprocessors import AudioPreprocessor
        from opensoundscape.sample import AudioSample
        from bioacoustics_model_zoo.birdnet import BirdNETClipLoader

        preprocessor = AudioPreprocessor(sample_duration=3, sample_rate=48000)
        preprocessor.pipeline["load_audio"] = BirdNETClipLoader(
            resample_type=resample_type
        )
        sample = AudioSample(sample_audio_path, start_time=start_time, duration=3.0)
        out = preprocessor.forward(sample, bypass_augmentations=True)
        assert out.data.sample_rate == 48000
        assert len(out.data.samples) == 144000

    def test_scipy_loader_differs_from_soxr(self, sample_audio_path):
        """The two resample types give different samples for 32 kHz audio"""
        from opensoundscape.preprocess.preprocessors import AudioPreprocessor
        from opensoundscape.sample import AudioSample
        from bioacoustics_model_zoo.birdnet import BirdNETClipLoader

        out = {}
        for resample_type in ("scipy", "soxr_hq"):
            preprocessor = AudioPreprocessor(sample_duration=3, sample_rate=48000)
            preprocessor.pipeline["load_audio"] = BirdNETClipLoader(
                resample_type=resample_type
            )
            sample = AudioSample(sample_audio_path, start_time=0.0, duration=3.0)
            out[resample_type] = preprocessor.forward(
                sample, bypass_augmentations=True
            ).data.samples
        assert not np.allclose(out["scipy"], out["soxr_hq"], atol=1e-6)


@pytest.mark.skipif(SKIP_BIRDNET2, reason="BirdNET dependencies not available")
@pytest.mark.slow
@pytest.mark.parametrize("resample_type", ["scipy", "soxr_hq"])
def test_birdnet2_resample_type_argument(sample_audio_path, resample_type):
    from bioacoustics_model_zoo import BirdNET_V2

    model = BirdNET_V2(resample_type=resample_type)
    loader = model.preprocessor.pipeline["load_audio"]
    assert loader.params["resample_type"] == resample_type
    assert model.predict([sample_audio_path]).shape == (N_CLIPS_10S, 6522)


@pytest.mark.skipif(SKIP_BIRDNET3, reason="BirdNET_V3 dependencies not available")
class TestBirdNET3Format:
    """format="auto" chooses coreml (MPS), torch (CUDA), or openvino / onnx (CPU)"""

    @staticmethod
    def _resolve(monkeypatch, cuda, mps, installed, format="auto"):
        import importlib.util
        from bioacoustics_model_zoo.birdnet import _resolve_birdnet3_format

        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        real = importlib.util.find_spec
        runtimes = {"coremltools", "openvino", "onnxruntime"}

        def find_spec(name, *args):
            if name in runtimes:  # only what the test says is installed
                return object() if name in installed else None
            return real(name, *args)

        monkeypatch.setattr(importlib.util, "find_spec", find_spec)
        return _resolve_birdnet3_format(format)

    def test_auto_mps_is_coreml(self, monkeypatch):
        assert self._resolve(monkeypatch, False, True, {"coremltools"}) == "coreml"

    def test_auto_cuda_is_torch(self, monkeypatch):
        assert self._resolve(monkeypatch, True, False, {"openvino"}) == "torch"

    def test_auto_cpu_is_openvino(self, monkeypatch):
        installed = {"openvino", "onnxruntime"}
        assert self._resolve(monkeypatch, False, False, installed) == "openvino"

    def test_auto_cpu_without_openvino_is_onnx(self, monkeypatch):
        assert self._resolve(monkeypatch, False, False, {"onnxruntime"}) == "onnx"

    def test_auto_falls_back_to_torch_with_warning(self, monkeypatch):
        import importlib.util

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        monkeypatch.setattr(importlib.util, "find_spec", lambda *a: None)
        from bioacoustics_model_zoo.birdnet import _resolve_birdnet3_format

        with pytest.warns(UserWarning, match="none of the faster runtimes"):
            assert _resolve_birdnet3_format("auto") == "torch"

    def test_explicit_format_is_kept(self, monkeypatch):
        assert self._resolve(monkeypatch, True, True, set(), "openvino") == "openvino"

    def test_invalid_format(self):
        from bioacoustics_model_zoo import BirdNET_V3

        with pytest.raises(ValueError, match="format"):
            BirdNET_V3(format="keras")

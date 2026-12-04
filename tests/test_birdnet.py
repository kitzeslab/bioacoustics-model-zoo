"""
Test suite for BirdNET model functionality.
"""

import subprocess
import sys
import textwrap

import pytest
from pathlib import Path
from unittest.mock import patch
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

        model = BirdNET_V3()
        assert model.preprocessor.sample_duration == 3
        assert model.preprocessor.sample_rate == 32000
        assert len(model.classes) == N_FAKE_CLASSES
        assert model.class_df.shape[0] == N_FAKE_CLASSES
        # default class names are scientific names, per docstring
        assert list(model.classes) == list(model.class_df["scientific_name"])

    @pytest.mark.parametrize("col", ["common_name", "ebird_code"])
    def test_class_names_option(self, fake_birdnet3_files, col):
        from bioacoustics_model_zoo import BirdNET_V3

        model = BirdNET_V3(class_names=col)
        assert list(model.classes) == list(model.class_df[col])

    def test_invalid_class_names(self, fake_birdnet3_files):
        from bioacoustics_model_zoo import BirdNET_V3

        with pytest.raises(ValueError):
            BirdNET_V3(class_names="not_a_column")

    def test_predict(self, fake_birdnet3_files, sample_audio_path):
        from bioacoustics_model_zoo import BirdNET_V3

        model = BirdNET_V3()
        preds = model.predict([sample_audio_path])
        assert isinstance(preds, pd.DataFrame)
        assert len(preds) == N_CLIPS_10S
        assert list(preds.columns) == list(model.classes)

    def test_embed(self, fake_birdnet3_files, sample_audio_path):
        from bioacoustics_model_zoo import BirdNET_V3

        model = BirdNET_V3()
        emb = model.embed([sample_audio_path])
        assert isinstance(emb, pd.DataFrame)
        assert emb.shape == (N_CLIPS_10S, N_EMBED)

    def test_batch_forward_targets(self, fake_birdnet3_files, sample_audio_path):
        from bioacoustics_model_zoo import BirdNET_V3
        from opensoundscape import Audio
        from opensoundscape.sample import AudioSample

        model = BirdNET_V3()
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
            BirdNET_V3().generate_cams(samples=[])


@pytest.mark.skipif(SKIP_BIRDNET3, reason="BirdNET_V3 dependencies not available")
class TestBirdNET3:
    """Integration tests with the real BirdNET V3 checkpoint (downloaded from HF)."""

    @pytest.fixture(scope="class")
    def model(self):
        from bioacoustics_model_zoo import BirdNET_V3

        try:
            return BirdNET_V3()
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

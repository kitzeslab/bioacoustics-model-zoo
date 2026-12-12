"""Tests for BirdCODE

Most tests replace the Hugging Face checkpoint with a tiny network built from the
upstream `FrameDetector` class, so they run in milliseconds without a download
while still exercising upstream's windowing, sigmoid and pooling code. The real
model (about 1.1 GB) is loaded and run once, in `TestBirdCODERealModel`, which is
marked slow.

Numerical agreement with the upstream implementation is checked separately in
parity_tests/test_birdcode_parity.py.
"""

import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

try:
    import torch
    import torch.nn as nn
    import sound_event_detection  # noqa: F401
    from sound_event_detection.models import FrameDetector
    from bioacoustics_model_zoo import BirdCODE

    HAS_BIRDCODE_DEPS = True
except ImportError:
    HAS_BIRDCODE_DEPS = False

AUDIO = (
    "tests/data/birds_10s.wav"  # 10.13 s at 32 kHz: two full clips and a partial one
)
LABELS = ["Turdus migratorius", "Cardinalis cardinalis", "Not a bird"]
FRAME_RATE = 7.6
FRAMES_PER_CLIP = 38  # 5 s * 7.6 frames/s

requires_birdcode = pytest.mark.skipif(
    not HAS_BIRDCODE_DEPS, reason="BirdCODE dependencies not available"
)


if HAS_BIRDCODE_DEPS:

    class TinyEncoder(nn.Module):
        """Stand-in for BirdCODE's encoder with the `AudioEncoder` interface:
        5 s windows at 32 kHz in, 38 frames of 8-dim embeddings out"""

        sample_rate = 32000
        window_duration = 5.0
        output_frame_rate = FRAME_RATE
        output_dim = 8

        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.proj = nn.Linear(2, self.output_dim)

        def forward(self, x):
            hop = x.shape[1] // FRAMES_PER_CLIP
            frames = x[:, : FRAMES_PER_CLIP * hop].reshape(
                x.shape[0], FRAMES_PER_CLIP, hop
            )
            features = torch.stack([frames.abs().mean(-1), frames.std(-1)], dim=-1)
            return self.proj(features * 10)

        def encode(self, x, mask):
            return types.SimpleNamespace(embeddings=self.forward(x))


def tiny_detector():
    detector = FrameDetector(TinyEncoder(), list(LABELS)).eval()
    nn.init.zeros_(detector.classifier.bias)  # scores spread around 0.5, not 0.01
    return detector


@pytest.fixture
def mock_hub():
    """Patch the Hugging Face download to return a tiny FrameDetector

    yields the mock of `hf_snapshot_cached`, which BirdCODE calls to find the files
    """
    with (
        patch(
            "bioacoustics_model_zoo.birdcode.hf_snapshot_cached",
            return_value="/fake/snapshot",
        ) as mock,
        patch(
            "sound_event_detection.models.FrameDetector.from_checkpoint_dir",
            side_effect=lambda *args, **kwargs: tiny_detector(),
        ),
    ):
        yield mock


@pytest.fixture
def model(mock_hub):
    return BirdCODE(device="cpu")


@pytest.fixture
def audio_48k(tmp_path):
    import librosa
    import soundfile as sf

    y, sr = sf.read(AUDIO, dtype="float32")
    path = tmp_path / "birds_48k.wav"
    sf.write(path, librosa.resample(y, orig_sr=sr, target_sr=48000), 48000)
    return str(path)


@requires_birdcode
class TestBirdCODEInit:
    def test_attributes(self, model, mock_hub):
        # default: the pinned revision, not whatever is latest on the Hub
        mock_hub.assert_called_once_with(
            "EarthSpeciesProject/sed-birdcode",
            revision="fd16e12a98360db51b4b6e9c23e29309a804661d",
        )
        assert list(model.classes) == LABELS
        assert model.sample_duration == 5.0
        assert model.preprocessor.sample_rate == 32000
        assert model.frame_rate == FRAME_RATE
        assert model._frames_per_window == FRAMES_PER_CLIP
        assert model.embedding_dim == TinyEncoder.output_dim
        assert model.classifier is model.network.classifier
        assert model.network.embedding_layer is model.network.encoder

    def test_version_is_passed_as_revision(self, mock_hub):
        BirdCODE(version="abc123", device="cpu")
        mock_hub.assert_called_once_with(
            "EarthSpeciesProject/sed-birdcode", revision="abc123"
        )

    def test_resamples_with_kaiser_best(self, model):
        assert (
            model.preprocessor.pipeline.load_audio.params["resample_type"]
            == "kaiser_best"
        )

    def test_missing_resampy_raises(self, mock_hub):
        with patch.dict(sys.modules, {"resampy": None}):
            with pytest.raises(ImportError, match="resampy"):
                BirdCODE(device="cpu")

    @pytest.mark.parametrize(
        "class_names, expected",
        [
            ("scientific", LABELS),
            ("common", ["American Robin", "Northern Cardinal", None]),
            ("alpha", ["AMRO", "NOCA", None]),
            ("ebird", ["amerob", "norcar", None]),
        ],
    )
    def test_class_names(self, mock_hub, class_names, expected):
        assert list(BirdCODE(device="cpu", class_names=class_names).classes) == expected

    def test_invalid_class_names_raises(self, mock_hub):
        with pytest.raises(ValueError, match="class_names"):
            BirdCODE(device="cpu", class_names="latin")


@requires_birdcode
class TestBirdCODEDevice:
    """MPS gives wrong results (earthspecies/sound-event-detection#3)"""

    @pytest.mark.parametrize("device", ["mps", "mps:0", "torch.device('mps')"])
    def test_explicit_mps_is_rejected_before_download(self, mock_hub, device):
        if device.startswith("torch"):
            device = torch.device("mps")
        with pytest.raises(ValueError, match="MPS"):
            BirdCODE(device=device)
        mock_hub.assert_not_called()

    def test_default_device_falls_back_from_mps_to_cpu(self, mock_hub):
        with patch(
            "opensoundscape.ml.cnn._gpu_if_available", return_value=torch.device("mps")
        ):
            model = BirdCODE()
        assert model.device == torch.device("cpu")
        assert all(p.device.type == "cpu" for p in model.network.parameters())

    def test_default_device_keeps_cuda(self, mock_hub):
        with patch(
            "opensoundscape.ml.cnn._gpu_if_available",
            return_value=torch.device("cuda:0"),
        ):
            model = BirdCODE()
        assert model.device == torch.device("cuda:0")

    def test_explicit_cpu(self, model):
        assert model.device == torch.device("cpu")


@requires_birdcode
class TestBirdCODEInference:
    def test_predict(self, model):
        scores = model.predict([AUDIO], progress_bar=False)
        assert isinstance(scores, pd.DataFrame)
        assert list(scores.columns) == LABELS
        # the trailing partial clip is kept (zero-padded)
        assert list(scores.index.get_level_values("start_time")) == [0.0, 5.0, 10.0]
        assert list(scores.index.get_level_values("end_time")) == [5.0, 10.0, 15.0]
        assert ((scores.values > 0) & (scores.values < 1)).all()

    def test_predict_frames(self, model):
        frames = model.predict_frames([AUDIO])
        assert frames.shape == (3 * FRAMES_PER_CLIP, len(LABELS))
        assert list(frames.columns) == LABELS
        starts = frames.index.get_level_values("start_time").to_numpy()
        ends = frames.index.get_level_values("end_time").to_numpy()
        expected = np.concatenate(
            [
                clip_start + np.arange(FRAMES_PER_CLIP) / FRAME_RATE
                for clip_start in (0, 5, 10)
            ]
        )
        np.testing.assert_allclose(starts, expected)
        np.testing.assert_allclose(ends - starts, 1 / FRAME_RATE)
        assert (frames.index.get_level_values("file") == AUDIO).all()

        array = model.predict_frames([AUDIO], return_df=False)
        np.testing.assert_array_equal(array, frames.values)

    def test_clip_scores_pool_frame_scores(self, model):
        """predict() pools each clip's frames with tempered pooling, t=1:
        sum(p^2) / sum(p)"""
        scores = model.predict([AUDIO], progress_bar=False).values
        frames = model.predict_frames([AUDIO], return_df=False)
        p = frames.reshape(3, FRAMES_PER_CLIP, len(LABELS))
        expected = (p**2).sum(axis=1) / (p.sum(axis=1) + 1e-7)
        np.testing.assert_allclose(scores, expected, atol=1e-6)

    def test_batch_size_does_not_change_results(self, model):
        one = model.predict([AUDIO], progress_bar=False, batch_size=1)
        two = model.predict([AUDIO], progress_bar=False, batch_size=2)
        np.testing.assert_allclose(one.values, two.values, atol=1e-6)

        frames_one = model.predict_frames([AUDIO], batch_size=1, return_df=False)
        frames_two = model.predict_frames([AUDIO], batch_size=2, return_df=False)
        np.testing.assert_allclose(frames_one, frames_two, atol=1e-6)

    def test_embed(self, model):
        emb = model.embed([AUDIO], progress_bar=False)
        assert isinstance(emb, pd.DataFrame)
        assert emb.shape == (3, model.embedding_dim)

        frame_emb = model.embed([AUDIO], progress_bar=False, avgpool=False)
        assert np.shape(frame_emb) == (3, FRAMES_PER_CLIP, model.embedding_dim)
        np.testing.assert_allclose(np.mean(frame_emb, axis=1), emb.values, atol=1e-6)

    def test_resampling_uses_kaiser_best(self, model, audio_48k):
        import librosa.core.audio

        # OpenSoundscape resamples inside librosa.load, which calls this function
        with patch(
            "librosa.core.audio.resample", wraps=librosa.core.audio.resample
        ) as resample:
            scores = model.predict([audio_48k], progress_bar=False)
        assert resample.call_count == len(scores)
        assert {c.kwargs["res_type"] for c in resample.call_args_list} == {
            "kaiser_best"
        }

    def test_generate_cams_not_implemented(self, model):
        with pytest.raises(NotImplementedError):
            model.generate_cams([AUDIO])


@requires_birdcode
@pytest.mark.slow
class TestBirdCODERealModel:
    """Loads and runs the real checkpoint once; each test checks the cached outputs"""

    @pytest.fixture(scope="class")
    def real(self):
        if not Path(AUDIO).exists():
            pytest.skip("test audio not available")
        model = BirdCODE(device="cpu")
        return {
            "model": model,
            "scores": model.predict([AUDIO], progress_bar=False),
            "frames": model.predict_frames([AUDIO]),
            "embeddings": model.embed([AUDIO], progress_bar=False),
        }

    def test_classes(self, real):
        classes = real["model"].classes
        assert len(classes) > 9000
        assert len(set(classes)) == len(classes)
        assert real["model"].frame_rate == FRAME_RATE

    def test_scores(self, real):
        scores = real["scores"]
        assert scores.shape == (3, len(real["model"].classes))
        assert np.isfinite(scores.values).all()
        assert ((scores.values >= 0) & (scores.values <= 1)).all()
        # the recording has bird song: some class scores well above the floor
        assert scores.values.max() > 0.3

    def test_frames(self, real):
        frames = real["frames"]
        assert frames.shape == (3 * FRAMES_PER_CLIP, len(real["model"].classes))
        assert np.isfinite(frames.values).all()

    def test_embeddings(self, real):
        emb = real["embeddings"]
        assert emb.shape == (3, real["model"].embedding_dim)
        assert np.isfinite(emb.values).all()


@pytest.mark.skipif(HAS_BIRDCODE_DEPS, reason="BirdCODE dependencies are available")
def test_birdcode_missing_dependencies():
    from bioacoustics_model_zoo import BirdCODE

    with pytest.raises(ImportError, match="sound-event-detection"):
        BirdCODE()

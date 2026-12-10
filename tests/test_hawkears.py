import pytest
import sys
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd

# Skip all HawkEars tests if dependencies are not available
try:
    import timm
    import torchaudio
    import torch
    import opensoundscape
    from bioacoustics_model_zoo.bmz_hawkears.bmz_hawkears import (
        HawkEars,
        HawkEars_Embedding,
        HawkEars_Low_Band,
    )

    HAS_HAWKEARS_DEPS = True
except ImportError:
    HAS_HAWKEARS_DEPS = False

SKIP_HAWKEARS = not HAS_HAWKEARS_DEPS


@pytest.fixture
def temp_cache_dir():
    """Create a temporary cache directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_checkpoint_data():
    """Mock checkpoint data for HawkEars."""
    return {
        "hyper_parameters": {
            "model_name": "hgnet_tiny",
            "train_class_names": ["Class1", "Class2", "Class3"],
            "train_class_codes": ["C1", "C2", "C3"],
        },
        "state_dict": {},
    }


@pytest.fixture
def model():
    if not HAS_HAWKEARS_DEPS:
        pytest.skip("HawkEars dependencies not available")
    return HawkEars()


@pytest.fixture
def low_band_model():
    if not HAS_HAWKEARS_DEPS:
        pytest.skip("HawkEars dependencies not available")
    return HawkEars_Low_Band()


@pytest.fixture
def embedding_model():
    if not HAS_HAWKEARS_DEPS:
        pytest.skip("HawkEars dependencies not available")
    return HawkEars_Embedding()


@pytest.fixture
def train_df():
    df = pd.DataFrame(
        {
            "file": ["tests/data/birds_10s.wav"] * 3,
            "start_time": [0, 3, 6],
            "end_time": [3, 6, 9],
            "Black-and-white Warbler": [1, 0, 1],
        }
    ).set_index(["file", "start_time", "end_time"])

    return df


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears_init(model):
    """Test that HawkEars initializes correctly."""
    assert hasattr(model, "classes")
    assert hasattr(model, "preprocessor")
    assert hasattr(model, "network")
    assert len(model.classes) > 0


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears_init_no_weights():
    """Test HawkEars initialization without downloading weights."""
    # This test needs to be updated since checkpoint_url parameter doesn't exist
    pass


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
@pytest.mark.skipif(
    not Path("tests/data/birds_10s.wav").exists(),
    reason="Test audio file not available",
)
def test_hawkears_predict(model):
    """Test HawkEars prediction method."""
    predictions = model.predict(["tests/data/birds_10s.wav"], batch_size=2)
    assert isinstance(predictions, pd.DataFrame)
    assert len(predictions) > 0


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
@pytest.mark.skipif(
    not Path("tests/data/birds_10s.wav").exists(),
    reason="Test audio file not available",
)
def test_hawkears_low_band_predict(low_band_model):
    """Test HawkEars prediction method."""
    predictions = low_band_model.predict(["tests/data/birds_10s.wav"], batch_size=2)
    assert isinstance(predictions, pd.DataFrame)
    assert len(predictions) > 0


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
@pytest.mark.skipif(
    not Path("tests/data/birds_10s.wav").exists(),
    reason="Test audio file not available",
)
def test_hawkears_embedding_predict(embedding_model):
    """Test HawkEars prediction method."""
    predictions = embedding_model.predict(["tests/data/birds_10s.wav"], batch_size=2)
    assert isinstance(predictions, pd.DataFrame)
    assert len(predictions) > 0


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
@pytest.mark.skipif(
    not Path("tests/data/birds_10s.wav").exists(),
    reason="Test audio file not available",
)
def test_hawkears_embed(model):
    """Test HawkEars embedding method."""
    embeddings = model.embed(["tests/data/birds_10s.wav"])
    assert isinstance(embeddings, pd.DataFrame)
    assert len(embeddings) > 0


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears_train(model, train_df, tmp_path):
    """Test HawkEars training method."""
    model.change_classes(train_df.columns)
    model.freeze_feature_extractor()
    model.train(
        train_df,
        steps=2,
        batch_size=2,
        save_path=tmp_path,
        invalid_samples_log=tmp_path / "invalid_training_samples.log",
        progress_bar=False,
    )


@pytest.mark.skipif(HAS_HAWKEARS_DEPS, reason="Dependencies are available")
def test_hawkears_missing_dependencies():
    """Test that HawkEars raises appropriate error when dependencies are missing."""
    from bioacoustics_model_zoo import HawkEars

    with pytest.raises(ImportError) as exc_info:
        HawkEars()

    assert "requires" in str(exc_info.value).lower()


# --- upstream HawkEars1 inference settings and score calibration (no downloads)

if HAS_HAWKEARS_DEPS:
    from bioacoustics_model_zoo.bmz_hawkears.bmz_hawkears import (
        HawkEarsEnsemble,
        HawkEarsSpec,
        calibrated_logits,
        hawkears1_inference_settings,
    )
    from bioacoustics_model_zoo.utils import Ensemble


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
@pytest.mark.parametrize(
    "version, mel_power, platt, score_exponent, low_band_window, low_band_activation",
    [
        ("0.1.0", 0.85, None, 0.6, 2048, "softmax"),
        ("1.0.3", 0.85, None, 0.6, 2048, "softmax"),
        ("1.0.4", 0.85, (1.3, 2.2), 1.0, 2048, "softmax"),
        ("1.0.6", 0.85, (1.3, 2.2), 1.0, 8192, "softmax"),
        ("1.0.7", 0.75, (1.7, 1.9), 1.0, 8192, "softmax"),
        ("1.0.7B", 0.75, (1.7, 1.9), 1.0, 8192, "softmax"),
        ("1.0.8", 0.7, (1.1, 1.7), 1.0, 4096, "sigmoid"),
        ("1.0.9", 0.7, (1.1, 1.7), 1.0, 4096, "sigmoid"),
    ],
)
def test_hawkears1_inference_settings(
    version, mel_power, platt, score_exponent, low_band_window, low_band_activation
):
    s = hawkears1_inference_settings(version)
    assert s["mel_power"] == mel_power
    assert s["platt"] == platt
    assert s["score_exponent"] == score_exponent
    assert s["low_band"]["win_length"] == low_band_window
    assert s["low_band_activation"] == low_band_activation


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears1_inference_settings_unknown_versions():
    with pytest.warns(UserWarning, match="newer"):
        assert hawkears1_inference_settings("1.1.0")["mel_power"] == 0.7
    with pytest.raises(ValueError):
        hawkears1_inference_settings("0.0.9")
    with pytest.raises(ValueError):
        hawkears1_inference_settings("latest")


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
@pytest.mark.parametrize(
    "activation, platt, exponent",
    [("sigmoid", (1.1, 1.7), 1.0), ("sigmoid", None, 0.6), ("softmax", None, 1.0)],
)
def test_calibrated_logits_match_upstream_formula(activation, platt, exponent):
    torch.manual_seed(0)
    logits = [torch.randn(4, 6, dtype=torch.float64) * 5 for _ in range(3)]
    if activation == "softmax":
        logits = logits[:1]
        expected = torch.softmax(logits[0], dim=-1)
    else:
        z = [platt[0] * x + platt[1] if platt else x for x in logits]
        expected = torch.stack([torch.sigmoid(x) for x in z]).mean(0) ** exponent
    out = calibrated_logits(logits, activation, platt, exponent)
    torch.testing.assert_close(torch.sigmoid(out), expected, atol=1e-12, rtol=0)


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_calibrated_logits_keep_order_when_saturated():
    """Scores that round to 0 or 1 as probabilities stay finite and ordered"""
    logits = [torch.tensor([[-200.0, -60.0, 0.0, 60.0, 200.0]])]
    for exponent in (1.0, 0.6):
        out = calibrated_logits(logits, "sigmoid", (1.1, 1.7), exponent)
        assert torch.isfinite(out).all()
        assert (out[0, 1:] >= out[0, :-1]).all()


class _TinyHeadNet(torch.nn.Module if HAS_HAWKEARS_DEPS else object):
    """Stand-in for a HawkEars network: classifier at .head.fc"""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.head = torch.nn.Module()
        self.head.fc = torch.nn.Linear(4, 3)

    def forward(self, x):
        return self.head.fc(x.flatten(1))


def _tiny_head_net(seed):
    return _TinyHeadNet(seed)


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears_ensemble_output_and_state_dict():
    nets = [_tiny_head_net(i) for i in range(2)]
    x = torch.randn(5, 1, 2, 2)
    ens = HawkEarsEnsemble(nets, platt=(1.1, 1.7))
    with torch.no_grad():
        expected = torch.stack([torch.sigmoid(1.1 * n(x) + 1.7) for n in nets]).mean(0)
        torch.testing.assert_close(torch.sigmoid(ens(x)), expected)

        # same state dict keys as the plain Ensemble, so saved weights still load
        assert set(ens.state_dict()) == set(Ensemble(nets).state_dict())

        ens.calibrate = False
        torch.testing.assert_close(ens(x), torch.stack([n(x) for n in nets]).mean(0))


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_recreate_clf_turns_off_calibration():
    from types import SimpleNamespace

    stub = SimpleNamespace(
        is_lowband_model=False,
        is_embedding_model=False,
        network=HawkEarsEnsemble(
            [_tiny_head_net(0), _tiny_head_net(1)], platt=(1.1, 1.7)
        ),
        classes=["a", "b"],
        device=torch.device("cpu"),
    )
    HawkEars.recreate_clf(stub)
    assert stub.network.calibrate is False
    assert all(m.head.fc.out_features == 2 for m in stub.network.models)


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
@pytest.mark.parametrize("version", ["1.0.5", "1.0.7", "1.0.8"])
def test_hawkears_spec_low_band_shape(version):
    from opensoundscape import Audio
    from opensoundscape.sample import AudioSample

    settings = hawkears1_inference_settings(version)
    spec = HawkEarsSpec(low_band=True, low_band_settings=settings["low_band"])
    assert spec.linear_transform.win_length == settings["low_band"]["win_length"]
    rng = np.random.default_rng(0)
    sample = AudioSample(source=None)
    sample.data = Audio(rng.normal(size=3 * 37120).astype(np.float32), 37120)
    spec(sample)
    assert sample.data.shape == (1, 64, 384)
    assert float(sample.data.max()) == pytest.approx(1.0)


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears_spec_mel_power():
    assert HawkEarsSpec().mel_transform.spectrogram.power == 1.0  # cfg.audio.power
    assert HawkEarsSpec(mel_power=0.7).mel_transform.spectrogram.power == 0.7


def test_list_hawkears_checkpoints_known_tags():
    """checkpoint URLs come from the table of release tags, without the GitHub API"""
    from bioacoustics_model_zoo.bmz_hawkears.utils import list_hawkears_checkpoints

    stem = "https://github.com/jhuus/HawkEars1/raw/refs/tags/1.0.8/data"
    assert list_hawkears_checkpoints("1.0.8") == [
        f"{stem}/ckpt/{name}.ckpt"
        for name in ["gernet1", "gernet2", "hgnet1", "hgnet2", "vovnet1", "vovnet2"]
    ]
    assert list_hawkears_checkpoints("1.0.8", lowband=True) == [f"{stem}/low_band.ckpt"]
    assert list_hawkears_checkpoints("1.0.8", embedding=True) == [
        f"{stem}/ckpt-search/effnet1.ckpt"
    ]
    assert len(list_hawkears_checkpoints("1.0.6")) == 6


def test_list_hawkears_checkpoints_unknown_tag():
    from bioacoustics_model_zoo.bmz_hawkears.utils import list_hawkears_checkpoints

    with pytest.raises(ValueError, match="Unknown HawkEars1 release tag"):
        list_hawkears_checkpoints("1.0.10")


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears_spec_to_dict_round_trip():
    """HawkEarsSpec saves plain values and rebuilds its transforms from them"""
    import json
    from bioacoustics_model_zoo.bmz_hawkears import hawkears_base_config

    cfg = hawkears_base_config.BaseConfig()
    cfg.audio = hawkears_base_config.Audio()
    cfg.audio.max_audio_freq = 12000
    settings = hawkears1_inference_settings("1.0.6")
    spec = HawkEarsSpec(
        cfg=cfg,
        low_band=True,
        mel_power=0.85,
        low_band_settings=settings["low_band"],
    )
    spec.bypass = True
    spec.set(extra=3)

    d = spec.to_dict()
    json.dumps(d)  # plain values only
    restored = HawkEarsSpec.from_dict(d)
    assert restored.low_band and restored.bypass
    assert restored.mel_power == 0.85
    assert restored.mel_transform.spectrogram.power == 0.85
    assert restored.low_band_settings == settings["low_band"]
    assert restored.linear_transform.win_length == settings["low_band"]["win_length"]
    assert restored.cfg.audio.max_audio_freq == 12000
    assert restored.params["extra"] == 3
    # the default config is not changed
    assert hawkears_base_config.BaseConfig().audio.max_audio_freq == 13000


def _network_output(model, height=192):
    model.network.to("cpu").eval()
    x = torch.rand(2, 1, height, 384, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        return model.network(x)


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears_save_load_keeps_version_calibration_and_preprocessor(tmp_path):
    model = HawkEars(version="1.0.6")
    model.preprocessor.pipeline["load_audio"].set(resample_type="scipy")
    path = tmp_path / "model.pt"
    model.save(path)

    loaded = HawkEars.load(path)
    assert loaded.version == "1.0.6"
    assert loaded.classes == model.classes
    assert loaded.network.calibrate  # classes unchanged: upstream's scores
    assert loaded.preprocessor.pipeline["load_audio"].params["resample_type"] == "scipy"
    assert loaded.preprocessor.pipeline["to_spec"].mel_power == 0.85
    torch.testing.assert_close(_network_output(loaded), _network_output(model))


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears_save_load_new_classes(tmp_path):
    model = HawkEars()
    model.change_classes(["a", "b"])
    path = tmp_path / "model.pt"
    model.save(path)

    loaded = HawkEars.load(path)
    assert loaded.classes == ["a", "b"]
    assert not loaded.network.calibrate
    torch.testing.assert_close(_network_output(loaded), _network_output(model))


@pytest.mark.skipif(SKIP_HAWKEARS, reason="HawkEars dependencies not available")
def test_hawkears_save_load_low_band(tmp_path):
    model = HawkEars_Low_Band(version="1.0.7")
    path = tmp_path / "model.pt"
    model.save(path)

    loaded = HawkEars.load(path)  # builds the saved class
    assert isinstance(loaded, HawkEars_Low_Band)
    assert loaded.version == "1.0.7"
    torch.testing.assert_close(
        _network_output(loaded, height=64), _network_output(model, height=64)
    )

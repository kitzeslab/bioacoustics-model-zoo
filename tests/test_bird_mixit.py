"""Tests for the PyTorch bird MixIT separation model (BirdMixIT)."""

import numpy as np
import pytest
import torch

try:
    import safetensors
    from bioacoustics_model_zoo.bird_mixit import BirdMixIT, BirdMixITNetwork

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="safetensors not installed")

SR = 22050


@pytest.fixture
def random_model(monkeypatch):
    """BirdMixIT with randomly initialized weights (no download)"""
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda *args, **kwargs: "unused"
    )
    monkeypatch.setattr(
        "safetensors.torch.load_file",
        lambda path: BirdMixITNetwork(num_sources=4).state_dict(),
    )
    torch.manual_seed(0)
    return BirdMixIT(num_sources=4, device="cpu")


@pytest.mark.parametrize("num_samples", [SR, SR + 7, 22, 5])
def test_network_shape_and_mixture_consistency(num_samples):
    """Output has input length (incl. non-multiples of the hop) and sources sum to input"""
    torch.manual_seed(0)
    net = BirdMixITNetwork(num_sources=4).eval()
    x = torch.randn(2, num_samples) * 0.1
    with torch.no_grad():
        y = net(x)
    assert y.shape == (2, 4, num_samples)
    torch.testing.assert_close(y.sum(dim=1), x, atol=1e-5, rtol=0)


def test_network_rejects_bad_shapes():
    net = BirdMixITNetwork(num_sources=4)
    with pytest.raises(ValueError):
        net(torch.zeros(1, 1, 100))
    with pytest.raises(ValueError):
        net(torch.zeros(1, 0))


def test_eight_source_network_shape():
    net = BirdMixITNetwork(num_sources=8).eval()
    with torch.no_grad():
        assert net(torch.zeros(SR)).shape == (1, 8, SR)


def test_invalid_num_sources():
    with pytest.raises(ValueError):
        BirdMixIT(num_sources=3)


def test_separate_waveform_shapes(random_model):
    x = np.random.default_rng(0).normal(size=SR).astype(np.float32) * 0.1
    assert random_model.separate_waveform(x).shape == (4, SR)
    assert random_model.separate_waveform(np.stack([x, x])).shape == (2, 4, SR)
    with pytest.raises(ValueError):
        random_model.separate_waveform(x[None, None])


def test_separate_audio_resamples(random_model):
    from opensoundscape import Audio

    a = Audio(np.random.default_rng(0).normal(size=32000) * 0.1, sample_rate=32000)
    sources = random_model.separate_audio(a)
    assert len(sources) == 4
    assert all(s.sample_rate == SR for s in sources)
    assert all(len(s.samples) == SR for s in sources)


def test_load_separate_write(random_model, tmp_path):
    paths = random_model.load_separate_write(
        "tests/data/birds_10s.wav", output_path=tmp_path / "out.wav"
    )
    assert [p.name for p in paths] == [f"out_stem{i}.wav" for i in range(4)]
    assert all(p.exists() for p in paths)


@pytest.mark.slow
@pytest.mark.parametrize("num_sources", [4, 8])
def test_pretrained_weights(num_sources):
    """Downloads the real weights; sources sum to the input and are not trivial copies"""
    from opensoundscape import Audio

    model = BirdMixIT(num_sources=num_sources, device="cpu")
    a = Audio.from_file("tests/data/birds_10s.wav", sample_rate=SR).trim(0, 5)
    out = model.separate_waveform(a.samples)
    assert out.shape == (num_sources, len(a.samples))
    np.testing.assert_allclose(out.sum(axis=0), a.samples, atol=1e-5)
    # a real separation puts different content in different sources
    assert not np.allclose(out[0], out[1], atol=1e-4)

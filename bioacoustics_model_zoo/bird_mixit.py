"""PyTorch bird MixIT sound separation model (ported from TensorFlow)

The network definition (ScaledDense, TimeNorm, TDCNBlock, BirdMixITNetwork) is
copied from the unofficial PyTorch port by matijama:
    https://github.com/matijama/bird-mixit-pytorch (bird_mixit_pytorch/model.py, v1.0.0)
    Licensed under the Apache License, Version 2.0
    (https://www.apache.org/licenses/LICENSE-2.0)
Changes from the original file: the network class was renamed from BirdMixIT to
BirdMixITNetwork, its weight-loading/saving methods were removed, and weight
download is handled by the BirdMixIT wrapper class below. The forward pass is
unchanged.

The weights are a format conversion (values unchanged) of Google's bird MixIT
checkpoints, Copyright Google LLC, released under the Apache License 2.0:
    https://github.com/google-research/sound-separation/tree/master/models/bird_mixit
which is included in the model zoo as the SeparationModel class.
"""

import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from opensoundscape.audio import Audio

from bioacoustics_model_zoo.utils import register_bmz_model, require

# weights: https://huggingface.co/matijama/bird-mixit-pytorch, pinned to a revision
# whose outputs were checked against the TF SeparationModel
# (see parity_tests/test_bird_mixit_parity.py)
HF_REPO_ID = "sammlapp/bird-mixit-pytorch"
HF_REVISION = "acaa64b6373cf2e391568c225e37c8a6c166208f"
WEIGHT_FILES = {
    4: "bird_mixit_4sources.safetensors",
    8: "bird_mixit_8sources.safetensors",
}


# ---------------------------------------------------------------------------
# Network definition: copied from matijama/bird-mixit-pytorch (Apache 2.0); see module docstring
# ---------------------------------------------------------------------------


class ScaledDense(nn.Module):
    """Pointwise linear layer over channels of [B, C, T], times a learned scalar."""

    def __init__(self, in_ch: int, out_ch: int, bias: bool, scale: bool = True):
        super().__init__()
        self.linear = nn.Conv1d(in_ch, out_ch, 1, bias=bias)
        self.scale = nn.Parameter(torch.ones(())) if scale else None

    def forward(self, x):
        y = self.linear(x)
        return y * self.scale if self.scale is not None else y


class TimeNorm(nn.Module):
    """Normalisation over time, per channel, with a scalar gain and bias.

    The applied gain is clipped to [1e-3, 1e3]; the offset is not.
    """

    def __init__(
        self, eps: float = 1e-6, min_gain: float = 1e-3, max_gain: float = 1e3
    ):
        super().__init__()
        self.eps, self.min_gain, self.max_gain = eps, min_gain, max_gain
        self.scale = nn.Parameter(torch.ones(()))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).square().mean(dim=-1, keepdim=True)
        gain = torch.rsqrt(var + self.eps) * self.scale
        return x * gain.clamp(self.min_gain, self.max_gain) + (self.bias - mean * gain)


class TDCNBlock(nn.Module):
    def __init__(self, bottleneck: int, channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.dense1 = ScaledDense(bottleneck, channels, bias=False)
        self.act1 = nn.PReLU(1)
        self.norm1 = TimeNorm()
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            dilation=dilation,
            padding=dilation * (kernel_size - 1) // 2,
            groups=channels,
        )
        self.act2 = nn.PReLU(1)
        self.norm2 = TimeNorm()
        self.dense2 = ScaledDense(channels, bottleneck, bias=False)

    def forward(self, x):
        y = self.norm1(self.act1(self.dense1(x)))
        y = self.norm2(self.act2(self.conv(y)))
        return x + self.dense2(y)


class BirdMixITNetwork(nn.Module):
    """Bird MixIT separation network (TDCN++ masking network with a learned basis).

    forward(waveform) takes mono audio at 22.05 kHz, [T] or [B, T], float32 in [-1, 1], of any
    length, and returns the separated sources [B, num_sources, T]. The sources add up to the input.
    The whole signal is processed at once (the normalisation layers use statistics of the full
    input), so memory grows with its length.

    Architecture:

      waveform [B, T] @ 22.05 kHz
        -> encoder      22-sample frames, hop 11 (end zero-padded), linear to 256 coefficients, ReLU
        -> separator    TDCN++: initial dense, 32 blocks (dilations 1..128, four times), long skip
                        connections between the inputs of blocks 0/8/16/24
        -> masks        dense to num_sources x 256, sigmoid
        -> decoder      masked coefficients -> linear to 22-sample frames -> overlap-add
        -> mixture consistency: the residual (mixture - sum of sources) is shared equally
      separated sources [B, num_sources, T]
    """

    sample_rate = 22050

    def __init__(
        self,
        num_sources: int = 4,
        num_coeffs: int = 256,
        window: int = 22,
        hop: int = 11,
        bottleneck: int = 256,
        channels: int = 512,
        kernel_size: int = 3,
        dilations=(1, 2, 4, 8, 16, 32, 64, 128),
        repeats: int = 4,
        skips=((0, 8), (0, 16), (8, 16), (0, 24), (8, 24), (16, 24)),
    ):
        super().__init__()
        self.num_sources, self.num_coeffs, self.window, self.hop = (
            num_sources,
            num_coeffs,
            window,
            hop,
        )
        self.encoder = nn.Conv1d(1, num_coeffs, window, stride=hop, bias=False)
        self.decoder = nn.ConvTranspose1d(num_coeffs, 1, window, stride=hop, bias=False)
        self.initial_dense = ScaledDense(num_coeffs, bottleneck, bias=True)
        self.blocks = nn.ModuleList(
            TDCNBlock(bottleneck, channels, kernel_size, d)
            for _ in range(repeats)
            for d in dilations
        )
        self.skips = tuple(tuple(s) for s in skips)
        self.skip_dense = nn.ModuleDict(
            {
                f"{src}_to_{dst}": ScaledDense(bottleneck, bottleneck, bias=True)
                for src, dst in self.skips
            }
        )
        self.mask_dense = ScaledDense(
            bottleneck, num_sources * num_coeffs, bias=False, scale=False
        )

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """[B, T] -> non-negative coefficients [B, num_coeffs, frames]."""
        t = waveform.shape[-1]
        frames = 1 + max(0, -(-(t - self.window) // self.hop))
        pad = (frames - 1) * self.hop + self.window - t
        return F.relu(self.encoder(F.pad(waveform, (0, pad))[:, None]))

    def separator(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Coefficients [B, num_coeffs, frames] -> masks [B, num_sources, num_coeffs, frames]."""
        h = self.initial_dense(coeffs)
        block_inputs = []
        for i, block in enumerate(self.blocks):
            for src, dst in self.skips:
                if dst == i:
                    h = h + self.skip_dense[f"{src}_to_{dst}"](block_inputs[src])
            block_inputs.append(h)
            h = block(h)
        return torch.sigmoid(self.mask_dense(h)).unflatten(
            1, (self.num_sources, self.num_coeffs)
        )

    def decode(self, coeffs: torch.Tensor, length: int) -> torch.Tensor:
        """[B, S, num_coeffs, frames] -> waveforms [B, S, length]."""
        b, s = coeffs.shape[:2]
        return self.decoder(coeffs.flatten(0, 1))[:, 0, :length].unflatten(0, (b, s))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform[None]
        if waveform.dim() != 2 or waveform.shape[-1] == 0:
            raise ValueError(
                f"expected mono audio of shape [samples] or [batch, samples] at 22.05 kHz, "
                f"got {tuple(waveform.shape)}."
            )
        coeffs = self.encode(waveform)
        masks = self.separator(coeffs)
        sources = self.decode(masks * coeffs[:, None], waveform.shape[-1])
        # Mixture consistency: distribute what the sources do not explain equally among them.
        residual = waveform[:, None] - sources.sum(dim=1, keepdim=True)
        return sources + residual / self.num_sources


# ---------------------------------------------------------------------------
# Bioacoustics Model Zoo wrapper
# ---------------------------------------------------------------------------


@register_bmz_model
class BirdMixIT:
    """Bird MixIT audio source separation model, in PyTorch

    Separates a mono recording into 4 or 8 sources (e.g. overlapping birds and
    background noise), which can then be listened to or classified separately.
    The separated sources sum to the input.

    This is a PyTorch version of the same model as `bmz.SeparationModel`
    (which runs Google's TensorFlow checkpoints). It needs no TensorFlow and no
    manual checkpoint download: weights are downloaded from the Hugging Face Hub
    on first use and cached. Its outputs match the TensorFlow model to float
    round-off (see parity_tests/test_bird_mixit_parity.py).

    Original model: bird MixIT, Google Research
        https://github.com/google-research/sound-separation (models/bird_mixit)
        Checkpoints Copyright Google LLC, licensed under the Apache License 2.0.

        Tom Denton, Scott Wisdom, John R. Hershey, "Improving Bird
        Classification with Unsupervised Sound Separation", Proc. IEEE
        International Conference on Audio, Speech, and Signal Processing
        (ICASSP), 2022.

        Trained with mixture invariant training (MixIT):
        Scott Wisdom, Efthymios Tzinis, Hakan Erdogan, Ron J. Weiss, Kevin
        Wilson, John R. Hershey, "Unsupervised Sound Separation Using Mixture
        Invariant Training", Advances in Neural Information Processing Systems
        (NeurIPS), 2020.

    PyTorch port: matijama, https://github.com/matijama/bird-mixit-pytorch
        (unofficial; not affiliated with or endorsed by Google). The network
        code is copied from that repository under the Apache License 2.0, and
        the weights are downloaded from
        https://huggingface.co/matijama/bird-mixit-pytorch (a format conversion
        of Google's checkpoints, values unchanged, Apache License 2.0).

    Notes:
        - input audio is resampled to 22050 Hz
        - the model is reported to work best on ~5 second segments
        - each input is processed in one pass (normalisation layers use
          statistics over the whole input), so memory grows linearly with
          length: roughly 0.6 GB per 5 s of audio. Split long recordings into
          clips rather than separating a whole file at once.
        - run in float32: the model is sensitive to reduced precision

    Args:
        num_sources: 4 or 8, the number of output sources [default: 4]
        device: torch device (e.g. "cpu", "cuda:0", "mps"); if None, uses a
            GPU if available, as OpenSoundscape does [default: None]

    Methods:
        separate_waveform: separates a waveform np array [samples] or
            [batch, samples] into sources
        separate_audio: separates an opensoundscape.Audio object into a list
            of Audio objects, one per source
        load_separate_write: loads an audio file, separates it, and writes
            one file per source

    Example:
    ```
    import bioacoustics_model_zoo as bmz
    from opensoundscape import Audio

    model = bmz.BirdMixIT(num_sources=4)

    # separate an opensoundscape Audio object into 4 sources
    a = Audio.from_file('audio.mp3').trim(0, 5)
    separated = model.separate_audio(a)  # list of 4 Audio objects at 22050 Hz

    # or load a file, separate it, and save audio_stem0.wav, audio_stem1.wav, etc
    model.load_separate_write('./audio.wav')
    ```
    """

    sample_rate = 22050

    def __init__(self, num_sources=4, device=None):
        if num_sources not in WEIGHT_FILES:
            raise ValueError(
                f"num_sources must be one of {sorted(WEIGHT_FILES)}, got {num_sources}"
            )
        import huggingface_hub

        load_file = require(
            "safetensors.torch", "pip install safetensors", needed_by="BirdMixIT"
        ).load_file

        weights_path = huggingface_hub.hf_hub_download(
            HF_REPO_ID, WEIGHT_FILES[num_sources], revision=HF_REVISION
        )
        self.num_sources = num_sources
        self.network = BirdMixITNetwork(num_sources=num_sources)
        self.network.load_state_dict(load_file(weights_path))
        self.network.eval()

        if device is None:
            from opensoundscape.ml.cnn import _gpu_if_available

            device = _gpu_if_available()
        self.to(device)

    def to(self, device):
        """Move the network to a torch device; returns self"""
        self.device = torch.device(device)
        self.network.to(self.device)
        return self

    def separate_waveform(self, mixture_waveform):
        """Separates a mono 22050 Hz waveform into sources

        Args:
            mixture_waveform: array-like (numpy array or torch tensor) of shape
                (num_samples,) or (batch, num_samples), sampled at 22050 Hz.
                All items in a batch must have the same length.

        Returns:
            numpy.ndarray of separated sources: shape (num_sources, num_samples)
            for 1-d input, or (batch, num_sources, num_samples) for 2-d input
        """
        x = torch.as_tensor(np.asarray(mixture_waveform), dtype=torch.float32)
        if x.dim() not in (1, 2):
            raise ValueError(
                "mixture_waveform must have shape (num_samples,) or "
                f"(batch, num_samples), got {tuple(x.shape)}"
            )
        with torch.no_grad():
            out = self.network(x.to(self.device)).cpu().numpy()
        return out[0] if x.dim() == 1 else out

    def separate_audio(self, audio):
        """Separate an Audio object into sources

        Args:
            audio: opensoundscape.Audio object (resampled to 22050 Hz if needed)

        Returns:
            list of opensoundscape.Audio objects at 22050 Hz, one per source
        """
        if audio.sample_rate != self.sample_rate:
            audio = audio.resample(self.sample_rate)
        separated = self.separate_waveform(audio.samples)  # [num_sources, num_samples]
        return [Audio(s, sample_rate=self.sample_rate) for s in separated]

    def load_separate_write(self, input_path, output_path=None):
        """Load an audio file, separate it into sources, and write one file per source

        Audio is resampled to 22050 Hz. The whole file is separated in one pass,
        so long files need a lot of memory (see class docstring).

        Args:
            input_path (str): path to input audio file
            output_path (str): path to output files:
                - extension can be any supported by SoundFile ('wav','mp3', etc)
                - source index is appended to filename. Eg: input.wav -> input_stem0.wav
                - if None, output_path = input_path [default: None] (does not overwrite
                  because suffixes are added to each separated audio stem)

        Returns:
            list of paths to the written files
        """
        if output_path is None:
            output_path = input_path
        output_path = Path(output_path)
        audio = Audio.from_file(input_path, sample_rate=self.sample_rate)
        if audio.duration > 60:
            warnings.warn(
                f"Separating {audio.duration:.0f} s of audio in a single pass; this "
                "needs roughly 0.6 GB of memory per 5 s. Consider splitting the file."
            )
        save_paths = []
        for i, source in enumerate(self.separate_audio(audio)):
            save_path = output_path.with_stem(output_path.stem + f"_stem{i}")
            source.save(save_path)
            save_paths.append(save_path)
        return save_paths

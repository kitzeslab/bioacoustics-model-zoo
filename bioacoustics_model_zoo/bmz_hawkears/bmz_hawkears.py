import inspect
import re
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

try:
    import cv2
except Exception as e:
    cv2 = None

import torchaudio
import torch

from opensoundscape.preprocess.preprocessors import AudioAugmentationPreprocessor
from opensoundscape.preprocess.actions import BaseAction
import opensoundscape
from opensoundscape import CNN
from opensoundscape.ml.cnn import register_model_cls, MODEL_CLS_DICT
from opensoundscape.preprocess.actions import register_action_cls
from opensoundscape.preprocess.preprocessors import PREPROCESSOR_CLS_DICT
from opensoundscape.preprocess import io as opso_io

from bioacoustics_model_zoo.bmz_hawkears import hawkears_base_config
from bioacoustics_model_zoo.bmz_hawkears.utils import list_hawkears_checkpoints
import torch
from bioacoustics_model_zoo.utils import (
    download_cached_file,
    register_bmz_model,
    Ensemble,
    require,
)

# Low-band (Ruffed and Spruce Grouse) spectrogram settings. Upstream changed how it
# makes these spectrograms twice, each time with a retrained low_band.ckpt:
# - "cv2_area": crop the linear spectrogram to the band by bin index, then resize
#   the frequency axis with cv2 INTER_AREA (to `spec_height + drop_bottom_rows`
#   rows, then drop that many bottom rows)
# - "bilinear": keep bins whose frequency is in the band, then resize frequency
#   and time with bilinear interpolation
_LOW_BAND_2048 = dict(
    win_length=2048, min_freq=0, max_freq=200, resize="cv2_area", drop_bottom_rows=0
)
_LOW_BAND_8192 = dict(
    win_length=8192, min_freq=0, max_freq=200, resize="cv2_area", drop_bottom_rows=6
)
_LOW_BAND_4096 = dict(
    win_length=4096, min_freq=30, max_freq=200, resize="bilinear", drop_bottom_rows=0
)

# Inference settings that changed between HawkEars1 release tags, from each tag's
# core/base_config.py, core/audio.py, model/main_model.py, analyze.py and
# species_handlers.py. Each entry applies from its tag until the next entry.
# - mel_power: power of the mel spectrogram at inference (upstream `--power`,
#   default cfg.infer.audio_exponent; upstream trains with power 1.0)
# - platt: (coefficient, intercept) applied to each network's logits before the
#   sigmoid, or None for a plain sigmoid
# - score_exponent: upstream raises the ensemble's average score to this power
# - low_band: low-band spectrogram settings (see above)
# - low_band_activation: how upstream turns low-band logits into scores
#   ("softmax", or "sigmoid" with the same Platt scaling as the main ensemble)
# Tags 1.0.7B, 1.0.9 and 1.0.9B do not change any of these.
_HAWKEARS1_INFERENCE_SETTINGS = [
    (
        (0, 1, 0),
        dict(
            mel_power=0.85,
            platt=None,
            score_exponent=0.6,
            low_band=_LOW_BAND_2048,
            low_band_activation="softmax",
        ),
    ),
    (
        (1, 0, 4),
        dict(
            mel_power=0.85,
            platt=(1.3, 2.2),
            score_exponent=1.0,
            low_band=_LOW_BAND_2048,
            low_band_activation="softmax",
        ),
    ),
    (
        (1, 0, 6),
        dict(
            mel_power=0.85,
            platt=(1.3, 2.2),
            score_exponent=1.0,
            low_band=_LOW_BAND_8192,
            low_band_activation="softmax",
        ),
    ),
    (
        (1, 0, 7),
        dict(
            mel_power=0.75,
            platt=(1.7, 1.9),
            score_exponent=1.0,
            low_band=_LOW_BAND_8192,
            low_band_activation="softmax",
        ),
    ),
    (
        (1, 0, 8),
        dict(
            mel_power=0.7,
            platt=(1.1, 1.7),
            score_exponent=1.0,
            low_band=_LOW_BAND_4096,
            low_band_activation="sigmoid",
        ),
    ),
]
_LATEST_CHECKED_HAWKEARS1_TAG = (1, 0, 9)


def hawkears1_inference_settings(version):
    """Inference settings upstream HawkEars1 used at a release tag

    Args:
        version: HawkEars1 release tag, e.g. "1.0.8" (a trailing letter, as in
            "1.0.7B", is ignored)

    Returns:
        dict with keys mel_power, platt, score_exponent, low_band and
        low_band_activation; see `_HAWKEARS1_INFERENCE_SETTINGS`
    """
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", str(version))
    if match is None:
        raise ValueError(f"cannot parse HawkEars version {version!r}")
    tag = tuple(int(x) for x in match.groups())
    if tag < _HAWKEARS1_INFERENCE_SETTINGS[0][0]:
        raise ValueError(f"HawkEars version {version} is not supported")
    if tag > _LATEST_CHECKED_HAWKEARS1_TAG:
        warnings.warn(
            f"HawkEars version {version} is newer than the versions whose inference "
            "settings were checked; using the settings of version 1.0.8"
        )
    settings = [s for first, s in _HAWKEARS1_INFERENCE_SETTINGS if tag >= first][-1]
    return dict(settings)


def _cfg_to_dict(cfg):
    """the audio settings of a HawkEars config, as a dict of plain values"""
    values = {}
    for key in dir(cfg.audio):
        if key.startswith("_"):
            continue
        value = getattr(cfg.audio, key)
        if isinstance(value, (bool, int, float, str)):
            values[key] = value
    return {"audio": values}


def _cfg_from_dict(cfg_dict):
    """a HawkEars config with the audio settings saved by `_cfg_to_dict`"""
    cfg = hawkears_base_config.BaseConfig()
    # BaseConfig.audio is a class attribute shared by every BaseConfig:
    # give this config its own Audio before changing it
    cfg.audio = hawkears_base_config.Audio()
    for key, value in cfg_dict["audio"].items():
        setattr(cfg.audio, key, value)
    return cfg


def _log1mexp(x):
    """log(1 - exp(x)) for x <= 0, accurate for x near 0 and for x very negative"""
    return torch.where(
        x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x))
    )


def calibrated_logits(outputs, activation="sigmoid", platt=None, score_exponent=1.0):
    """Logit of the score upstream HawkEars1 computes from networks' raw outputs

    Upstream turns each network's logits into scores (a Platt-scaled sigmoid, a
    plain sigmoid, or a softmax), averages the scores over the networks, and
    may raise the average to a power. This returns the logit of that score, so
    that a sigmoid of the result gives upstream's score. It works in log space,
    so scores very close to 0 or 1 keep their order.

    Args:
        outputs: list of logit tensors, one per network, each (batch, classes)
        activation: "sigmoid" or "softmax"
        platt: (coefficient, intercept) applied to logits before the sigmoid,
            or None
        score_exponent: power applied to the average score

    Returns:
        tensor (batch, classes)
    """
    stacked = torch.stack(list(outputs))
    if activation == "softmax":
        log_p = torch.log_softmax(stacked, dim=-1)
        log_q = _log1mexp(log_p.clamp(max=0))
    elif activation == "sigmoid":
        if platt is not None:
            stacked = platt[0] * stacked + platt[1]
        log_p = torch.nn.functional.logsigmoid(stacked)
        log_q = torch.nn.functional.logsigmoid(-stacked)
    else:
        raise ValueError(f"activation must be 'sigmoid' or 'softmax', got {activation}")

    log_n = np.log(len(stacked))
    log_p_mean = torch.logsumexp(log_p, dim=0) - log_n
    log_q_mean = torch.logsumexp(log_q, dim=0) - log_n
    if score_exponent != 1.0:
        log_p_mean = score_exponent * log_p_mean
        log_q_mean = _log1mexp(log_p_mean.clamp(max=0))
    return (log_p_mean - log_q_mean).clamp(-100, 100)


class HawkEarsEnsemble(Ensemble):
    """Ensemble whose output is the logit of upstream HawkEars1's ensemble score

    With `calibrate=True`, the output is `calibrated_logits(...)` of the
    networks' logits, so a sigmoid of it gives the score upstream HawkEars1
    computes (before its heuristics and filters). With `calibrate=False`, the
    output is the mean of the networks' logits, which suits classifier heads
    trained in BMZ.

    Adds no parameters or buffers, so the state dict has the same keys as `Ensemble`.
    """

    def __init__(self, models, platt=None, score_exponent=1.0, calibrate=True):
        super().__init__(models)
        self.platt = platt
        self.score_exponent = score_exponent
        self.calibrate = calibrate

    def forward(self, x):
        outputs = [model(x) for model in self.models]
        if not self.calibrate:
            return torch.mean(torch.stack(outputs), dim=0)
        return calibrated_logits(outputs, "sigmoid", self.platt, self.score_exponent)


class _CalibrateOutput:
    """Forward hook that turns one network's logits into the logit of upstream's score"""

    def __init__(self, activation, platt=None):
        self.activation = activation
        self.platt = platt

    def __call__(self, module, inputs, output):
        return calibrated_logits([output], self.activation, self.platt)


@register_action_cls
class HawkEarsSpec(BaseAction):
    """hawkears preprocessing of audio signal to normalized spectrogram

    uses settings from config file's BaseConfig class

    Args:
        cfg: if None, loads BaseConfig from hawkears_base_config module
            - can be a config object from hawkears repo
        low_band: if True, creates low frequency spectrograms for a specialized model
            otherwise creates typical spectrograms for bird classification
        device: torch device (or string name) to use for spectrogram creation
            - eg, 'mps', 'cuda:0', 'cpu'
            - as of April 2024, torchaudio supports cuda but not mps for making spectrograms
            - default 'cpu' is safest best but slowest
        mel_power: power of the mel spectrogram. None uses cfg.audio.power.
            Upstream HawkEars1 trains with 1.0 but predicts with a lower value
            that depends on the version; see `hawkears1_inference_settings`.
        low_band_settings: dict of low-band spectrogram settings (win_length,
            min_freq, max_freq, resize, drop_bottom_rows); None uses those of
            HawkEars1 1.0.8. See `hawkears1_inference_settings`.

    based on core/audio.py in https://github.com/jhuus/HawkEars1
    """

    def __init__(
        self,
        cfg=None,
        low_band=False,
        device="cpu",
        mel_power=None,
        low_band_settings=None,
    ):
        super(HawkEarsSpec, self).__init__()
        self.low_band = low_band

        # use custom config if provided, otherwise default
        if cfg is None:
            cfg = hawkears_base_config.BaseConfig()
        self.cfg = cfg
        if mel_power is None:
            mel_power = cfg.audio.power
        self.mel_power = mel_power
        if low_band_settings is None:
            low_band_settings = _LOW_BAND_4096
        self.low_band_settings = dict(low_band_settings)

        # set device (mps/cuda/cpu) to use for spectrogram creation
        self.device = torch.device(device)

        fft_hop = int(
            cfg.audio.segment_len * cfg.audio.sampling_rate / cfg.audio.spec_width
        )

        # upstream uses the linear spectrogram only for the low band
        self.linear_transform = torchaudio.transforms.Spectrogram(
            n_fft=2 * self.low_band_settings["win_length"],
            win_length=self.low_band_settings["win_length"],
            hop_length=fft_hop,
            power=1,
        )
        self.linear_transform.to(self.device)

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.cfg.audio.sampling_rate,
            n_fft=2 * self.cfg.audio.win_length,
            win_length=self.cfg.audio.win_length,
            hop_length=fft_hop,
            f_min=self.cfg.audio.min_audio_freq,
            f_max=self.cfg.audio.max_audio_freq,
            n_mels=self.cfg.audio.spec_height,
            power=mel_power,
        )
        self.mel_transform.to(self.device)

    def to_dict(self, ignore_attributes=()):
        """export to a dictionary of plain values; re-load with `.from_dict()`

        Stores the arguments to __init__ rather than the torchaudio transforms,
        which `from_dict` rebuilds.
        """
        return {
            "class": opso_io.build_name(type(self)),
            "params": self.params.to_dict(),
            "is_augmentation": self.is_augmentation,
            "bypass": self.bypass,
            "init_kwargs": {
                "cfg": _cfg_to_dict(self.cfg),
                "low_band": self.low_band,
                "device": str(self.device),
                "mel_power": self.mel_power,
                "low_band_settings": dict(self.low_band_settings),
            },
        }

    @classmethod
    def from_dict(cls, dict):
        """initialize from a dictionary created by `.to_dict()`"""
        if "init_kwargs" not in dict:
            # saved by an earlier version, with every attribute
            return super().from_dict(dict)
        kwargs = dict["init_kwargs"].copy()
        kwargs["cfg"] = _cfg_from_dict(kwargs["cfg"])
        instance = cls(**kwargs)
        instance.params = pd.Series(dict["params"], dtype="object")
        instance.is_augmentation = dict["is_augmentation"]
        instance.bypass = dict["bypass"]
        return instance

    def _normalize(self, spec):
        """normalize values to have max=1"""
        max = spec.max()
        if max > 0:
            spec = spec / max
        return spec.clip(0, 1)

    def _get_raw_spectrogram(self, signal, low_band=False):
        """mel spectrogram, or linear spectrogram of the low band"""
        signal = signal.reshape((1, signal.shape[0]))
        tensor = torch.from_numpy(signal).to(self.device)
        if not low_band:
            return self.mel_transform(tensor).cpu().numpy()[0]

        settings = self.low_band_settings
        sampling_rate = self.cfg.audio.sampling_rate
        spec_height = self.cfg.audio.low_band_spec_height
        spec = self.linear_transform(tensor)  # (1, frequencies, frames)
        if settings["resize"] == "bilinear":
            freqs = torch.fft.rfftfreq(
                2 * settings["win_length"], d=1 / sampling_rate
            ).to(spec.device)
            mask = (freqs >= settings["min_freq"]) & (freqs <= settings["max_freq"])
            spec = spec[:, mask, :].unsqueeze(1)
            spec = torch.nn.functional.interpolate(
                spec,
                size=(spec_height, self.cfg.audio.spec_width),
                mode="bilinear",
                align_corners=False,
            )
            return spec.squeeze(1).cpu().numpy()[0]
        elif settings["resize"] == "cv2_area":
            spec = spec.cpu().numpy()[0]
            high_clip_idx = int(
                2 * spec.shape[0] * settings["max_freq"] / sampling_rate
            )
            low_clip_idx = int(2 * spec.shape[0] * settings["min_freq"] / sampling_rate)
            spec = spec[:high_clip_idx, low_clip_idx:]
            drop = settings["drop_bottom_rows"]
            spec = cv2.resize(
                spec,
                dsize=(spec.shape[1], spec_height + drop),
                interpolation=cv2.INTER_AREA,
            )
            return spec[drop:, :]
        else:
            raise ValueError(f"unknown low-band resize method {settings['resize']}")

    def __call__(self, sample):
        """creates spectrogram, normalizes, casts to torch.tensor"""
        # sample.data will be Audio object. Replace sample.data with torch.tensor of spectrogram.
        spec = self._get_raw_spectrogram(sample.data.samples, low_band=self.low_band)

        # normalize
        spec = self._normalize(spec)

        # reshape if needed (https://github.com/jhuus/HawkEars1/blob/f924114ebe6e6f220df74f9fb136f6194f7ac0e8/core/audio.py#L150C17-L153C17)
        spec = spec[: self.cfg.audio.spec_height, : self.cfg.audio.spec_width]
        if spec.shape[1] < self.cfg.audio.spec_width:
            spec = np.pad(
                spec,
                ((0, 0), (0, self.cfg.audio.spec_width - spec.shape[1])),
                "constant",
                constant_values=0,
            )

        # update the AudioSample's .data in-place
        sample.data = torch.tensor(spec).unsqueeze(0)


def _save_hawkears(model, path, init_kwargs, save_hooks, pickle, error):
    """save a HawkEars1 model; the dictionary also stores HawkEars' init arguments

    The dictionary has the keys of opensoundscape's CNN.save(), plus
    "hawkears_init_kwargs" (arguments to rebuild the model with its original
    checkpoints and settings) and "calibrate" (the ensemble's calibration flag).
    """
    if pickle:
        return CNN.save(model, path, save_hooks=save_hooks, pickle=True, error=error)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "weights": model.network.state_dict(),
            "class": opso_io.build_name(model),
            "opensoundscape_version": opensoundscape.__version__,
            "architecture": type(model).__name__,
            "classes": list(model.classes),
            "sample_duration": model.sample_duration,
            "sample_rate": model.sample_rate,
            "single_target": model.single_target,
            "preprocessor_dict": model.preprocessor.to_dict(),
            "preprocessor_cls": opso_io.build_name(type(model.preprocessor)),
            "hawkears_init_kwargs": init_kwargs,
            "calibrate": getattr(model.network, "calibrate", None),
        },
        path,
    )


def _load_hawkears(cls, path, device, unpickle, **init_kwargs):
    """load a HawkEars1 model saved with `_save_hawkears` (or an earlier .save())

    Args:
        cls: the class whose .load() was called
        path, device, unpickle: see HawkEars.load()
        init_kwargs: passed to the class's __init__, overriding saved arguments
    """
    loaded_content = torch.load(path, map_location="cpu", weights_only=not unpickle)

    opso_version = (
        loaded_content.pop("opensoundscape_version")
        if isinstance(loaded_content, dict)
        else loaded_content.opensoundscape_version
    )
    if opso_version != opensoundscape.__version__:
        warnings.warn(
            f"Model was saved with OpenSoundscape version {opso_version}, "
            f"but you are currently using version {opensoundscape.__version__}. "
            "This might not be an issue but you should confirm that the model behaves as expected."
        )

    if not isinstance(loaded_content, dict):
        model = loaded_content  # entire pickled object, not dictionary
        if device is not None:
            model.device = device
        return model

    # build the saved class (e.g. HawkEars_Low_Band, even from HawkEars.load())
    model_cls = MODEL_CLS_DICT.get(loaded_content.get("class"), cls)
    if not issubclass(model_cls, cls) and not issubclass(cls, model_cls):
        raise TypeError(
            f"{path} holds a {loaded_content.get('class')} model; "
            f"load it with that class's .load() instead of {cls.__name__}.load()"
        )

    saved_kwargs = loaded_content.get("hawkears_init_kwargs")
    legacy_file = saved_kwargs is None
    if legacy_file:
        warnings.warn(
            "This file was saved by an earlier version of bioacoustics_model_zoo, "
            "which did not record the HawkEars version or settings. Loading it with "
            "the default arguments and the default preprocessor; pass e.g. "
            "version='1.0.7' to .load() if the model was created with other arguments."
        )
        saved_kwargs = {}
    kwargs = dict(saved_kwargs)
    if "cfg" in kwargs:
        kwargs["cfg"] = _cfg_from_dict(kwargs["cfg"])
    kwargs.update(init_kwargs)
    # subclasses such as HawkEars_Low_Band fix some arguments of HawkEars
    accepted = inspect.signature(model_cls.__init__).parameters
    kwargs = {k: v for k, v in kwargs.items() if k in accepted}

    # initializing with random weights is not supported, so build the model from
    # its original checkpoints (this provides the correct architectures)
    model = model_cls(**kwargs)

    # only replace the classifier heads if the classes changed: replacing them
    # also turns off upstream's score calibration
    if list(loaded_content["classes"]) != list(model.classes):
        model.change_classes(loaded_content["classes"])
    if loaded_content.get("calibrate") is not None:
        model.network.calibrate = loaded_content["calibrate"]

    model.network.load_state_dict(loaded_content["weights"])

    # restore the saved preprocessor, including any changes made to it. Files
    # saved by earlier versions hold a HawkEarsSpec without the version's
    # inference settings, so they keep the preprocessor built by __init__
    if not legacy_file:
        preprocessor_cls = PREPROCESSOR_CLS_DICT[loaded_content["preprocessor_cls"]]
        model.preprocessor = preprocessor_cls.from_dict(
            loaded_content["preprocessor_dict"]
        )

    if device is not None:
        model.device = device
    model.network.to(model.device)
    return model


@register_bmz_model
@register_model_cls
class HawkEars(CNN):
    """HawkEars Canadian bird classification CNN v1.0. See also HawkEars2 v2.x models.

    Hawkears[1] was developed by Jan Huus and is actively maintained on the
    [GitHub repository](https://github.com/jhuus/HawkEars1)

    [1] Huus, Jan, et al. 2024 "Hawkears: A Regional, High-Performance Avian
    Acoustic Classifier." SSRN.

    Note that the HawkEars github repo implements various heuristics and filters
    when predicting class presence, while this implementation simply returns the
    ensembled model outputs.

    Scores match upstream HawkEars1's ensemble scores (before its heuristics,
    filters and location/date processing) for the chosen version:
    - spectrograms use the mel power upstream uses at inference (0.7 for 1.0.8),
      not the power 1.0 it trains with. BMZ uses the inference value for
      training too, so fine-tuning differs slightly from upstream's training.
    - upstream turns each network's logits into a score with a Platt-scaled
      sigmoid (a plain sigmoid, with the average raised to 0.6, before 1.0.4)
      and averages the scores. The network's output is the logit of that
      average, so `predict(..., activation_layer="sigmoid")` returns
      upstream's scores. After `change_classes()` the output is the mean of the
      networks' logits instead.
    - the low-band model's output is likewise the logit of upstream's
      low-band score (Platt-scaled sigmoid for 1.0.8, softmax before). Upstream
      raises the drumming score to a power in some versions; that is a
      heuristic and is not applied.
    The settings per version are in `hawkears1_inference_settings`.

    Note that embed() currently uses embeddings from self.network.model_0. We
    separately provide the
    HawkEars_Embedding model, which is a different architecture that according
    to the package maintainer is preferred for embedding and similarity search
    tasks.

    Args:
        config: use None for default, or pass a valid object created with the
            HawkEars repo
        force_reload: (bool) default False skips checkpoint downloads if local path already
            exists; True downloads and over-writes existing checkpoint files if ckpt_stem is URL
        load_lowband_model: (bool, optional) default False. if True loads a specialized model for
            detecting low frequency signals such as Ruffed Grouse drumming _instead_ of the
            standard model
        load_embedding_model: bool, optional default False. if True, loads a different model
            architecture that is preferred for embedding and similarity search tasks
        version: default '1.0.8', supports versions 1.0.0-1.0.9
            - corresponds to release tags in the HawkEars github repo
            - newer versions use the 1.0.8 inference settings, with a warning
        cache_dir: optional, directory to cache downloaded files
            - typically leave as None to use the default model caching directory
        verbose: optional, bool default False, if True prints information about downloading and
            loading model checkpoints
    Returns:
        model object with methods for generating predictions and embeddings, and trainig


    Example:
    ``` import bioacoustics_model_zoo as bmz
    m=bmz.HawkEars()
    m.predict(['test.wav'],batch_size=64) # returns dataframe of per-class scores
    m.embed(['test.wav']) # returns dataframe of embeddings
    ```
    """

    def __init__(
        self,
        cfg=None,
        force_reload=False,
        version="1.0.8",
        load_lowband_model=False,
        load_embedding_model=False,
        cache_dir=None,
        verbose=False,
    ):
        require("timm", "pip install timm", needed_by="HawkEars")
        require("cv2", "pip install opencv-python", needed_by="HawkEars")

        self.is_lowband_model = load_lowband_model
        self.is_embedding_model = load_embedding_model
        if self.is_lowband_model:
            assert (
                not load_embedding_model
            ), "load_lowband_model and load_embedding_model cannot both be True"
            self.name = "hawkears_low_band"
        elif self.is_embedding_model:
            self.name = "hawkears_embedding"
        else:
            self.name = "hawkears"

        self.version = version
        self.inference_settings = hawkears1_inference_settings(version)
        """inference settings of the upstream release; see hawkears1_inference_settings"""
        settings = self.inference_settings

        # use custom config if provided, otherwise default
        if cfg is None:
            cfg = hawkears_base_config.BaseConfig()
        self.cfg = cfg

        # load appropriate checkpoints based on whether we want to
        # creat the lowband model, embedding model, or typical bird species ensemble
        ensemble_checkpoints = list_hawkears_checkpoints(
            self.version,
            lowband=self.is_lowband_model,
            embedding=self.is_embedding_model,
        )
        all_models = []
        class_codes = None
        classes = None

        for ckpt_path in ensemble_checkpoints:
            # download model if URL, otherwise find it at local path:
            if str(ckpt_path).startswith("http"):
                # will skip download if file exists; to force re-download, delete existing checkpoints
                if verbose:
                    print("Downloading model from URL...")
                filename = Path(ckpt_path).name
                model_path = download_cached_file(
                    ckpt_path,
                    filename=filename,
                    model_name=self.name,
                    model_version=self.version,
                    cache_dir=cache_dir,
                    redownload_existing=force_reload,
                )
            else:
                assert Path(ckpt_path).exists(), f"Checkpoint not found at {ckpt_path}"
                model_path = ckpt_path
            model_path = str(Path(model_path).resolve())  # get absolute path as string
            assert Path(model_path).exists(), f"Model path {model_path} does not exist"
            if verbose:
                print(f"Loading model from local checkpoint {model_path}...")
            mdict = torch.load(model_path, map_location=torch.device("cpu"))

            # create architecture and load saved weights
            model_name = mdict["hyper_parameters"]["model_name"]
            m_classes = mdict["hyper_parameters"]["train_class_names"]
            m_class_codes = mdict["hyper_parameters"]["train_class_codes"]

            if class_codes is None:
                class_codes = m_class_codes
            if classes is None:
                classes = m_classes

            # architecture_constructors requires timm, so import it only when used
            from bioacoustics_model_zoo.bmz_hawkears.architecture_constructors import (
                create_model,
            )

            model = create_model(model_name, num_classes=len(classes))

            # remove 'base_model' prefix from state dict keys to match our architecture
            state_dict = {
                k.replace("base_model.", ""): v for k, v in mdict["state_dict"].items()
            }
            # load checkpoint weights into torch module
            model.load_state_dict(state_dict)

            # add this model to the list of models to use as an ensemble
            all_models.append(model)

        # the main classifier is an ensemble that outputs the logit of upstream's
        # average score; the low-band and embedding models are single networks
        self._calibration_hook = None
        if self.is_lowband_model or self.is_embedding_model:
            assert (
                len(all_models) == 1
            ), f"expected one checkpoint, found {len(all_models)}"
            arch = all_models[0]
            if self.is_lowband_model:
                # upstream's embedding model produces no scores, so only the
                # low-band model is calibrated
                self._calibration_hook = arch.register_forward_hook(
                    _CalibrateOutput(settings["low_band_activation"], settings["platt"])
                )
        else:
            arch = HawkEarsEnsemble(
                all_models,
                platt=settings["platt"],
                score_exponent=settings["score_exponent"],
            )

        # select default layers for embedding/cam/classifier replacement
        # TODO: likely to break when ensemble changes
        if self.is_embedding_model:
            arch.cam_layer = "bn2"
            arch.embedding_layer = "global_pool"
            arch.classifier_layer = "classifier"
        elif self.is_lowband_model:
            arch.cam_layer = "global_pool"
            # dla doesn't flatten dimensions until classification!
            arch.embedding_layer = None
            arch.classifier_layer = "flatten"
        else:  # typical ensemble
            arch.cam_layer = "model_0.final_conv"  # default layer for activation maps
            # default layer for embeddings
            arch.embedding_layer = "model_0.head.global_pool"
            # layer accessed w/ `self.classifier`
            arch.classifier_layer = "model_0.head.fc"

        # initialize the CNN object with this architecture and class list
        # use 3s duration and expected sample shape for HawkEars
        # we copy the HawkEars spectroram creation implementation for consistency
        super().__init__(
            arch,
            classes=classes,
            sample_duration=cfg.audio.segment_len,
            sample_rate=cfg.audio.sampling_rate,
            preprocessor_cls=AudioAugmentationPreprocessor,
        )
        self.class_codes = class_codes
        """4-letter alpha codes (or similar for non-birds) corresponding to self.classes"""

        # note: can specify pre.pipeline.to_spec.device = 'cuda' to use cuda for spectrogram creation
        # but mps does not support spectrogram creation as of April 2024
        self.preprocessor.insert_action(
            action_index="to_spec",
            action=HawkEarsSpec(
                cfg=cfg,
                low_band=load_lowband_model,
                mel_power=settings["mel_power"],
                low_band_settings=settings["low_band"],
            ),
        )

        # set the classifier learning rate to be higher than the feature extractor
        # Note: I have not experimented to find optimal learning rates or relative learning rates
        self.optimizer_params["classifier_lr"] = 0.01
        self.optimizer_params["kwargs"]["lr"] = 0.001

    def freeze_feature_extractor(self):
        # the hgmodels all have .fc as the final classification layer
        # so we can freeze all except each model's .fc
        if self.is_lowband_model:
            return self.freeze_layers_except([self.network.fc])
        elif self.is_embedding_model:
            return self.freeze_layers_except(self.network.classifier)
        else:  # ensemble of models with .head.fc layers
            return self.freeze_layers_except([m.head.fc for m in self.network.models])

    def save(self, path, save_hooks=False, pickle=False, error="raise"):
        """save the model to a file; re-load with `HawkEars.load(path)`

        Args: see opensoundscape.CNN.save()

        With pickle=False (recommended), saves a dictionary with the weights, the
        classes, the preprocessor (including changes to it), the HawkEars version
        and model type, and whether the ensemble's scores are calibrated.
        Loading it downloads (or reuses cached) original checkpoints to build the
        architecture, then loads the saved weights.
        """
        init_kwargs = {
            "version": self.version,
            "load_lowband_model": self.is_lowband_model,
            "load_embedding_model": self.is_embedding_model,
            "cfg": _cfg_to_dict(self.cfg),
        }
        _save_hawkears(self, path, init_kwargs, save_hooks, pickle, error)

    @classmethod
    def load(cls, path, device=None, unpickle=True, **kwargs):
        """reload object after saving to file with .save()

        Args:
            path: path to file saved using .save()
            device: device to load the model onto, e.g. "cpu" or "cuda:0"
                [default: None] keeps the device chosen by __init__
            unpickle: if True, passes `weights_only=False` to torch.load().
                Needed for files saved with pickle=True, and for dictionaries
                saved before the HawkEars preprocessor saved plain values.
                Only load files you trust with unpickle=True. [default: True]
            **kwargs: passed to __init__, overriding the saved arguments, e.g.
                cache_dir, force_reload, verbose; or version, for a file saved
                before the version was saved

        Returns:
            new HawkEars instance (of the class that was saved, e.g.
            HawkEars_Low_Band)

        Note: Note that if you used pickle=True when saving, the model object
        might not load properly across different versions of OpenSoundscape.
        """
        return _load_hawkears(cls, path, device, unpickle, **kwargs)

    def recreate_clf(self):
        # use appropriate output dimensions (`len(self.classes)`) for each sub-model's fc layer
        if self.is_lowband_model:
            raise NotImplementedError(
                """try manually adapting the classifier of the lowband DLA model, it is a conv2d 
                (see https://github.com/jhuus/HawkEars/blob/f924114ebe6e6f220df74f9fb136f6194f7ac0e8/model/main_model.py#L159)"""
            )
        elif self.is_embedding_model:
            self.network.classifier = torch.nn.Linear(
                self.network.classifier.in_features, len(self.classes)
            )
        else:  # ensembole of models with .head.fc layers
            for submodel in self.network.models:
                # initializes new FC layer with random weights
                submodel.head.fc = torch.nn.Linear(
                    submodel.head.fc.in_features, len(self.classes)
                )
            # upstream's score calibration does not apply to new heads
            self.network.calibrate = False
        self.network.to(self.device)

    @property
    def classifier_params(self):
        """return list of parameters for the classification layers from all ensembled models"""

        if self.is_lowband_model:
            raise NotImplementedError(
                """Note that this model has an unusual classifier head: conv2D then pooling"""
            )
        elif self.is_embedding_model:
            return self.network.classifier.parameters()
        else:  # ensembole of models with .head.fc layers
            clf_params = []
            for submodel in self.network.models:
                clf_params.extend(submodel.head.fc.parameters())
            return clf_params

    def change_classes(self, new_classes):
        """modify the classification heads of all ensembled models to match new class list

        Args:
            new_classes: list of class names to use for classification
        Effects:
            - updates self.classes and torch metrics to match new classes
            - changes output layer sizes to match len(classes)
            - initializes fc layers of each ensembled sub-model with random weights
            - self.class_codes is set to None, as original HawkEars alpha codes no
                longer match self.classes
        """
        self.classes = new_classes
        self.class_codes = None  # alpha codes no longer known
        self._init_torch_metrics()
        self.recreate_clf()


@register_bmz_model
@register_model_cls
class HawkEars_Low_Band(HawkEars):
    """version of HawkEars model specifically designed for Ruffed Grouse and Spruce Grouse"""

    def __init__(
        self,
        cfg=None,
        force_reload=False,
        version="1.0.8",
        cache_dir=None,
        verbose=False,
    ):
        super().__init__(
            cfg=cfg,
            force_reload=force_reload,
            load_lowband_model=True,
            version=version,
            cache_dir=cache_dir,
            verbose=verbose,
        )


@register_bmz_model
@register_model_cls
class HawkEars_Embedding(HawkEars):
    """version of HawkEars model specifically designed for embedding tasks"""

    def __init__(
        self,
        cfg=None,
        force_reload=False,
        version="1.0.8",
        cache_dir=None,
        verbose=False,
    ):
        super().__init__(
            cfg=cfg,
            force_reload=force_reload,
            load_embedding_model=True,
            version=version,
            cache_dir=cache_dir,
            verbose=verbose,
        )


@register_bmz_model
@register_model_cls
class HawkEars_v010(CNN):
    """HawkEars Canadian bird classification CNN v0.1.0

    Hawkears[1] was developed by Jan Huus and is actively maintained on the
    [GitHub repository](https://github.com/jhuus/HawkEars1)

    [1] Huus, Jan, et al. 2024 "Hawkears: A Regional, High-Performance Avian
    Acoustic Classifier." SSRN.

    Note that the HawkEars github repo implements various heuristics and filters
    when predicting class presence, while this implementation simply returns the
    ensembled model outputs.

    As in `HawkEars`, spectrograms use upstream's inference mel power (0.85 for
    0.1.0) and the output is the logit of upstream's ensemble score (the
    average of the networks' sigmoid scores, raised to 0.6), so
    `predict(..., activation_layer="sigmoid")` returns upstream's scores.

    Note that embed() currently uses embeddings from self.network.model_4, the
    largest of the ensembled inference models. By contrast, in the HawkEars
    GitHub repo, embedding currently uses instead an entirely different model
    with an efficientnet architecture, so results will differ from here.

    Args:
        config: use None for default, or pass a valid object created with the
            HawkEars repo
        ckpt_stem: path or URL containing checkpoint files for all ensembled models
            (pass a local path if you have already downloaded the checkpoints; use the
            default to download v0.1.0 checkpoints from GitHub)
        force_reload: (bool) default False skips checkpoint downloads if local path already
            exists; True downloads and over-writes existing checkpoint files if ckpt_stem is URL
        version: only v0.1.0 is currently supported - updated versions coming soon
        cache_dir: optional, directory to cache downloaded files
            - typically leave as None to use the default model caching directory

    Returns:
        model object with methods for generating predictions and embeddings, and trainig


    Example:
    ``` import bioacoustics_model_zoo as bmz
    m=bmz.HawkEars()
    m.predict(['test.wav'],batch_size=64) # returns dataframe of per-class scores
    m.embed(['test.wav']) # returns dataframe of embeddings
    ```
    """

    def __init__(
        self,
        cfg=None,
        ckpt_stem=None,
        force_reload=False,
        cache_dir=None,
    ):
        require("timm", "pip install timm", needed_by="HawkEars_v010")
        require("cv2", "pip install opencv-python", needed_by="HawkEars_v010")

        self.version = "0.1.0"
        self.inference_settings = hawkears1_inference_settings(self.version)
        """inference settings of the upstream release; see hawkears1_inference_settings"""
        self.name = "hawkears_v010"
        # use custom config if provided, otherwise default
        if cfg is None:
            cfg = hawkears_base_config.BaseConfig()
        self.cfg = cfg

        if ckpt_stem is None:
            ckpt_stem = (
                "https://github.com/jhuus/HawkEars1/raw/refs/tags/0.1.0/data/ckpt"
            )
        elif not str(ckpt_stem).startswith("http"):
            ckpt_stem = Path(ckpt_stem).resolve()  # local path: convert to full path

        # HawkEars v0.1.0 uses 5 HGNETs in an ensemble
        all_checkpoints = [f"{ckpt_stem}/hgnet{i}.ckpt" for i in range(1, 6)]
        all_models = []
        class_codes = None
        classes = None

        for ckpt_path in all_checkpoints:
            # download model if URL, otherwise find it at local path:
            if str(ckpt_path).startswith("http"):
                # will skip download if file exists; to force re-download, delete existing checkpoints
                print("Downloading model from URL...")
                filename = Path(ckpt_path).name
                model_path = download_cached_file(
                    ckpt_path,
                    filename=filename,
                    model_name=self.name,
                    model_version=self.version,
                    cache_dir=cache_dir,
                    redownload_existing=force_reload,
                )
            else:
                assert Path(ckpt_path).exists(), f"Checkpoint not found at {ckpt_path}"
                model_path = ckpt_path
            model_path = str(Path(model_path).resolve())  # get absolute path as string
            assert Path(model_path).exists(), f"Model path {model_path} does not exist"
            print(f"Loading model from local checkpoint {model_path}...")
            mdict = torch.load(model_path, map_location=torch.device("cpu"))

            model_name = mdict["hyper_parameters"]["model_name"]

            m_classes = mdict["hyper_parameters"]["train_class_names"]
            m_class_codes = mdict["hyper_parameters"]["train_class_codes"]

            if class_codes is None:
                class_codes = m_class_codes
            if classes is None:
                classes = m_classes

            # Note: if a new tag has an ensemble of models uses a different
            # architecture, we will need to change the model constructor logic
            hgshape = model_name.split("_")[-1]
            from bioacoustics_model_zoo.bmz_hawkears.architecture_constructors import (
                get_hgnet,
            )

            model = get_hgnet(hgshape, num_classes=len(classes))
            # remove 'base_model' prefix from state dict keys to match our architecture
            state_dict = {
                k.replace("base_model.", ""): v for k, v in mdict["state_dict"].items()
            }
            # load checkpoint weights into torch module
            model.load_state_dict(state_dict)

            all_models.append(model)

        # ensemble that outputs the logit of upstream's average score
        arch = HawkEarsEnsemble(
            all_models,
            platt=self.inference_settings["platt"],
            score_exponent=self.inference_settings["score_exponent"],
        )

        # TODO: think about what to set here, just picked the largest model for now
        arch.cam_layer = "model_4.stages.3"  # default layer for activation maps
        arch.embedding_layer = "model_4.head.flatten"  # default layer for embeddings
        arch.classifier_layer = "model_4.head.fc"  # layer accessed w/ `self.classifier`

        # initialize the CNN object with this architecture and class list
        # use 3s duration and expected sample shape for HawkEars
        super().__init__(
            arch,
            classes=classes,
            sample_duration=cfg.audio.segment_len,
            sample_rate=cfg.audio.sampling_rate,
            preprocessor_cls=AudioAugmentationPreprocessor,
        )
        self.class_codes = class_codes
        """4-letter alpha codes (or similar for non-birds) corresponding to self.classes"""

        # note: can specify pre.pipeline.to_spec.device = 'cuda' to use cuda for spectrogram creation
        # but mps does not support spectrogram creation as of April 2024
        self.preprocessor.insert_action(
            action_index="to_spec",
            action=HawkEarsSpec(
                cfg=cfg,
                low_band=False,
                mel_power=self.inference_settings["mel_power"],
            ),
        )

        # set the classifier learning rate to be higher than the feature extractor
        # Note: I have not experimented to find optimal learning rates or relative learning rates
        self.optimizer_params["classifier_lr"] = 0.01
        self.optimizer_params["kwargs"]["lr"] = 0.001

    def freeze_feature_extractor(self):
        # the hgmodels all have .fc as the final classification layer
        # so we can freeze all except each model's .fc
        return self.freeze_layers_except([m.head.fc for m in self.network.models])

    def save(self, path, save_hooks=False, pickle=False, error="raise"):
        """save the model to a file; re-load with `HawkEars_v010.load(path)`

        Args: see opensoundscape.CNN.save()

        With pickle=False (recommended), saves a dictionary with the weights, the
        classes, the preprocessor (including changes to it) and whether the
        ensemble's scores are calibrated.
        """
        init_kwargs = {"cfg": _cfg_to_dict(self.cfg)}
        _save_hawkears(self, path, init_kwargs, save_hooks, pickle, error)

    @classmethod
    def load(cls, path, ckpt_stem=None, device=None, unpickle=True, **kwargs):
        """reload object after saving to file with .save()

        Args:
            path: path to file saved using .save()
            ckpt_stem: path or URL containing checkpoint files for all ensembled models
                (pass a local path if you have already downloaded the checkpoints; if None,
                downloads them from GitHub or uses cached copies)
            device: device to load the model onto, e.g. "cpu" or "cuda:0"
                [default: None] keeps the device chosen by __init__
            unpickle: if True, passes `weights_only=False` to torch.load().
                Needed for files saved with pickle=True, and for dictionaries
                saved before the HawkEars preprocessor saved plain values.
                Only load files you trust with unpickle=True. [default: True]
            **kwargs: passed to __init__, e.g. cache_dir, force_reload

        Returns:
            new HawkEars_v010 instance

        Note: Note that if you used pickle=True when saving, the model object
        might not load properly across different versions of OpenSoundscape.
        """
        return _load_hawkears(
            cls, path, device, unpickle, ckpt_stem=ckpt_stem, **kwargs
        )

    @property
    def ensemble_list(self):  # TODO: could this just be self.network.models instead?
        return [
            self.network.model_0,
            self.network.model_1,
            self.network.model_2,
            self.network.model_3,
            self.network.model_4,
        ]

    def recreate_clf(self):
        # use appropriate output dimensions (`len(self.classes)`) for each sub-model's fc layer
        for submodel in self.ensemble_list:
            # initializes new FC layer with random weights
            submodel.head.fc = torch.nn.Linear(2048, len(self.classes))
        # upstream's score calibration does not apply to new heads
        self.network.calibrate = False
        self.network.to(self.device)

    @property
    def classifier_params(self):
        """return list of parameters for the classification layers from all ensembled models"""
        clf_params = []
        for submodel in self.ensemble_list:
            clf_params.extend(submodel.head.fc.parameters())
        return clf_params

    def change_classes(self, new_classes):
        """modify the classification heads of all ensembled models to match new class list

        Args:
            new_classes: list of class names to use for classification
        Effects:
            - updates self.classes and torch metrics to match new classes
            - changes output layer sizes to match len(classes)
            - initializes fc layers of each ensembled sub-model with random weights
            - self.class_codes is set to None, as original HawkEars alpha codes no
                longer match self.classes
        """
        self.classes = new_classes
        self.class_codes = None  # alpha codes no longer known
        self._init_torch_metrics()
        self.recreate_clf()

# Base configuration. Specific configurations only have to specify the parameters they're changing.
# adapted from https://github.com/jhuus/HawkEars1/blob/0.1.0/core/base_config.py (tag 0.1.0),
# keeping only the settings used by bmz_hawkears
from dataclasses import dataclass


@dataclass
class Audio:
    # sampling rate should be a multiple of spec_width / segment_len,
    # so that hop length formula gives an integer (segment_len * sampling_rate / spec_width)

    spec_height = 192  # spectrogram height
    spec_width = 384  # spectrogram width (3 * 128)
    win_length = 2048
    min_audio_freq = 200  # need this low for American Bittern
    max_audio_freq = 13000  # need this high for Chestnut-backed Chickadee "seet series"

    segment_len = 3  # spectrogram duration in seconds
    sampling_rate = 37120
    power = 1.0

    # low-band (Ruffed Grouse drumming) spectrogram height; the other low-band
    # settings depend on the release tag (see bmz_hawkears._LOW_BAND_*)
    low_band_spec_height = 64


@dataclass
class BaseConfig:
    audio = Audio()

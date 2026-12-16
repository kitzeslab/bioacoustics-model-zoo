"""HOWLish wolf howl detector (Campos et al. 2025)

The front end reimplements the VGGish feature extraction that HOWLish was trained
with, at HOWLish's settings, from the authors' repository at commit 84954ba:
https://github.com/CamposRF/HOWLish/tree/84954ba347de99f544357c6e54b45d178501326f/detection_pipeline
- vggish_params.py: sample rate, window, hop, mel range, example length
- mel_features.py: framing, periodic Hann window, mel filterbank, log
- vggish_input.py: grouping spectrogram frames into examples
- HOWLish_pipeline.py: per-example scaling to [-1, 1], moving average
Those VGGish files are copies of Google's VGGish code (tensorflow/models,
research/audioset/vggish) with the parameters changed, see the repository's NOTICE.
"""

import warnings

import numpy as np
import pandas as pd

from bioacoustics_model_zoo.utils import (
    download_cached_file,
    register_bmz_model,
    require,
    verify_file_sha256,
)
from bioacoustics_model_zoo.tensorflow_wrapper import (
    TensorFlowModelWithPytorchClassifier,
)

# Spectrogram settings, from vggish_params.py
SAMPLE_RATE = 8000  # Hz
WINDOW = 400  # samples (0.05 s): length of each STFT window
HOP = 80  # samples (0.01 s): step between STFT windows
FFT_LENGTH = 512  # samples: WINDOW rounded up to a power of 2 (mel_features.py L217)
LOG_OFFSET = 0.01  # added to mel magnitudes before the log

# An "example" is one model input: N_FRAMES spectrogram frames (STFT windows).
# vggish_input.py computes the spectrogram of the whole file, then splits its frames
# into consecutive groups of 96 (frames 0-95, 96-191, ...). So example k starts at
# sample 96 * 80 * k = 7680 k, i.e. every 0.96 s, and its last frame's window ends
# at 7680 k + 95 * 80 + 400 = 7680 k + 8000: each example reads 1.0 s of audio.
# No spectrogram frame is shared, but consecutive examples read 0.04 s (320
# samples) of the same audio. This is the same in the original code, not an
# off-by-one: VGGish names the step EXAMPLE_HOP_SECONDS = 0.96 "zero overlap"
# because it counts frames, not samples.
N_FRAMES = 96
EXAMPLE_HOP = N_FRAMES * HOP / SAMPLE_RATE  # 0.96 s, start to start
EXAMPLE_DURATION = ((N_FRAMES - 1) * HOP + WINDOW) / SAMPLE_RATE  # 1.0 s

# Frozen graph (url, sha256) for each HOWLish release
CHECKPOINTS = {
    "v1.0.0": (
        "https://zenodo.org/records/24201346/files/HOWLish_fg_100.pb",
        "583ec9e1fa464842d5e14de7c1fb0428a2e5a917134186027b42d03ab26f1965",
    ),
}


def _mel_matrix(n_mels=64, low_hz=125.0, high_hz=2000.0):
    """HTK-style mel filterbank, as mel_features.spectrogram_to_mel_matrix (L117-191)

    Args:
        n_mels: number of mel bands (vggish_params.NUM_MEL_BINS)
        low_hz, high_hz: lower and upper edge of the mel range in Hz
            (vggish_params.MEL_MIN_HZ, MEL_MAX_HZ)

    Returns:
        np.array of shape (FFT_LENGTH // 2 + 1, n_mels): multiplies STFT magnitudes
        (frames x bins) into mel magnitudes (frames x bands)
    """

    def to_mel(hz):
        return 1127.0 * np.log(1.0 + hz / 700.0)  # mel_features.hertz_to_mel

    bins_mel = to_mel(np.linspace(0, SAMPLE_RATE / 2, FFT_LENGTH // 2 + 1))
    edges = np.linspace(to_mel(low_hz), to_mel(high_hz), n_mels + 2)
    lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
    weights = np.maximum(
        0,
        np.minimum(
            (bins_mel[:, None] - lower) / (center - lower),
            (upper - bins_mel[:, None]) / (upper - center),
        ),
    )
    weights[0, :] = 0  # the DC bin gets no weight, as upstream (L189-190)
    return weights


MEL_MATRIX = _mel_matrix()
# "periodic" Hann window, as mel_features.periodic_hann (L51-71): one full cosine
# period over WINDOW samples, unlike the symmetric np.hanning
HANN = 0.5 - 0.5 * np.cos(2 * np.pi / WINDOW * np.arange(WINDOW))


def log_mel_examples(clips):
    """HOWLish model input for a batch of examples

    Log mel spectrogram as mel_features.log_mel_spectrogram, then each example
    scaled to [-1, 1] by its own min and max, as my_func in HOWLish_pipeline.py.

    Args:
        clips: np.array of shape (batch, 8000), float: 1.0 s of 8 kHz mono audio
            per example, samples on the scale -1 to 1

    Returns:
        np.array of shape (batch, 96, 64, 1), float32: 96 frames x 64 mel bands
        per example, values in [-1, 1]
    """
    idx = np.arange(N_FRAMES)[:, None] * HOP + np.arange(WINDOW)
    frames = clips[:, idx] * HANN  # (batch, 96, 400)
    spec = np.abs(np.fft.rfft(frames, FFT_LENGTH))
    x = np.log(spec @ MEL_MATRIX + LOG_OFFSET)
    lo = x.min(axis=(1, 2), keepdims=True)
    span = x.max(axis=(1, 2), keepdims=True) - lo
    # upstream divides by zero on an all-constant example (digital silence)
    x = 2 * (x - lo) / np.where(span > 0, span, 1) - 1
    return x[..., None].astype(np.float32)


@register_bmz_model
class HOWLish(TensorFlowModelWithPytorchClassifier):
    """HOWLish wolf howl detector (Campos et al. 2025)

    A VGGish CNN fine-tuned on 50,137 hours of soundscapes from the Iberian Peninsula
    to detect wolf (Canis lupus) howls in 8 kHz audio. It scores 0.96 s examples
    from 0 (no howl) to 1 (howl).

    Campos, R., Krofel, M., Rio-Maior, H. and Renna, F. (2025) HOWLish: a CNN for
    automated wolf howl detection. Remote Sensing in Ecology and Conservation 12(1).
    https://doi.org/10.1002/rse2.70024
    Code and pipeline: https://github.com/CamposRF/HOWLish
    Weights: https://zenodo.org/records/24201346 (MIT)

    .predict() follows the authors' detection pipeline v1.0.0: scores on 0.96 s
    examples, then a moving average (rectangular: plain mean) over
    `score_smoothing_window` consecutive examples (W = 3 in the paper). The authors
    keep windows above 0.90 (T) and review 110 s of audio around each one. Those
    review steps (threshold, clips, dropping overlapping clips) are not part of
    .predict(), see detection_pipeline/HOWLish_pipeline.py in the authors'
    repository.
    Audio at other sample rates is resampled per example rather than per file, so
    scores can differ slightly from the authors' (see parity_tests/README.md).
    Inference only: embed() and train() are not supported.

    Args:
        version: HOWLish release, a key of CHECKPOINTS [default: "v1.0.0"]
        checkpoint_path: local path to the frozen graph (HOWLish_fg_100.pb);
            default downloads the version's graph to the model zoo cache

    Example:
    ```
    import bioacoustics_model_zoo as bmz
    model = bmz.HOWLish()
    scores = model.predict(['soundscape.wav'])  # moving average over 3 examples
    raw = model.predict(['soundscape.wav'], score_smoothing_window=1)  # per example
    candidates = scores[scores['wolf_howl'] > 0.90]
    ```
    """

    def __init__(self, version="v1.0.0", checkpoint_path=None):
        tf = require("tensorflow", "pip install tensorflow", needed_by="HOWLish")

        if version not in CHECKPOINTS:
            raise ValueError(f"version must be one of {list(CHECKPOINTS)}")
        if checkpoint_path is None:
            url, sha256 = CHECKPOINTS[version]
            checkpoint_path = download_cached_file(
                url,
                filename=url.split("/")[-1],
                model_name="howlish",
                model_version=version,
                sha256=sha256,
            )
            # download_cached_file does not check the hash after a fresh download
            if not verify_file_sha256(checkpoint_path, sha256):
                raise ValueError(
                    f"{checkpoint_path} does not match the expected SHA256; "
                    "delete it and try again"
                )

        # load the frozen graph as HOWLish_pipeline.py does (wrap_frozen_graph)
        graph_def = tf.compat.v1.GraphDef()
        with open(checkpoint_path, "rb") as f:
            graph_def.ParseFromString(f.read())
        wrapped = tf.compat.v1.wrap_function(
            lambda: tf.compat.v1.import_graph_def(graph_def, name=""), []
        )
        tf_model = wrapped.prune(
            wrapped.graph.as_graph_element("x:0"),
            wrapped.graph.as_graph_element("Identity:0"),
        )

        super().__init__(
            embedding_size=1,
            classes=["wolf_howl"],
            sample_duration=EXAMPLE_DURATION,
            sample_rate=SAMPLE_RATE,
        )
        self.tf_model = tf_model
        self.name = "HOWLish"
        self.version = version

    def embed(self, *args, **kwargs):
        raise NotImplementedError(
            "HOWLish is inference only: the graph exposes only the score"
        )

    def train(self, *args, **kwargs):
        raise NotImplementedError(
            "HOWLish is inference only: the graph exposes only the score"
        )

    def batch_forward(self, batch_samples, targets=(-1,), avgpool=False):
        """run the model on a batch of examples

        Args:
            batch_samples: list of AudioSample, each holding one 1.0 s example
                (8000 samples at 8 kHz)
            targets, avgpool: ignored; the graph has a single output

        Returns:
            {-1: np.array of shape (batch, 1)}: howl scores from 0 to 1
        """
        tf = require("tensorflow", "pip install tensorflow", needed_by="HOWLish")

        clips = np.array([s.data.samples for s in batch_samples], dtype=np.float64)
        x = tf.convert_to_tensor(log_mel_examples(clips))
        return {-1: self.tf_model(x).numpy()}

    def predict(self, samples, score_smoothing_window=3, **kwargs):
        """wolf howl scores, averaged over consecutive 0.96 s examples

        Args:
            samples: audio file path or list of paths (whole recordings)
            score_smoothing_window: number of consecutive examples in the moving
                average, a plain (rectangular) mean; 3 in the authors' pipeline.
                1 returns the score of each example
            **kwargs: passed to CNN.predict(), e.g. batch_size, num_workers.
                clip_overlap, clip_overlap_fraction, clip_step and final_clip
                are ignored with a warning: HOWLish sets the examples itself
                (Dipper passes clip_overlap to every model).

        Returns:
            DataFrame with index (file, start_time, end_time) and column 'wolf_howl'.
            One row per window of score_smoothing_window examples, 0.96 s apart;
            start_time is the start of the first example, end_time the end of the
            last (each example reads 1.0 s of audio). Files shorter than the window
            or that cannot be read give no rows; an example that fails to load
            makes the windows that include it NaN.
        """
        for key in ("clip_overlap", "clip_overlap_fraction", "clip_step", "final_clip"):
            if kwargs.pop(key, None) is not None:
                warnings.warn(f"HOWLish ignores {key}: examples are 0.96 s apart")
        # back-to-back examples as vggish_input.py frames them: one every 0.96 s,
        # dropping a partial example at the end of a file
        scores = super().predict(
            samples, clip_step=EXAMPLE_HOP, final_clip=None, **kwargs
        )

        # moving average over each recording's examples, as moving_average in
        # HOWLish_pipeline.py. A file that cannot be read comes back as one row
        # with NaN times; drop it (CNN.predict has already warned about it).
        # Each recording's examples start at 0 s, so a file listed twice is
        # averaged twice, not across the join.
        w = score_smoothing_window
        scores = scores[scores.index.get_level_values("start_time").notna()]
        recording = np.cumsum(scores.index.get_level_values("start_time") == 0)
        rows = []
        for _, rec in scores.groupby(recording):
            if len(rec) < w:  # no full window in this recording
                continue
            avg = np.convolve(rec["wolf_howl"], np.ones(w) / w, "valid")
            starts = rec.index.get_level_values("start_time")[: len(avg)]
            ends = rec.index.get_level_values("end_time")[w - 1 :]
            rows += zip(rec.index.get_level_values("file"), starts, ends, avg)
        df = pd.DataFrame(rows, columns=["file", "start_time", "end_time", "wolf_howl"])
        return df.set_index(["file", "start_time", "end_time"])

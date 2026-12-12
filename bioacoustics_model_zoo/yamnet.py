"""load the pre-trained YAMNet model for general audio embedding/classifier"""

import numpy as np
import csv
import io
import pandas as pd

import opensoundscape
from opensoundscape.preprocess.preprocessors import AudioPreprocessor
from opensoundscape.ml.dataloaders import SafeAudioDataloader
from tqdm.autonotebook import tqdm
from opensoundscape.annotations import CategoricalLabels
from opensoundscape import Audio, Action

from bioacoustics_model_zoo.utils import register_bmz_model, require
from bioacoustics_model_zoo.tensorflow_wrapper import (
    TensorFlowModelWithPytorchClassifier,
)


def class_names_from_csv(class_map_csv_text):
    """Returns list of class names corresponding to score vector."""
    class_map_csv = io.StringIO(class_map_csv_text)
    class_names = [
        display_name for (class_index, mid, display_name) in csv.reader(class_map_csv)
    ]
    class_names = class_names[1:]  # Skip CSV header
    return class_names


# YAMNet scores FRAME_DURATION windows every FRAME_HOP seconds. The final STFT window
# of a frame extends past it, so a frame is computed from FRAME_AUDIO_DURATION of audio
FRAME_DURATION = 0.96
FRAME_HOP = 0.48
FRAME_AUDIO_DURATION = 0.975
SPEC_ROWS_PER_HOP = 48  # log mel spectrogram rows (10 ms each) per FRAME_HOP


def _n_complete_frames(duration):
    """number of YAMNet frames that fit in `duration` seconds without padding"""
    return int((duration - FRAME_AUDIO_DURATION) / FRAME_HOP + 1e-9) + 1


class YAMNetDataloader(SafeAudioDataloader):
    """wraps SafeAudioDataloader to return sample arrays

    Files are split into overlapping pieces of preprocessor.sample_duration seconds.
    Each piece starts where the first frame not completed by the previous piece starts,
    so that together the pieces give the same frames as running the whole file at once.
    """

    def __init__(self, samples, preprocessor, *args, **kwargs):
        kwargs.update({"batch_size": 1})
        # since YAMNet internally batches and windows the audio, it makes sense to use partial
        # "remainder" mode even if we get less than sample_duration, eg 60 sec
        kwargs.update({"final_clip": "remainder"})
        kwargs.update({"collate_fn": opensoundscape.utils.identity})
        # keep samples that fail to load (with .data=None), rather than dropping them,
        # so that __call__ can return NaN scores for them
        kwargs.update({"keep_invalid_samples": True})

        # samples with clip start and end times are not split into pieces
        has_clip_times = isinstance(samples, CategoricalLabels) or (
            isinstance(samples, pd.DataFrame)
            and (
                isinstance(samples.index, pd.MultiIndex)
                or {"file", "start_time", "end_time"} <= set(samples.columns)
            )
        )
        user_set_overlap = any(
            kwargs.get(k) is not None
            for k in ("clip_overlap", "overlap_fraction", "clip_step")
        )
        # number of frames to keep from each piece (None: keep all)
        self.frames_per_piece = None
        if not has_clip_times and not user_set_overlap:
            frames_per_piece = _n_complete_frames(preprocessor.sample_duration)
            kwargs["clip_step"] = frames_per_piece * FRAME_HOP
            self.frames_per_piece = frames_per_piece

        super().__init__(samples, preprocessor, *args, **kwargs)


@register_bmz_model
class YAMNet(TensorFlowModelWithPytorchClassifier):
    def __init__(
        self,
        handle="google/yamnet/TensorFlow2/yamnet/1",
        input_duration=60,
        resample_type="kaiser_best",
    ):
        """load YAMNet Audio CNN from tensorflow hub

        Args:
            url to model path (default is YAMNet v1)
            input_duration: (sec) length of the pieces in which files are loaded (at
                least 0.975). Each piece is internally windowed into 0.96 sec frames
                with 0.48 sec overlap and batched for inference, so this determines the
                batch size and memory use. It does not change which frames are returned.
            resample_type: how audio not at YAMNet's 16 kHz is resampled: any librosa
                `res_type` [default: "kaiser_best"]
                - "kaiser_best" (default) resamples with resampy, as Google's YAMNet
                  code does, and reproduces its scores
                - "soxr_hq" is OpenSoundscape's usual default. It keeps more energy
                  at 7-7.5 kHz, which YAMNet uses, so scores differ (by up to 0.13 on
                  our test recordings)
                To change it later, set
                `model.preprocessor.pipeline["load_audio"].params["resample_type"]`

        Returns:
            object with .predict(), .generate_embeddings() etc methods

        Methods:
            predict: get per-frame per-class scores (0.96 sec frames every 0.48 sec) in dataframe format
            embed: returns dataframe of embeddings (features from penultimate layer); optionally also return predictions
            generate_logmelspecs: returns np.array of 2d log-valued mel spectrogram arrays

        Example:
        ```
        import bioacoustics_model_zoo as bmz
        m=bmz.YAMNet()
        m.predict(['test.wav']) # returns dataframe of per-class scores
        m.embed(['test.wav']) # returns dataframe of embeddings
        m.generate_logmelspecs(['test.wav']) # returns np.array of logmelspecs
        ```

        Note: because TensorFlow Hub implements its own caching system, we do not use the bioacoustics
        model zoo caching functionality here. TF Hub caches to a temporary directory by default (does not
        persist across system restart), but this can be configured
        (see https://www.tensorflow.org/hub/caching#caching_of_compressed_downloads)
        """
        if input_duration < FRAME_AUDIO_DURATION:
            raise ValueError(
                f"input_duration must be at least {FRAME_AUDIO_DURATION} sec, "
                f"got {input_duration}"
            )

        # only require tensorflow and kagglehub if/when this class is used
        try:
            import tensorflow as tf
            import kagglehub
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "YAMNet requires tensorflow and kagglehub packages to be installed. "
                "Install in your python environment with `pip install tensorflow kagglehub`"
            ) from exc

        if resample_type in ("kaiser_best", "kaiser_fast"):
            # librosa uses resampy for these, but does not install it
            require("resampy", "pip install resampy", needed_by="YAMNet")

        # Load the model.
        model_path = kagglehub.model_download(handle)
        tf_model = tf.saved_model.load(model_path)

        # load class list (based on example from https://tfhub.dev/google/yamnet/1)
        class_map_path = tf_model.class_map_path().numpy()
        class_names = class_names_from_csv(
            tf.io.read_file(class_map_path).numpy().decode("utf-8")
        )

        super().__init__(
            embedding_size=1024,
            classes=class_names,
            sample_duration=input_duration,
            sample_rate=16000,
        )

        self.tf_model = tf_model

        self.sample_duration = self.input_duration = input_duration
        # don't pad audio to input_duration: we would return the padding's frames as
        # predictions. YAMNet pads its input to a whole number of frames itself.
        # (The audio loader has already trimmed the clip.)
        self.preprocessor.pipeline["trim_audio"].bypass = True
        self.preprocessor.pipeline["load_audio"].params["resample_type"] = resample_type
        # the dataloader returns a list of AudioSample objects, with .data as audio waveform samples
        self.inference_dataloader_cls = YAMNetDataloader
        self.train_dataloader_cls = YAMNetDataloader

        self.device = opensoundscape.ml.cnn._gpu_if_available()

    def __display__(self):
        return "YAMNet model loaded from tfhub to Bioacoustics Model Zoo"

    def __repr__(self):
        return "YAMNet model loaded from tfhub to Bioacoustics Model Zoo"

    def __call__(
        self,
        dataloader,
        wandb_session=None,
        progress_bar=True,
    ):
        """Run inference on a dataloader created with self.predict_dataloader()

        see https://tfhub.dev/google/yamnet/1 for details

        ## Notes on inputs to this tfhub model:
        - audio waveform in [-1,1] sampled at 16 kHz, any duration
        - internally, windows into batches:
        sliding windows of length 0.96 seconds and hop 0.48 seconds
        - since batching is internal, choice of input length determines batch size?
        - we re-create the start and end times of each window/frame
        - zero-pads the end of the waveform to complete the last frame (so the last
        frame can end after the end of the audio)

        Args:
            dataloader: a dataloader created with self.predict_dataloader()

        Returns:
            tuple of (scores, embeddings, logmelspecs, start_times, files): arrays
            concatenated over all samples, and lists with the start time (seconds from
            the beginning of the file) and file of each frame. A sample that fails to
            load gives one frame of NaN scores and embeddings.
        """
        if dataloader.batch_size > 1:
            raise ValueError("batch size must be 1 for YAMNet")

        # iterate batches, running inference on each
        logits = []
        embeddings = []
        logmelspecs = []
        start_times = []
        files = []
        # pieces of a file after the first only add frames if they have audio past the
        # end of the previous piece's last frame
        min_samples = int(
            round((FRAME_AUDIO_DURATION - FRAME_HOP) * self.preprocessor.sample_rate)
        )
        keep = getattr(dataloader, "frames_per_piece", None)

        for i, batch in enumerate(tqdm(dataloader, disable=not progress_bar)):
            sample = batch[0]
            if sample.data is None:
                # failed to load: look up the file and start time of the sample (the
                # dataloader is not shuffled)
                file, start, _ = dataloader.dataset.dataset.label_df.index[i]
                logits.append(
                    np.full((1, len(self._original_classes)), np.nan, "float32")
                )
                embeddings.append(np.full((1, self.embedding_size), np.nan, "float32"))
                start_times.append(start)
                files.append(str(file))
                continue

            # 1d input is batched into windows/frames internally by YAMNet
            sample_array = sample.data.samples
            start = sample.start_time or 0
            if keep is not None and start > 0 and len(sample_array) <= min_samples:
                continue

            batch_logits, batch_embeddings, batch_specs = (
                x.numpy() for x in self.tf_model(sample_array)
            )
            if keep is not None and len(batch_logits) > keep:
                # the remaining frames are incomplete: the next piece starts with them
                batch_logits = batch_logits[:keep]
                batch_embeddings = batch_embeddings[:keep]
                batch_specs = batch_specs[: keep * SPEC_ROWS_PER_HOP]

            # keep per-batch numpy arrays (float32) and concatenate once at the end:
            # converting via python lists is slow and upcasts to float64
            logits.append(batch_logits)
            embeddings.append(batch_embeddings)
            logmelspecs.append(batch_specs)

            # frames start every 0.48 sec from the start of this sample; round to avoid
            # floating point error, as opensoundscape does for clip times
            start_times.extend(
                np.round(start + np.arange(len(batch_logits)) * FRAME_HOP, 10)
            )

            # same file repeated for all frames in batch
            # AudioSample.source is the file path
            files.extend([sample.source] * len(batch_logits))

            if wandb_session is not None:
                wandb_session.log(
                    {
                        "progress": i / len(dataloader),
                        "completed_batches": i,
                        "total_batches": len(dataloader),
                    }
                )

        def _concat(arrays):
            return np.concatenate(arrays, axis=0) if len(arrays) > 0 else np.array([])

        return (
            _concat(logits),
            _concat(embeddings),
            _concat(logmelspecs),
            start_times,
            files,
        )

    def predict(self, samples, progress_bar=True, wandb_session=None, **kwargs):
        """
        Generate per-class scores for audio files/clips

        Args:
            samples: either of the following:
                - list of file paths
                - Dataframe with file as index
                - Dataframe with file, start_time, end_time of clips as index
            progress_bar: bool, if True, shows a progress bar with tqdm [default: True]
            return_dfs: bool, if True, returns scores as pd.DataFrame with multi-index like
                .predict(). if False, returns np.array of scores [default: True].
            kwargs are passed to self.predict_dataloader()

        Returns:
            pd.DataFrame of per-class scores if return_dfs=True, or np.array if return_dfs=False
            - scores are sigmoid probabilities (0-1): YAMNet's last layer is a sigmoid
            - one row per 0.96 sec frame, every 0.48 sec of each file or clip
        """
        # create dataloader to generate batches of AudioSamples
        dataloader = self.predict_dataloader(samples, **kwargs)

        # run inference; discard embeddings and logmelspecs
        preds, _, _, start_times, files = self(
            dataloader=dataloader,
            progress_bar=progress_bar,
            wandb_session=wandb_session,
        )

        # put predictions in a DataFrame with multi-index
        preds = pd.DataFrame(
            index=pd.MultiIndex.from_arrays(
                [
                    files,
                    start_times,
                    np.round(np.array(start_times) + FRAME_DURATION, 10),
                ],
                names=["file", "start_time", "end_time"],
            ),
            data=preds,
            columns=self.classes,
        )

        return preds

    def embed(
        self,
        samples,
        progress_bar=True,
        return_preds=False,
        return_dfs=True,
        **kwargs,
    ):
        """
        Generate embeddings for audio files/clips

        wraps self.__call__ by generating a dataloader and handling output preferences

        Args:
            samples: same as CNN.predict(): list of file paths, OR pd.DataFrame with index
                containing audio file paths, OR a pd.DataFrame with multi-index (file, start_time,
                end_time)
            progress_bar: bool, if True, shows a progress bar with tqdm [default: True]
            return_preds: bool, if True, returns two outputs (embeddings, scores)
            return_dfs: bool, if True, returns embeddings as pd.DataFrame with multi-index like
                .predict(). if False, returns np.array of embeddings [default: True].
            kwargs are passed to self.predict_dataloader()

        Returns: (embeddings, preds) if return_preds=True or embeddings if return_preds=False
            types are pd.DataFrame if return_dfs=True, or np.array if return_dfs=False
            - preds are sigmoid probabilities (0-1), from YAMNet's final sigmoid layer
            - embeddings are the feature vectors from the penultimate layer of the network
        """
        # create dataloader to generate batches of AudioSamples
        dataloader = self.predict_dataloader(samples, **kwargs)

        # run inference
        preds, embeddings, _, start_times, files = self(
            dataloader=dataloader,
            progress_bar=progress_bar,
        )

        if return_dfs:
            # put embeddings in DataFrame with multi-index like .predict()
            embeddings = pd.DataFrame(
                index=pd.MultiIndex.from_arrays(
                    [
                        files,
                        start_times,
                        np.round(np.array(start_times) + FRAME_DURATION, 10),
                    ],
                    names=["file", "start_time", "end_time"],
                ),
                data=embeddings,
            )

        if return_preds:
            if return_dfs:
                # put predictions in a DataFrame with same index as embeddings
                preds = pd.DataFrame(
                    index=pd.MultiIndex.from_arrays(
                        [
                            files,
                            start_times,
                            np.round(np.array(start_times) + FRAME_DURATION, 10),
                        ],
                        names=["file", "start_time", "end_time"],
                    ),
                    data=preds,
                )
            return embeddings, preds
        else:
            return embeddings

    def generate_logmelspecs(self, samples, **kwargs):
        """Return 2d logmelspec arrays for audio data

        Args:
            samples: eithr of the following:
                - list of file paths
                - Dataframe with file as index
                - Dataframe with file, start_time, end_time of clips as index
            **kwargs: any arguments to SafeAudioDataloader

        Returns:
            list of 2d logmelspec arrays (shape [n, m, 64])

            Note: one logmelspec per row in input df (or per file in list of files)
            n: number of inputs
            m: number of frames per input (input_length // .48 or one less)
        """
        dataloader = self.predict_dataloader(samples, **kwargs)
        _, _, logmelspecs, _, _ = self(dataloader)
        return logmelspecs

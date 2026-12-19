import importlib.util
import platform

from pathlib import Path

import pandas as pd
import numpy as np
import torch
import warnings
import numpy as np

from opensoundscape.preprocess.actions import Action
from bioacoustics_model_zoo.utils import (
    AudioSampleArrayDataloader,
    CenteredAudioTrim,
    hf_download_cached,
    perch_normalize,
    register_bmz_model,
    require,
)

from bioacoustics_model_zoo.tensorflow_wrapper import (
    TensorFlowModelWithPytorchClassifier,
)

PERCH2_FORMATS = ("auto", "tensorflow", "onnx", "litert", "coreml")

PERCH2_ONNX_HF_HANDLES = {
    "with_classifier": {
        "repo": "justinchuby/Perch-onnx",
        # pinned commits of the HF repos: files are loaded from the cache once downloaded
        "revision": "da88bf8c37c0b3068fc706fe509f633b9fbd28c1",
        "checkpoint": "perch_v2.onnx",
        "no_dft_checkpoint": "perch_v2_no_dft.onnx",
        "tflite_checkpoint": "perch_v2.tflite",
    },
    "without_classifier": {
        "repo": "sammlapp/Perch_v2_headless",
        "revision": "7ba46c747c8704e0f39db43a5ace44445a6a6def",
        "checkpoint": "perch_v2_embedding_only.onnx",
        "no_dft_checkpoint": "perch_v2_no_dft_embedding_only.onnx",
    },
}

# Converted CoreML model (from benchmarking/export_perch2_coreml.py): batch size 32,
# FP32 spectrogram frontend and FP16 network, outputs label and embedding.
# `files` are the paths inside the .mlpackage folder.
PERCH2_COREML_HF_HANDLE = {
    "repo": "sammlapp/Perch-V2-Checkpoints",
    "revision": "c6c56cd0e9558720c32f517b89c28c6b3fc973fc",
    "package": "b32.mlpackage",
    "files": (
        "Manifest.json",
        "Data/com.apple.CoreML/model.mlmodel",
        "Data/com.apple.CoreML/weights/weight.bin",
    ),
}

ALL_OUTPUTS = ("label", "embedding", "spatial_embedding", "spectrogram")


def _perch2_labels_path():
    handle = PERCH2_ONNX_HF_HANDLES["without_classifier"]
    return hf_download_cached(
        repo_id=handle["repo"], filename="labels.csv", revision=handle["revision"]
    )


class _Perch2Backend:
    """A runtime for Perch v2, used as `Perch2.tf_model`

    Called like `outputs = backend(clips, names)`: clips is a float32 array of
    shape [batch, 160000], names the requested outputs (a subset of `available`);
    returns a dictionary of numpy arrays.
    """

    available = ALL_OUTPUTS

    def check(self, names):
        missing = [n for n in names if n not in self.available]
        if missing:
            raise ValueError(
                f"{type(self).__name__} cannot provide output(s) {missing}; "
                f"available: {list(self.available)}. Use a different `format`."
            )


class _TensorFlowBackend(_Perch2Backend):
    def __init__(self, saved_model, tf_device):
        self.saved_model = saved_model
        self.tf_device = tf_device

    def __call__(self, clips, names):
        self.check(names)
        # tensorflow chooses the device automatically: select it for the call as well as the load
        with self.tf_device:
            out = self.saved_model.signatures["serving_default"](inputs=clips)
        return {k: np.array(out[k]) for k in names}


class _ONNXBackend(_Perch2Backend):
    """ONNX Runtime on CPU; computes only the requested outputs"""

    def __init__(self, onnx_path):
        ort = require(
            "onnxruntime", "pip install onnxruntime", needed_by="Perch2 (onnx)"
        )
        self.path = onnx_path
        self.session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.available = tuple(o.name for o in self.session.get_outputs())

    def __call__(self, clips, names):
        self.check(names)
        names = list(names)
        return dict(zip(names, self.session.run(names, {self.input_name: clips})))


class _LiteRTBackend(_Perch2Backend):
    def __init__(self, tflite_path, num_threads=1):
        tflite = require(
            "ai_edge_litert.interpreter",
            "pip install ai-edge-litert",
            needed_by="Perch2 (litert)",
        )
        self.interpreter = tflite.Interpreter(
            model_path=tflite_path, num_threads=num_threads
        )
        self.interpreter.allocate_tensors()
        self.input_dtype = self.interpreter.get_input_details()[0]["dtype"]
        signatures = self.interpreter.get_signature_list()
        self.runner = self.interpreter.get_signature_runner("serving_default")
        self.input_name = signatures["serving_default"]["inputs"][0]

    def __call__(self, clips, names):
        self.check(names)
        out = self.runner(**{self.input_name: clips.astype(self.input_dtype)})
        return {k: np.array(out[k]) for k in names}


class _CoreMLBackend(_Perch2Backend):
    """CoreML (CPU + Apple GPU): FP32 spectrogram frontend, FP16 network

    The model has a fixed batch size (the last batch is zero-padded) and provides
    only the label and embedding outputs.
    """

    available = ("label", "embedding")

    def __init__(self, mlpackage_path):
        ct = require(
            "coremltools", "pip install coremltools", needed_by="Perch2 (coreml)"
        )
        self.model = ct.models.MLModel(
            mlpackage_path, compute_units=ct.ComputeUnit.CPU_AND_GPU
        )
        desc = self.model.get_spec().description.input[0]
        self.input_name = desc.name
        self.batch_size = int(desc.type.multiArrayType.shape[0])

    def __call__(self, clips, names):
        self.check(names)
        outs = {n: [] for n in names}
        for start in range(0, len(clips), self.batch_size):
            block = clips[start : start + self.batch_size]
            n = len(block)
            if n < self.batch_size:
                pad = np.zeros((self.batch_size - n, clips.shape[1]), np.float32)
                block = np.concatenate([block, pad])
            pred = self.model.predict({self.input_name: block})
            for name in names:
                outs[name].append(np.asarray(pred[name])[:n])
        return {k: np.concatenate(v).astype(np.float32) for k, v in outs.items()}


def _resolve_perch2_format(format, device=None, version=None, headless=False):
    """Pick the runtime for format="auto" (otherwise validate and return `format`)

    CUDA (`device="cuda"` or available): tensorflow (the GPU model). Apple MPS: coreml
    if its model is hosted and coremltools is installed. Otherwise ONNX Runtime
    (4x faster than TensorFlow on CPU), then TensorFlow, then LiteRT. An explicit
    Kaggle `version` selects tensorflow.
    """
    if format not in PERCH2_FORMATS:
        raise ValueError(f"format must be one of {PERCH2_FORMATS}, got {format!r}")
    if format != "auto":
        return format
    have = lambda pkg: importlib.util.find_spec(pkg) is not None
    if headless:
        candidates = [("onnx", "onnxruntime")]
    elif version is not None or device in ("cuda", "xla"):
        candidates = [("tensorflow", "tensorflow"), ("onnx", "onnxruntime")]
    elif device is None and torch.cuda.is_available():
        candidates = [("tensorflow", "tensorflow"), ("onnx", "onnxruntime")]
    else:
        candidates = []
        if (
            device is None
            and torch.backends.mps.is_available()
            and PERCH2_COREML_HF_HANDLE["revision"] is not None
        ):
            candidates.append(("coreml", "coremltools"))
        candidates += [
            ("onnx", "onnxruntime"),
            ("tensorflow", "tensorflow"),
            ("litert", "ai_edge_litert"),
        ]
    for fmt, pkg in candidates:
        if have(pkg):
            return fmt
    raise ImportError(
        "Perch2 requires one of onnxruntime, tensorflow (+kagglehub) or ai-edge-litert. "
        "Fastest on CPU: pip install onnxruntime"
    )


@register_bmz_model
class Perch2(TensorFlowModelWithPytorchClassifier):
    """Perch v2.0, in TensorFlow, ONNX, LiteRT or CoreML format

    [Perch v2](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2)
    is shared under the [Apache 2.0 License](https://opensource.org/license/apache-2-0/).

    `format` selects the runtime. With the default "auto" it is chosen for speed, with
    scores matching TensorFlow to about 1e-4:
    - CUDA: "tensorflow" (the GPU model from Kaggle)
    - Apple MPS: "coreml" if coremltools is installed (otherwise as on CPU)
    - CPU: "onnx" (ONNX Runtime, about 4x faster than TensorFlow on CPU), else
      "tensorflow", else "litert"
    `version=` selects the Kaggle model and so implies "tensorflow".
    - see [parity tests](https://github.com/kitzeslab/bioacoustics-model-zoo/blob/main/parity_tests/README.md) for numerical differences in scores produced by each format.

    The formats are "tensorflow" (pip install tensorflow kagglehub), "onnx" (pip install
    onnxruntime), "litert" (pip install ai-edge-litert) and "coreml" (pip install coremltools;
    only the 'label' and 'embedding' outputs).

    For "tensorflow", different model checkpoints are downloaded depending on `device`:
    if None, 'cuda' if torch.cuda.is_available() else 'cpu'. A GPU-only model is downloaded
    for 'cuda', and a CPU-only model for 'cpu'.

    The model can be used to classify sounds from about 15,000 species (10,000 are birds), or
    to generate feature embeddings for audio files. It was trained on recordings from Xeno Canto
    and iNaturalist Sounds.

    The feature extractor is not trainable: you can train classification heads on the embeddings
    but cannot train the feature extractor weights.

    Model performance is described in :
    ```
    Bart van Merriënboer, Vincent Dumoulin, Jenny Hamer, Lauren Harrell, Andrea
    Burns and Tom Denton, preprint 2025. "Perch 2.0: The Bittern Lesson for
    Bioacoustics." biorxiv: https://arxiv.org/pdf/2508.04665
    ```

    Note: because TensorFlow Hub implements its own caching system, we do not use the bioacoustics
    model zoo caching functionality here. TF Hub caches to a temporary directory by default (does not
    persist across system restart), but this can be configured
    (see https://www.tensorflow.org/hub/caching#caching_of_compressed_downloads)

    Args:
        version: tensorflow only: select from released versions of Perch v2.0 on Kaggle
            Default: None currently selects "2" for GPU-compatible model or
            "1" for CPU-compatible model (latest as of December 2026).
        device: tensorflow only: 'cpu' or 'cuda', see above
        format: one of "auto", "tensorflow", "onnx", "litert", "coreml"
            - if Auto, the format is chosen based on the device and available runtimes.
              For example, on Apple MPS, "coreml" will be preferred if coremltools is installed.
              On CPU, "onnx" will be preferred if onnxruntime is installed.
              When a CUDA device is available, "tensorflow" will be preferred if TensorFlow is installed.
            - see [parity tests](https://github.com/kitzeslab/bioacoustics-model-zoo/blob/main/parity_tests/README.md) for numerical differences in scores produced by each format.
        headless: onnx only: load the embedding-only model without the classification head
            (smaller and faster; no 'label' output, and `classes` is empty)
        no_dft: onnx only: load the model with the DFT operation flattened for runtimes without
            DFT support
        num_tflite_threads: litert only: number of threads
        coreml_path: coreml only: path to a local .mlpackage (default: download)

    Methods:
        predict: get per-audio-clip per-class scores as pandas DataFrame
        embed: generate embedding layer outputs for samples
        forward: return all outputs as a dictionary with keys:


    Example:
    ```
    import bioacoustics_model_zoo as bm
    model=bmz.Perch2()
    predictions = model.predict(['test.wav']) #predict on the model's classes
    embeddings = model.embed(['test.wav']) #generate embeddings on each 5 sec of audio
    all_outputs = model.forward(['test.wav']) #get all model outputs including spectrograms and spatial embeddings
    all_outputs['spatial_embedding'].shape # np.array of spatial embeddings
    ```

    Environment setup, depending on `format`:
    ```
    pip install --upgrade opensoundscape bioacoustics-model-zoo onnxruntime
    pip install --upgrade opensoundscape bioacoustics-model-zoo tensorflow kagglehub  # tensorflow >=2.20.0
    ```

    `self.tf_model` holds the runtime (for any format, named for the original TensorFlow model).
    """

    def __init__(
        self,
        version=None,
        device=None,
        format="auto",
        headless=False,
        no_dft=True,
        num_tflite_threads=1,
        coreml_path=None,
    ):
        format = _resolve_perch2_format(format, device, version, headless)
        if headless and format != "onnx":
            raise ValueError('headless=True requires format="onnx"')
        self.format = format

        if format == "tensorflow":
            tf_model, classes, ebird_codes = self._load_tensorflow(version, device)
        else:
            if version is not None:
                warnings.warn(f"version is ignored with format={format!r}")
            tf_model = self._load_other(
                format, headless, no_dft, num_tflite_threads, coreml_path
            )
            classes = (
                []
                if headless
                else pd.read_csv(_perch2_labels_path()).values[:, 0].tolist()
            )
            ebird_codes = None
            self.version = "2025-11-05" if format != "coreml" else "coreml"

        # initialize parent class with methods for training custom classifier head
        super().__init__(
            embedding_size=1536,
            classes=classes,
            sample_duration=5,
            sample_rate=32000,
        )
        if format == "tensorflow":
            self.version = self._tf_version
        self.ebird_codes = ebird_codes
        self.headless = headless
        self.tf_model = tf_model
        self.inference_dataloader_cls = AudioSampleArrayDataloader
        self.train_dataloader_cls = AudioSampleArrayDataloader

        # match the resampling method used by Perch / HopLite repo
        self.preprocessor.pipeline["load_audio"].params["resample_type"] = "polyphase"

        # perch_hoplite centers audio shorter than the 5 s window (librosa pad_center)
        # rather than padding at the end; do the same for short files and for the
        # final clip with final_clip="extend"
        self.preprocessor.pipeline["trim_audio"] = CenteredAudioTrim(
            target_duration=self.preprocessor.sample_duration
        )

        # during inference, Perch removes the mean then rescales with per-sample
        # peak normalization to 0.25 (perch_hoplite TaxonomyModelTF.normalize_audio)
        # https://github.com/kitzeslab/bioacoustics-model-zoo/issues/30#issuecomment-3134186126
        self.preprocessor.insert_action(
            action_index="normalize_signal",
            action=Action(perch_normalize, is_augmentation=False, peak_level=0.25),
        )

    def _load_tensorflow(self, version, device):
        """load the Kaggle SavedModel; returns (backend, classes, ebird_codes)"""
        # only require tensorflow and kagglehub if/when this format is used
        try:
            import tensorflow as tf
            import kagglehub
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                """Perch2 with format="tensorflow" requires tensorflow and kagglehub packages >=2.20.0.
                Please install them using:
                pip install --upgrade opensoundscape bioacoustics-model-zoo tensorflow kagglehub
                """
            ) from exc

        # which model to load depends on whether GPU is available
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device in {"cuda", "xla"}:
            # Load GPU-only model (use format='coreml' for Apple Silicon support)
            if version is None:
                version = 2  # latest GPU-compatible as of Dec 2026
            tested_versions = (2,)  # as of December 2026

            handle = (
                f"google/bird-vocalization-classifier/tensorFlow2/perch_v2/{version}"
            )
            tf_device = tf.device("GPU")
        else:  # CPU-only model
            if version is None:
                version = 1  # latest CPU-compatible as of December 2026
            tested_versions = (1,)  # as of December 2026
            handle = f"google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/{version}"
            tf_device = tf.device("CPU")

        self._tf_version = version
        if not version in tested_versions:
            warnings.warn(
                f"version {version} has not been tested on {device}, tested versions: {tested_versions}"
            )

        # tensorflow tends to choose the device automatically, so to manually select between CPU and GPU we need to use the tf.device
        # context manager both when the model is loaded and when the model forward call is made
        with tf_device:
            try:
                model_path = kagglehub.model_download(handle)
                saved_model = tf.saved_model.load(model_path)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load Perch2 model from KaggleHub at {handle}. "
                ) from e
        csv_files = [
            f
            for f in (Path(model_path) / "assets").glob("*.csv")
            if not f.name.startswith(".")
        ]

        class_lists = {}
        for class_list_path in csv_files:
            try:
                class_list_name = class_list_path.stem
                df = pd.read_csv(class_list_path)
                namespace = df.columns[0]
                class_lists[class_list_name] = {
                    "namespace": namespace,
                    "classes": df[namespace].tolist(),
                }
            except:
                print(
                    f"failed to read class list from {class_list_path.stem}, skipping"
                )

        # if on a mac, disable XLA JIT to avoid TF hanging behavior (as of TF 2.21.0, March 2026)
        if platform.system() == "Darwin":
            warnings.warn(
                "Disabling TensorFlow's XLA compilation (setting tf.config.optimizer.set_jit(False)) because otherwise "
                "TF models on Mac hang at runtime as of Tensorflow 2.21.0"
            )
            tf.config.optimizer.set_jit(False)

        return (
            _TensorFlowBackend(saved_model, tf_device),
            class_lists["labels"]["classes"],
            class_lists["perch_v2_ebird_classes"]["classes"],
        )

    @staticmethod
    def _load_other(format, headless, no_dft, num_tflite_threads, coreml_path):
        """download (or find in the cache) and load the onnx, litert or coreml model"""
        if format == "onnx":
            # check the import before downloading
            require("onnxruntime", "pip install onnxruntime", needed_by="Perch2 (onnx)")
            key = "without_classifier" if headless else "with_classifier"
            handle = PERCH2_ONNX_HF_HANDLES[key]
            path = hf_download_cached(
                repo_id=handle["repo"],
                filename=handle["no_dft_checkpoint" if no_dft else "checkpoint"],
                revision=handle["revision"],
            )
            return _ONNXBackend(path)
        if format == "litert":
            # check the import before downloading
            require(
                "ai_edge_litert.interpreter",
                "pip install ai-edge-litert",
                needed_by="Perch2 (litert)",
            )
            handle = PERCH2_ONNX_HF_HANDLES["with_classifier"]
            path = hf_download_cached(
                repo_id=handle["repo"],
                filename=handle["tflite_checkpoint"],
                revision=handle["revision"],
            )
            return _LiteRTBackend(path, num_threads=num_tflite_threads)
        # coreml
        if coreml_path is None:
            handle = PERCH2_COREML_HF_HANDLE
            if handle["revision"] is None:
                raise ValueError(
                    'format="coreml" needs coreml_path=: the converted model is not '
                    "hosted yet (see benchmarking/export_perch2_coreml.py)"
                )
            from bioacoustics_model_zoo.utils import assemble_mlpackage

            files = [
                hf_download_cached(
                    repo_id=handle["repo"],
                    filename=f"{handle['package']}/{f}",
                    revision=handle["revision"],
                )
                for f in handle["files"]
            ]
            coreml_path = assemble_mlpackage(
                files,
                handle["files"],
                handle["package"],
                "perch2_coreml",
                handle["revision"],
            )
        return _CoreMLBackend(str(coreml_path))

    def batch_forward(
        self,
        batch_samples,
        targets=("label", "embedding", "spatial_embedding", "spectrogram"),
        avgpool=False,
    ):
        """run inference on a single batch of samples

        Returns a dictionary of outputs for the each target

        Args:
            batch_data: np.array of audio samples, shape (batch_size, 32000*5)
            targets: tuple of str, select from
                ['embedding', 'spatial_embedding', 'labels', 'spectrogram','custom_classifier']
                - 'custom_classifier' is the result of self.network() on the embeddings
            avgpool: ignored
        Returns:
            dict with keys matching targets, values are np.arrays of outputs
        """
        data = np.array([s.data.samples for s in batch_samples], dtype=np.float32)

        custom = "custom_classifier" in targets or self.use_custom_classifier
        # the reserved key -1 (model outputs during .predict()) is the custom
        # classifier's output if it is in use, otherwise the label logits
        wanted = {t for t in targets if t in ALL_OUTPUTS}
        if -1 in targets and not custom:
            wanted.add("label")
        if custom:
            wanted.add("embedding")
        if "label" in wanted and self.headless:
            raise ValueError(
                "headless Perch2 has no classification head, so it has no 'label' "
                "output: use .embed(), or train a custom classifier"
            )
        # only run and transfer the outputs that are needed (in a stable order)
        model_outputs = self.tf_model(data, [o for o in ALL_OUTPUTS if o in wanted])

        if custom:
            emb_tensor = torch.tensor(model_outputs["embedding"]).to(self.device)
            self.network.to(self.device)
            model_outputs["custom_classifier"] = (
                self.network(emb_tensor).detach().cpu().numpy()
            )

        if -1 in targets:
            model_outputs[-1] = model_outputs[
                "custom_classifier" if self.use_custom_classifier else "label"
            ]

        return {k: v for k, v in model_outputs.items() if k in targets}

    def forward(
        self,
        samples,
        progress_bar=True,
        wandb_session=None,
        targets=("label", "embedding", "spatial_embedding", "spectrogram"),
        return_dfs=True,
        **dataloader_kwargs,
    ):
        """
        Run inference on a list of samples, returning all selected outputs as a dictionary

        use "custom_classifier" in return_values to get outputs from the
        custom classifier head (self.network)

        wraps self.predict_dataloader() and self.__call__() to run the model on
        audio files/clips, then optionally places 1D outputs in dataframes

        Args:
            samples: list of file paths, OR pd.DataFrame with index containing audio file paths
            progress_bar: bool, if True, shows a progress bar with tqdm [default: True]
            wandb_session: wandb.Session object, if provided, logs progress
            targets: tuple(str,): select from 'label', 'embedding',
                'spatial_embedding', 'spectrogram', 'custom_classifier'
                [default: ('label','embedding','spatial_embedding','spectrogram')]
                Include any combination of the following:
                - 'label': logit scores (class predictions) on the species classes
                - 'embedding': 1D feature vectors from the penultimate layer of the network
                - 'spatial_embedding': un-pooled spatial embeddings from the network
                - 'spectrogram': log-mel spectrograms generated during preprocessing
                - 'custom_classifier': outputs of the custom classifier head (self.network)
            return_dfs: bool, if True, returns outputs as pd.DataFrame with multi-index like
                .predict() ('file','start_time','end_time'), if False, returns np.array
                [default: True]
            **dataloader_kwargs: additional keyword arguments passed to the dataloader such
                as batch_size, num_workers, etc.

        Returns: dictionary with content depending on return_values and return_dfs arguments:
            - 'label': pd.DataFrame or np.array of per-clip logits on species classes
                shape: (num_clips, num_classes)
            - 'embedding': pd.DataFrame or np.array of per-clip 1D feature vectors
                shape: (num_clips, 1536)
            - 'spatial_embedding': np.array of per-clip spatial embeddings
                shape: (num_clips, 5, 3, 1536)
            - 'custom_classifier': pd.DataFrame or np.array of per-clip logits from the
                custom classifier head, shape: (num_clips, num_custom_classes)
        """
        # create dataloader to generate batches of AudioSamples
        dataloader = self.predict_dataloader(samples, **dataloader_kwargs)

        # run inference, getting all outputs
        # avoids aggregating unrequested outputs to save memory
        results_dict = self(
            dataloader=dataloader,
            wandb_session=wandb_session,
            progress_bar=progress_bar,
            targets=targets,
        )

        # optionally put 1D outputs in DataFrames with multi-index ('file','start_time','end_time')
        # and appropriate column names
        if return_dfs:
            if "label" in results_dict:
                results_dict["label"] = pd.DataFrame(
                    data=results_dict["label"],
                    index=dataloader.dataset.dataset.label_df.index,
                    columns=self._original_classes,
                )
            if "embedding" in results_dict:
                results_dict["embedding"] = pd.DataFrame(
                    data=results_dict["embedding"],
                    index=dataloader.dataset.dataset.label_df.index,
                    columns=None,
                )
            if "custom_classifier" in results_dict:
                results_dict["custom_classifier"] = pd.DataFrame(
                    data=results_dict["custom_classifier"],
                    index=dataloader.dataset.dataset.label_df.index,
                    columns=self._custom_classes,
                )

        return results_dict

    def _check_or_get_default_embedding_layer(self, target_layer=None):
        """only allows 'embedding' or 'spatial_embedding' as target layers
        Args:
            target_layer: str or None, select from 'embedding' or 'spatial_embedding'
                If None, defaults to 'embedding

        Returns:
            str, the selected target layer
        """
        if target_layer == "spatial_embedding":
            return "spatial_embedding"
        else:
            return "embedding"

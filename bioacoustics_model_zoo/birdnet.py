from pathlib import Path
import warnings

import pandas as pd
import numpy as np
import torch

from opensoundscape.preprocess.preprocessors import (
    AudioPreprocessor,
)
from opensoundscape.preprocess.actions import AudioClipLoader, register_action_cls
from opensoundscape.ml.cnn import SpectrogramClassifier

from bioacoustics_model_zoo.utils import (
    hf_download_cached,
    AudioSampleArrayDataloader,
    collate_to_torch_tensor,
    register_bmz_model,
    require,
)
from bioacoustics_model_zoo.tensorflow_wrapper import (
    TensorFlowModelWithPytorchClassifier,
)

BIRDNET_HF_HANDLES = {
    "2.4": {
        "repo_id": "sammlapp/BirdNET_v2.4",
        # pinned commit of the HF repo: files are loaded from the cache once downloaded
        "revision": "ea9fa138d7e35a19a6e2dce28919a39045e5e4eb",
        "tflite_FP16_checkpoint": "V2.4/BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite",
        "tflite_FP32_checkpoint": "V2.4/BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite",
        "tflite_FP32_metamodel": "V2.4/geomodel_v2.4_2024_model-fp32.tflite",
        "labels": "V2.4/BirdNET_GLOBAL_6K_V2.4_Labels.txt",
        "tf_model": "V2.4/BirdNET_GLOBAL_6K_V2.4_Model",
    },
    "3.0": {
        "repo_id": "sammlapp/BirdNET-v3.0",
        # pinned commit of the HF repo: files are loaded from the cache once downloaded
        "revision": "0e0794e706d4aefbb2c9823153b1ddd21650aaac",
        "pt_checkpoint": "BirdNET+_V3.0_Global_12K_FP32.pt",
        "onnx_fp32_checkpoint": "BirdNET+_V3.0_Global_12K_FP32.onnx",
        "tflite_fp32_checkpoint": "BirdNET+_V3.0_Global_12K_FP32.tflite",
        "coreml_files": [
            "BirdNET+_V3.0_Global_12K_FP32.mlpackage/Manifest.json",
            "BirdNET+_V3.0_Global_12K_FP32.mlpackage/Data/com.apple.CoreML/model.mlmodel",
            "BirdNET+_V3.0_Global_12K_FP32.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
        ],
        "onnx_checkpoint": "BirdNET+_V3.0_Global_12K_FP16_pruned.onnx",
        "labels": "BirdNET+_V3.0_Global_12K_Labels.csv",
        "taxonomy": "BirdNET+_Taxonomy_v0.5-Nov2026.zip",
    },
}


def resample_like_birdnet(samples, sample_rate, target_sample_rate, full_clip_samples):
    """Resample one clip as the upstream `birdnet` package does (birdnet 1.6)

    `birdnet` resamples each segment separately with scipy.signal.resample (FFT).
    A full segment is resampled to exactly round(duration * target_sample_rate)
    samples; a shorter, final segment to round(len / sample_rate * target_sample_rate).

    Args:
        samples: 1-d array of one clip at `sample_rate`
        sample_rate: sample rate of `samples`
        target_sample_rate: sample rate to resample to
        full_clip_samples: (n_at_sample_rate, n_at_target_rate) for a full-length
            clip, or None if the clip length is not fixed

    Returns:
        float32 array at `target_sample_rate`
    """
    from scipy.signal import resample

    samples = np.asarray(samples, dtype=np.float32)
    if sample_rate == target_sample_rate or len(samples) == 0:
        return samples
    if full_clip_samples is not None and len(samples) == full_clip_samples[0]:
        n_out = full_clip_samples[1]
    else:
        n_out = round(len(samples) / sample_rate * target_sample_rate)
    return resample(samples, n_out).astype(np.float32)


@register_action_cls
class BirdNETClipLoader(AudioClipLoader):
    """AudioClipLoader that can also resample clips like the upstream `birdnet` package

    With params["resample_type"] == "scipy", loads each clip at the file's own sample
    rate, then resamples it with `resample_like_birdnet`. Any other resample_type
    behaves exactly like opensoundscape's AudioClipLoader.
    """

    def __call__(self, sample, **kwargs):
        params = dict(self.params, **kwargs)
        if params.get("resample_type") != "scipy":
            return super().__call__(sample, **kwargs)

        params["resample_type"] = "soxr_hq"  # unused: no resampling while loading
        offset = 0 if sample.start_time is None else sample.start_time
        audio = self.action_fn(
            sample.data,
            offset=offset,
            duration=sample.duration,
            sample_rate=None,
            **params,
        )
        target_sr = sample.sample_rate
        if target_sr is None or target_sr == audio.sample_rate:
            sample.data = audio
            return
        full = None
        if sample.duration is not None:
            full = (
                round(sample.duration * audio.sample_rate),
                round(sample.duration * target_sr),
            )
        samples = resample_like_birdnet(
            audio.samples, audio.sample_rate, target_sr, full
        )
        sample.data = audio._spawn(
            samples=samples, sample_rate=target_sr, resample_type="scipy"
        )


def _use_birdnet_clip_loader(model, resample_type):
    """Swap the model's audio loader for BirdNETClipLoader with the given resample_type"""
    loader = BirdNETClipLoader(resample_type=resample_type)
    loader.params = model.preprocessor.pipeline["load_audio"].params.copy()
    loader.params["resample_type"] = resample_type
    model.preprocessor.pipeline["load_audio"] = loader


BIRDNET3_FORMATS = ("auto", "torch", "coreml", "onnx", "tflite", "openvino")


def _resolve_birdnet3_format(format):
    """Choose the model format for `format="auto"`, or validate an explicit format

    auto: "torch" if CUDA is available; "coreml" if Apple MPS is available; otherwise
    on CPU "openvino", or "onnx" if openvino is not installed. If the package for none
    of the fast runtimes is installed, "torch" with a warning.
    """
    import importlib.util

    if format not in BIRDNET3_FORMATS:
        raise ValueError(f"format must be one of {BIRDNET3_FORMATS}, got {format!r}")
    if format != "auto":
        return format
    if torch.cuda.is_available():
        return "torch"
    if torch.backends.mps.is_available():
        candidates = [("coreml", "coremltools")]
    else:
        candidates = [("openvino", "openvino"), ("onnx", "onnxruntime")]
    for fmt, pkg in candidates:
        if importlib.util.find_spec(pkg) is not None:
            return fmt
    packages = " or ".join(pkg for _, pkg in candidates)
    warnings.warn(
        f"BirdNET_V3(format='auto'): none of the faster runtimes is installed, so the "
        f"slower PyTorch model is used. Install with: pip install {candidates[0][1]}"
        f" (needs {packages})"
    )
    return "torch"


class _NonTorchNetwork(torch.nn.Module):
    """Base for runtimes used as `BirdNET_V3.network` in place of the TorchScript model

    Called like the TorchScript model, `scores, embeddings = network(clips)`, but takes
    and returns numpy arrays (clips: float32 array of shape [batch, 96000]). It is a
    torch Module (with no parameters) only because OpenSoundscape requires it.
    """


class _ONNXRuntimeBackend(_NonTorchNetwork):
    """Runs the BirdNET V3 ONNX file with ONNX Runtime on CPU (any batch size)"""

    def __init__(self, onnx_path):
        super().__init__()
        ort = require(
            "onnxruntime", "pip install onnxruntime", needed_by="BirdNET_V3 (onnx)"
        )
        self.session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = ["predictions", "embeddings"]

    def forward(self, x):
        scores, embeddings = self.session.run(self.output_names, {self.input_name: x})
        return scores, embeddings


class _TFLiteBackend(_NonTorchNetwork):
    """Runs the BirdNET V3 TFLite model with LiteRT, one clip at a time

    The model has a fixed input of one clip, so a batch is run clip by clip.
    """

    def __init__(self, tflite_path, num_threads=1):
        super().__init__()
        tflite = require(
            "ai_edge_litert.interpreter",
            "pip install ai-edge-litert",
            needed_by="BirdNET_V3 (tflite)",
        )
        interpreter = tflite.Interpreter(
            model_path=tflite_path, num_threads=num_threads
        )
        # the stored input shape is (1, 1): resize to one 3 s clip at 32 kHz
        interpreter.resize_tensor_input(
            interpreter.get_input_details()[0]["index"], [1, 96000]
        )
        interpreter.allocate_tensors()
        self.runner = interpreter.get_signature_runner("serving_default")

    def forward(self, x):
        outs = [self.runner(x=clip[None, :]) for clip in x]
        return (
            np.concatenate([o["predictions"] for o in outs]),
            np.concatenate([o["embeddings"] for o in outs]),
        )


class _OpenVINOBackend(_NonTorchNetwork):
    """Runs the BirdNET V3 ONNX file with OpenVINO on CPU

    Two settings are needed for OpenVINO to reproduce the other runtimes (without
    them, scores are up to 0.2 off, and up to 0.87 on clipped audio):
    - float32 inference. OpenVINO's CPU default on Apple silicon is float16, which is
      too coarse for the log-spectrogram front end inside the model.
    - a fixed input shape. With a dynamic batch, OpenVINO gets the output size of
      the model's stride-2 convolutions wrong (width 10 instead of 9), which
      changes all later layers.
    A model is therefore compiled for each batch size seen (a few seconds each, cached).
    """

    def __init__(self, onnx_path):
        super().__init__()
        self.ov = require(
            "openvino", "pip install openvino", needed_by="BirdNET_V3 (openvino)"
        )
        self.core = self.ov.Core()
        self.model = self.core.read_model(onnx_path)
        self.compiled = {}  # batch size -> compiled model

    def _compiled_for(self, batch_size):
        if batch_size not in self.compiled:
            import openvino.properties.hint as hint

            model = self.model.clone()
            model.reshape([batch_size, 96000])
            self.compiled[batch_size] = self.core.compile_model(
                model, "CPU", {hint.inference_precision(): self.ov.Type.f32}
            )
        return self.compiled[batch_size]

    def forward(self, x):
        compiled = self._compiled_for(len(x))
        result = compiled(x)
        return (
            result[compiled.output("predictions")],
            result[compiled.output("embeddings")],
        )


def _assemble_mlpackage(downloaded_paths, revision):
    """Copy the downloaded .mlpackage files into a real .mlpackage folder

    CoreML cannot compile a package whose files are symlinks, which is what the
    Hugging Face cache holds. Copies once per revision, into the bmz cache.
    """
    import shutil
    from bioacoustics_model_zoo.cache import get_model_cache_dir

    files = BIRDNET_HF_HANDLES["3.0"]["coreml_files"]
    package_name = Path(files[0]).parts[0]  # "<name>.mlpackage"
    target = get_model_cache_dir("birdnet3_coreml", revision[:12]) / package_name
    for src, rel in zip(downloaded_paths, files):
        dst = target / Path(rel).relative_to(package_name)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(src, tmp)  # follows the symlink
            tmp.rename(dst)
    return str(target)


class _CoreMLBackend(_NonTorchNetwork):
    """Runs the BirdNET V3 CoreML model (CPU + Apple GPU), one clip at a time

    The model has a fixed input of one clip, so a batch is run clip by clip. It
    outputs the same scores as the PyTorch model.
    """

    def __init__(self, mlpackage_path):
        super().__init__()
        ct = require(
            "coremltools", "pip install coremltools", needed_by="BirdNET_V3 (coreml)"
        )
        self.model = ct.models.MLModel(
            mlpackage_path, compute_units=ct.ComputeUnit.CPU_AND_GPU
        )
        self.input_name = self.model.get_spec().description.input[0].name

    def forward(self, x):
        preds, embs = [], []
        for clip in x:
            out = self.model.predict({self.input_name: clip[None, :]})
            preds.append(np.asarray(out["predictions"]).reshape(1, -1))
            embs.append(np.asarray(out["embeddings"]).reshape(1, -1))
        return np.concatenate(preds).astype(np.float32), np.concatenate(embs).astype(
            np.float32
        )


@register_bmz_model
class BirdNET_V3(SpectrogramClassifier):
    """BirdNET V3 model, in PyTorch, CoreML, or OpenVINO format

    The BirdNET model is developed by the K. Lisa Yang Center for Conservation
    Bioacoustics at the Cornell Lab of Ornithology in collaboration with
    Chemnitz University of Technology. Go to https://birdnet.cornell.edu to
    learn more about the project.

    The model is published under the Apache 2.0 license with an acceptable use
    policy:
    https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md

    The model was developed by Mario Lasseck, Maximilian Eibl, Holger Klinck,
    and Stefan Kahl and is published on
    [Zenodo](https://zenodo.org/records/24362980). This implementation downloads
    the pytorch checkpoint from HugingFace Hub (sammlapp/BirdNET-v3.0). Onnx and
    tflite model formats are also provided on the Zenodo repository.

    The model is available via the BirdNET-Analyze package and application
    ([repo](https://github.com/birdnet-team/BirdNET-Analyzer)). Implementation in the
    Bioacoustic Model Zoo is intended to provide a unified API across bioacoustic
    models, with support for inference, embedding, and GPU acceleration.

    Args:
        version: version of the BirdNET model to use [default: "3.0"]
        - currently, only version "3.0" is supported; see also BirdNET_V2
        format: model file format and runtime [default: "auto"]
            - "auto": "coreml" if Apple MPS is available, "torch" if CUDA is
              available, otherwise "openvino" on CPU, or "onnx" if openvino is not
              installed. If the package needed for none of these (coremltools, or
              openvino and onnxruntime) is installed, falls back to "torch" with a
              warning.
            - "torch": TorchScript checkpoint (.pt); runs on CPU, CUDA, or MPS and is
              the only format that supports training / fine-tuning.
            - "coreml": CoreML model run on CPU + Apple GPU (requires coremltools;
              macOS only). Batches are run clip by clip.
            - "onnx": ONNX model run with ONNX Runtime on CPU (requires onnxruntime).
            - "tflite": TFLite model run with LiteRT on CPU (requires ai-edge-litert).
              Batches are run clip by clip.
            - "openvino": the ONNX model run with OpenVINO on CPU (requires openvino).
              About 1.4x faster than "onnx" on an Apple M5 CPU, with the same scores.
            All formats match PyTorch to about 2e-4 in scores (parity_tests/README.md).
            The non-torch formats are much faster than "torch" on CPU (see
            benchmarking/RESULTS.md).
        class_names: which column of the class labels to use as class names [default: "scientific_name"]
            - options: 'scientific_name', 'common_name', 'inat_id', 'ebird_code',
                'common_name_en', and more: see `self.class_df.columns` for full list
        resample_type: how audio not at the model's 32 kHz is resampled [default: "soxr_hq"]
            - "soxr_hq" (default), or any other librosa `res_type`: each clip is
              resampled with librosa, as in other OpenSoundscape-based models. soxr_hq
              is a high-quality band-limited resampler.
            - "scipy": each 3 s clip is resampled with `scipy.signal.resample` (an FFT
              resample), exactly as the upstream `birdnet` package and BirdNET-Analyzer
              3.x analysis do. Use this to reproduce their scores.
            On resampled audio the two give different scores. On 21 Xeno-canto
            recordings, sigmoid scores differed by up to 0.35 at 16 kHz (also
            for scores > 0.5), 0.17 at 22.05 kHz and 0.06 at 44.1 and 48 kHz;
            at 16 kHz one score crossed 0.5 (0.59 vs 0.23). The
            FFT resample treats each 3 s clip as periodic, which distorts the clip
            edges; soxr_hq is closer to a high-quality resample of the whole file.
            Audio already at 32 kHz is never resampled, so both give the same result.
            Tracked upstream in https://github.com/birdnet-team/BirdNET-Analyzer/issues/1116
            To change it later, set
            `model.preprocessor.pipeline["load_audio"].params["resample_type"]`.

    Methods:
        predict: generate per-class confidence scores for 3 second audio clips
        embed: generate a 1280-dim embedding feature for each 3 second audio clip
        (and others; see opensoundscape.SpectrogramClassifier documentation)
    """

    def __init__(
        self,
        version="3.0",
        class_names="scientific_name",
        resample_type="soxr_hq",
        format="auto",
    ):
        self.format = _resolve_birdnet3_format(format)
        # download model checkpoint and class labels from Hugging Face Hub
        assert version in BIRDNET_HF_HANDLES, f"Unsupported BirdNET version: {version}"
        assert (
            version[0] == "3"
        ), f"Use this class BirdNET_V3 for version 3.x and BirdNET_V2 for version 2.x. Passed version: {version}."
        handles = BIRDNET_HF_HANDLES[version]
        if self.format == "torch":
            weights_path = hf_download_cached(
                handles["repo_id"],
                handles["pt_checkpoint"],
                revision=handles["revision"],
            )
            arch = torch.jit.load(weights_path, map_location="cpu")
        elif self.format in ("onnx", "openvino", "tflite"):
            backend_cls, key = {
                "onnx": (_ONNXRuntimeBackend, "onnx_fp32_checkpoint"),
                "openvino": (_OpenVINOBackend, "onnx_fp32_checkpoint"),
                "tflite": (_TFLiteBackend, "tflite_fp32_checkpoint"),
            }[self.format]
            arch = backend_cls(
                hf_download_cached(
                    handles["repo_id"], handles[key], revision=handles["revision"]
                )
            )
        else:  # coreml
            paths = [
                hf_download_cached(handles["repo_id"], f, revision=handles["revision"])
                for f in handles["coreml_files"]
            ]
            arch = _CoreMLBackend(_assemble_mlpackage(paths, handles["revision"]))
        classes_path = hf_download_cached(
            handles["repo_id"],
            handles["labels"],
            revision=handles["revision"],
        )
        classes = pd.read_csv(classes_path)
        if class_names not in classes.columns:
            raise ValueError(
                f"class_names must be one of {list(classes.columns)}, got {class_names}"
            )
        super().__init__(
            architecture=arch,
            classes=classes[class_names].values,
            sample_duration=3,
            sample_rate=32000,
            preprocessor_cls=AudioPreprocessor,
        )
        self.class_df = classes
        self.class_outputs_key = "logits"
        _use_birdnet_clip_loader(self, resample_type)

    def _check_or_get_default_embedding_layer(self, target):
        return "embeddings"

    def generate_cams(self, *args, **kwargs):
        raise NotImplementedError(
            "CAM generation is not implemented for BirdNET V3, as the model is compiled to TorchScript"
        )

    def batch_forward(self, batch_samples, targets=("logits",), avgpool=True):
        """
        Forward pass for a batch of data

        Args:
            batch_samples: a batch of samples from a dataloader
            targets: tuple of returned items, any of: 'logits', 'embeddings'
            avgpool: Not implemented (BirdNET V3 returns global pooled embedding features)
        Returns:
            dictionary with key for each output request in `targets`
        """
        if not avgpool == True:
            raise NotImplementedError("Only avgpool=True is supported by BirdNET V3")
        if self.format == "torch":
            batch_data, _ = collate_to_torch_tensor(batch_samples)
            batch_data = batch_data.to(self.device)
        else:  # numpy arrays in and out
            batch_data = np.stack([s.data.samples for s in batch_samples]).astype(
                np.float32
            )
        logits, embeddings = self.network(batch_data)
        if self.format == "torch":
            logits, embeddings = logits.detach().cpu(), embeddings.detach().cpu()
        returns = {"logits": logits, "embeddings": embeddings}
        return {k: v for k, v in returns.items() if k in targets}


@register_bmz_model
class BirdNET_V2(TensorFlowModelWithPytorchClassifier):
    def __init__(
        self,
        version="2.4",
        tflite_path=None,
        label_path=None,
        num_tflite_threads=1,
        resample_type="soxr_hq",
    ):
        """load BirdNET global bird classification CNN

        [BirdNET](https://github.com/kahst/BirdNET-Analyzer) is shared under the CC A-NC-SA 4.0.
        Suggested Citation:
        @article{kahl2021birdnet,
            title={BirdNET: A deep learning solution for avian diversity monitoring},
            author={Kahl, Stefan and Wood, Connor M and Eibl, Maximilian and Klinck, Holger},
            journal={Ecological Informatics},
            volume={61},
            pages={101236},
            year={2021},
            publisher={Elsevier}
        }

        BirdNET Analyzer provides good api: https://github.com/kahst/BirdNET-Analyzer/blob/main/model.py
        This wrapper may be useful for those already using OpenSoundscape and looking for a consistent API

        Dependencies: ai-edge-litert or tensorflow (for tflite interpreter)

        Tensorflow can be finicky about compatible versions of packages. Contact a developer if you have trouble installing or running BirdNET.

        Args:
            version: only '2.4' is currently supported for automatic download. However,
                if you are specifying checkpoint downloads or local paths for version other than
                2.4, pass the BirdNet model version to correctly set the model.version attribute
            tflite_path: default None downloads the BirdNET FP32 model from HuggingFace,
                the checkpoint that the upstream `birdnet` package and BirdNET-Analyzer use.
                Can also be a local path to a .tflite file, e.g. the FP16 model:
                `huggingface_hub.hf_hub_download(BIRDNET_HF_HANDLES["2.4"]["repo_id"],
                BIRDNET_HF_HANDLES["2.4"]["tflite_FP16_checkpoint"],
                revision=BIRDNET_HF_HANDLES["2.4"]["revision"])`.
                FP16 scores differ from FP32 by up to about 1 logit.
            label_path: default None downloads the BirdNET labels.txt from HuggingFace.
                Can also be a local path to a .txt file
            num_tflite_threads: number of threads for TFLite interpreter
            resample_type: how audio not at the model's 48 kHz is resampled [default: "soxr_hq"]
                - "soxr_hq" (default), or any other librosa `res_type`: each clip is
                  resampled with librosa, as in other OpenSoundscape-based models. soxr_hq
                  is a high-quality band-limited resampler.
                - "scipy": each 3 s clip is resampled with `scipy.signal.resample` (an FFT
                  resample), exactly as the upstream `birdnet` package and BirdNET-Analyzer
                  3.x analysis do as of Dec 9 2026. Use this to reproduce identical scores.
                On resampled audio the two give different scores. On 21 Xeno-canto
                recordings, logits differed by up to 3.1 at 16 kHz (0.7 for
                logits > 0), 4.9 at 22.05 kHz (1.4 for logits > 0) and 0.8 at
                44.1 kHz, and the top class changed on up to half of the 3 s
                clips of a 16 kHz recording. The
                FFT resample treats each 3 s clip as periodic, which distorts the clip
                edges; soxr_hq is closer to a high-quality resample of the whole file.
                Audio already at 48 kHz is never resampled, so both give the same result.
                Tracked upstream in https://github.com/birdnet-team/BirdNET-Analyzer/issues/1116
                To change it later, set
                `model.preprocessor.pipeline["load_audio"].params["resample_type"]`.

        Note: Caching is managed by huggingface_hub

        Returns:
            model object with methods for generating predictions and embeddings

        Methods:
            predict: get per-audio-clip per-class scores in dataframe format; includes WandB logging
                (inherited from opensoundscape.SpectrogramClassifier)
            embed: make embeddings for audio data (feature vectors from penultimate layer)

        Example:
        ```
        import bioacoustics_model_zoo as bmz
        m=bmz.BirdNET_V2()
        m.predict(['test.wav'],batch_size=64) # returns dataframe of per-class scores
        m.embed(['test.wav']) # returns dataframe of embeddings
        ```
        """
        self.version = str(version)

        # only require dependencies if/when this class is used
        try:
            import ai_edge_litert.interpreter as tflite

            resolver = tflite.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        except ModuleNotFoundError as exc:
            try:
                from tensorflow import lite as tflite

                resolver = tflite.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "BirdNET_V2 requires the 'ai_edge_litert' package (or tensorflow), which is "
                    "missing from the environment. Install with: pip install ai-edge-litert"
                ) from exc

        # load class list and model from HuggingFace if not provided as local paths
        if label_path is None:
            label_path = hf_download_cached(
                repo_id=BIRDNET_HF_HANDLES[self.version]["repo_id"],
                filename=BIRDNET_HF_HANDLES[self.version]["labels"],
                revision=BIRDNET_HF_HANDLES[self.version]["revision"],
            )
        else:  # assert local path exists
            label_path = Path(label_path).resolve()
            assert label_path.exists(), f"Label path {label_path} does not exist"
        if tflite_path is None:
            tflite_path = hf_download_cached(
                repo_id=BIRDNET_HF_HANDLES[self.version]["repo_id"],
                filename=BIRDNET_HF_HANDLES[self.version]["tflite_FP32_checkpoint"],
                revision=BIRDNET_HF_HANDLES[self.version]["revision"],
            )
        else:
            tflite_path = Path(tflite_path).resolve()
            assert tflite_path.exists(), f"Model path {tflite_path} does not exist"

        # labels.txt is a single column of class names without a header
        classes = pd.read_csv(label_path, header=None)[0].values

        # initialize parent class with some default values
        # default custom classifier is one fully connected layer
        # user can create a different classifier before training
        # clf is assigned to .network and is the only part that is trained with .train(),
        # the birdnet feature extractor (self.tf_model) is frozen
        # note that this clf will have random weights
        self.embedding_size = 1024
        sample_duration = 3  # fixed input size 3 seconds for birdnet
        super().__init__(
            embedding_size=self.embedding_size,
            classes=classes,
            sample_duration=sample_duration,
            sample_rate=48000,
        )
        _use_birdnet_clip_loader(self, resample_type)

        self.tf_model = tflite.Interpreter(
            model_path=tflite_path,
            num_threads=num_tflite_threads,
            experimental_op_resolver_type=resolver,
        )
        self.tf_model.allocate_tensors()

        self.inference_dataloader_cls = AudioSampleArrayDataloader
        self.train_dataloader_cls = AudioSampleArrayDataloader

    def batch_forward(self, batch_samples, targets=(-1,), avgpool=True):
        """run forward pass on a batch of data

        Args:
            batch_samples: list of AudioSample objects
            targets: tuple of str, which outputs to return:
                - use -1 to get logits from BirdNET final layer
                - use "custom_classifier" to get logits from custom classifier head (self.network)
            avgpool: not implemented (BirdNET embeddings are already pooled)

        Returns: dictionary of outputs for each key in targets
            Note: the classification logits (-1 key) depend on `self.use_custom_classifier`:
            - if False, the final layer of the BirdNET model is used
            - if True, the custom classifier (self.network) is used
        """
        input_details = self.tf_model.get_input_details()[0]
        input_layer_idx = input_details["index"]
        output_details = self.tf_model.get_output_details()[0]

        # choose which layer should be used for embeddings
        embedding_idx = output_details["index"] - 1

        # collate AudioSamples to np array of shape [batch, length of audio signal]
        batch_data = np.array([s.data.samples for s in batch_samples], dtype=np.float32)

        # we need to reshape the format of expected input tensor for TF model to include batch dimension
        self.tf_model.resize_tensor_input(
            input_layer_idx, [len(batch_data), *batch_data[0].shape]
        )
        self.tf_model.allocate_tensors()  # memory allocation
        # send data to model
        self.tf_model.set_tensor(input_details["index"], np.float32(batch_data))
        self.tf_model.invoke()  # forward pass

        outs = {}

        batch_embeddings = self.tf_model.get_tensor(embedding_idx)
        if "embedding" in targets:
            outs["embedding"] = batch_embeddings
        if (
            self._class_outputs_key in targets
        ):  # add class logit score predictions (-1 key by default)
            outs[self._class_outputs_key] = self.tf_model.get_tensor(
                output_details["index"]
            )
        if "custom_classifier" in targets:
            # run self.network on the features from birdnet to predict using self.network
            tensors = torch.tensor(batch_embeddings).to(self.device)
            self.network.to(self.device)
            outs["custom_classifier"] = self.network(tensors).detach().cpu().numpy()

        return outs

    def _check_or_get_default_embedding_layer(self, target_layer=None):
        return "embedding"


class BirdNET(BirdNET_V2):
    """Deprecated alias for BirdNET_V2; will be removed in the next release.

    Use `BirdNET_V2` (BirdNET 2.4, TFLite) or `BirdNET_V3` (BirdNET+ 3.0, PyTorch).

    Kept as a subclass, not registered with `list_models()`, so that models saved
    as `BirdNET` with `.save()` can still be loaded.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "bioacoustics_model_zoo.BirdNET is deprecated and will be removed in the "
            "next release. Use BirdNET_V2 for the same model (BirdNET 2.4), or "
            "BirdNET_V3 for the newer BirdNET+ 3.0 model.",
            FutureWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


@register_bmz_model
class BirdNETOccurrenceModel:
    """Predict probability of bird species at week, lat, lon

    This class implements the BirdNET 2.4 meta-model. The newer BirdNET+ Geomodel
    (v4.0, 17,612 species) is implemented separately as `BirdNETGeomodel`.

    based on eBird checklist data

    adapted from BirdNET-Analyzer occurrence meta-model v2.4 on GitHub

    Args:
        version: BirdNET version to use for meta-model.
            Currently only 2.4 is supported for automatic download.
            Can specify other veresion if providing paths to local checkpoint and label files
        checkpoint_path: path to .tflite checkpoint file
        label_path: path to .txt file with class labels
        num_tflite_threads: number of threads for TFLite interpreter

    Returns:
        model object with methods for generating species probabilities and species lists

    Example:

    ```python
    from bioacoustics_model_zoo import BirdNETOccurrenceModel
    m=BirdNETOccurrenceModel()
    m.get_species_list(lat=37.419871, lon=-119.153168,week=20,threshold=.1)
    ```
    """

    def __init__(
        self,
        version="2.4",
        checkpoint_path=None,
        label_path=None,
        num_tflite_threads=1,
    ):
        # only require tensorflow if/when this class is used
        try:
            import ai_edge_litert.interpreter as tflite

            resolver = tflite.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        except ModuleNotFoundError as exc:
            try:
                from tensorflow import lite as tflite

                resolver = tflite.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "BirdNETOccurrenceModel requires the 'ai_edge_litert' package (or tensorflow), which is "
                    "missing from the environment. Install with: pip install ai-edge-litert"
                ) from exc

        self.version = str(version)

        # load class list:
        if label_path is None:
            label_path = hf_download_cached(
                repo_id=BIRDNET_HF_HANDLES[self.version]["repo_id"],
                filename=BIRDNET_HF_HANDLES[self.version]["labels"],
                revision=BIRDNET_HF_HANDLES[self.version]["revision"],
            )
        else:  # assert local path exists
            label_path = Path(label_path).resolve()
            assert label_path.exists(), f"Label path {label_path} does not exist"

        # labels.txt is a single column of class names without a header
        self.classes = pd.read_csv(label_path, header=None)[0].values

        self.scientific_names = [c.split("_")[0] for c in self.classes]
        self.common_names = [c.split("_")[1] for c in self.classes]

        # download model if URL, otherwise find it at local path:
        if checkpoint_path is None:
            model_path = hf_download_cached(
                repo_id=BIRDNET_HF_HANDLES[self.version]["repo_id"],
                filename=BIRDNET_HF_HANDLES[self.version]["tflite_FP32_metamodel"],
                revision=BIRDNET_HF_HANDLES[self.version]["revision"],
            )
        else:
            model_path = Path(checkpoint_path).resolve()
            assert model_path.exists(), f"Model path {model_path} does not exist"

        self.interpreter = tflite.Interpreter(
            model_path=model_path,
            num_threads=num_tflite_threads,
            # XNNPACK disabled, because it does not support variable inputsize anyway (ie batchsize)
            experimental_op_resolver_type=resolver,
        )
        self.interpreter.allocate_tensors()
        self.input_layer_index = self.interpreter.get_input_details()[0]["index"]
        self.output_layer_index = self.interpreter.get_output_details()[0]["index"]

    def species_probabilities(self, lat, lon, week=None):
        """Predicts the probability for each species at lat/lon/week.

        Args:
            lat: The latitude, in [-90, 90].
            lon: The longitude, in [-180, 180].
            week: The week of the year [1-48]. None (default) or -1 for year-round.
                (The model treats any week <= 0 as year-round.)

        Returns:
            An array of relative probabilities, one per class (in the order of `.classes`).
        """
        if lat is None or lon is None:
            raise ValueError(f"lat and lon are required; got lat={lat}, lon={lon}")
        # the model takes week -1 to mean year-round
        if week is None:
            week = -1

        # Prepare mdata as sample
        sample = np.expand_dims(np.array([lat, lon, week], dtype="float32"), 0)

        # Run inference
        self.interpreter.set_tensor(self.input_layer_index, sample)
        self.interpreter.invoke()

        return self.interpreter.get_tensor(self.output_layer_index)[0]

    def get_species_list(
        self,
        lat,
        lon,
        week=None,
        threshold=0.03,
    ):
        """Predicts the species list at the coordinates and week of year, based on occurrence threshold

        Predicts the species list based on the coordinates and week of year.

        Note that the probability is relative to the most common species rather than absolute occurrence rate.

        Pass lat=None and lon=None to return the full species list without filtering.

        Args:
            lat (float or None): Latitude of the location for species filtering.
                None (with lon=None) for no filtering by location.
            lon (float or None): Longitude of the location for species filtering.
                None (with lat=None) for no filtering by location.
            week (int, optional): Week of the year [1-48] for species filtering.
                Defaults to None (year-round). The value -1 is also accepted for year-round.
            threshold (float, optional): Species frequency threshold for filtering. Defaults to 0.03.

        Returns:
            A dataframe with columns: scientific_name, common_name, relative_probability,
            sorted by relative_probability (descending). With lat=lon=None, every class
            is returned in label order, with relative_probability NaN.
        """
        species_df = pd.DataFrame(
            {
                "scientific_name": self.scientific_names,
                "common_name": self.common_names,
            }
        )

        if lat is None and lon is None:
            # no location: return the entire species list, unscored
            species_df["relative_probability"] = np.nan
            return species_df
        if lat is None or lon is None:
            raise ValueError(
                "Pass both lat and lon, or neither (lat=None, lon=None) for every class; "
                f"got lat={lat}, lon={lon}"
            )

        # Make species probability prediction
        species_df["relative_probability"] = self.species_probabilities(lat, lon, week)

        # filter species to the occurrence threshold
        filtered_df = species_df[species_df["relative_probability"] >= threshold]

        # Sort by relative probability and return
        return filtered_df.sort_values(
            by="relative_probability", ascending=False
        ).reset_index(drop=True)

from pathlib import Path
import warnings

import pandas as pd
import numpy as np
import torch

from opensoundscape.preprocess.preprocessors import (
    AudioPreprocessor,
)
from opensoundscape.ml.cnn import SpectrogramClassifier

from bioacoustics_model_zoo.utils import (
    AudioSampleArrayDataloader,
    collate_to_torch_tensor,
    register_bmz_model,
)
from bioacoustics_model_zoo.tensorflow_wrapper import (
    TensorFlowModelWithPytorchClassifier,
)

BIRDNET_HF_HANDLES = {
    "2.4": {
        "repo_id": "sammlapp/BirdNET_v2.4",
        "tflite_FP16_checkpoint": "V2.4/BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite",
        "tflite_FP32_checkpoint": "V2.4/BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite",
        "tflite_FP16_metamodel": "V2.4/BirdNET_GLOBAL_6K_V2.4_MData_Model_FP16.tflite",
        "labels": "V2.4/BirdNET_GLOBAL_6K_V2.4_Labels.txt",
        "tf_model": "V2.4/BirdNET_GLOBAL_6K_V2.4_Model",
    },
    "3.0": {
        "repo_id": "sammlapp/BirdNET-v3.0",
        "pt_checkpoint": "BirdNET+_V3.0_Global_12K_FP32.pt",
        "onnx_checkpoint": "BirdNET+_V3.0_Global_12K_FP16_pruned.onnx",
        "labels": "BirdNET+_V3.0_Global_12K_Labels.csv",
        "taxonomy": "BirdNET+_Taxonomy_v0.5-Nov2026.zip",
    },
}


@register_bmz_model
class BirdNET_V3(SpectrogramClassifier):
    """BirdNET V3 model in PyTorch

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
        class_names: which column of the class labels to use as class names [default: "scientific_name"]
            - options: 'scientific_name', 'common_name', 'inat_id', 'ebird_code',
                'common_name_en', and more: see `self.class_df.columns` for full list

    Methods:
        predict: generate per-class confidence scores for 3 second audio clips
        embed: generate a 1280-dim embedding feature for each 3 second audio clip
        (and others; see opensoundscape.SpectrogramClassifier documentation)
    """

    def __init__(self, version="3.0", class_names="scientific_name"):
        # download model checkpoint and class labels from Hugging Face Hub
        import huggingface_hub

        weights_path = huggingface_hub.hf_hub_download(
            "sammlapp/BirdNET-v3.0",
            "BirdNET+_V3.0_Global_12K_FP32.pt",
        )
        classes_path = huggingface_hub.hf_hub_download(
            "sammlapp/BirdNET-v3.0",
            "BirdNET+_V3.0_Global_12K_Labels.csv",
        )
        arch = torch.jit.load(weights_path, map_location="cpu")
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
        batch_data, _ = collate_to_torch_tensor(batch_samples)
        logits, embeddings = self.network(batch_data.to(self.device))
        returns = {
            "logits": logits.detach().cpu(),
            "embeddings": embeddings.detach().cpu(),
        }
        return {k: v for k, v in returns.items() if k in targets}


@register_bmz_model
class BirdNET_V2(TensorFlowModelWithPytorchClassifier):
    def __init__(
        self,
        version="2.4",
        tflite_path=None,
        label_path=None,
        num_tflite_threads=1,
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
            tflite_path: default None downloads the BirdNET FP16 model from HuggingFace.
                Can also be a local path to a .tflite file
            label_path: default None downloads the BirdNET labels.txt from HuggingFace.
                Can also be a local path to a .txt file
            num_tflite_threads: number of threads for TFLite interpreter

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
            import huggingface_hub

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
            label_path = huggingface_hub.hf_hub_download(
                repo_id=BIRDNET_HF_HANDLES[self.version]["repo_id"],
                filename=BIRDNET_HF_HANDLES[self.version]["labels"],
            )
        else:  # assert local path exists
            label_path = Path(label_path).resolve()
            assert label_path.exists(), f"Label path {label_path} does not exist"
        if tflite_path is None:
            tflite_path = huggingface_hub.hf_hub_download(
                repo_id=BIRDNET_HF_HANDLES[self.version]["repo_id"],
                filename=BIRDNET_HF_HANDLES[self.version]["tflite_FP16_checkpoint"],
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

    based on eBird checklist data

    adapted from BirdNET-Analyzer occurrence meta-model on GitHub

    Args:
        version: BirdNET version to use for meta-model.
            Currently only 2.4 is supported for automatic download.
            Can specify other veresion if providing paths to local checkpoint and label files
        checkpoint_path: path to .tflite checkpoint file
        label_path: path to .txt file with class labels
        num_tflite_threads: number of threads for TFLite interpreter
        cache_dir: directory to cache downloaded files (uses default cache if None)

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
        cache_dir=None,
    ):
        # only require tensorflow if/when this class is used
        try:
            import ai_edge_litert.interpreter as tflite
            import huggingface_hub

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
            label_path = huggingface_hub.hf_hub_download(
                repo_id=BIRDNET_HF_HANDLES[self.version]["repo_id"],
                filename=BIRDNET_HF_HANDLES[self.version]["labels"],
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
            model_path = huggingface_hub.hf_hub_download(
                repo_id=BIRDNET_HF_HANDLES[self.version]["repo_id"],
                filename=BIRDNET_HF_HANDLES[self.version]["tflite_FP16_metamodel"],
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

    def species_probabilities(self, lat, lon, week):
        """Predicts the probability for each species at lat/lon/week.

        Args:
            lat: The latitude.
            lon: The longitude.
            week: The week of the year [1-48]. Use -1 for yearlong.

        Returns:
            A list of probabilities for all species.
        """

        # Prepare mdata as sample
        sample = np.expand_dims(np.array([lat, lon, week], dtype="float32"), 0)

        # Run inference
        self.interpreter.set_tensor(self.input_layer_index, sample)
        self.interpreter.invoke()

        return self.interpreter.get_tensor(self.output_layer_index)[0]

    def get_species_list(
        self,
        lat=-1,
        lon=-1,
        week=-1,
        threshold=0.03,
    ):
        """Predicts the species list at the coordinates and week of year, based on occurrence threshold

        Predicts the species list based on the coordinates and week of year.

        Note that the probability is relative to the most common species rather than absolute occurrence rate.

        Args:
            lat (float, optional): Latitude of the location for species filtering. Defaults to -1 (no filtering by location).
            lon (float, optional): Longitude of the location for species filtering. Defaults to -1 (no filtering by location).
            week (int, optional): Week of the year for species filtering. Defaults to -1 (no filtering by time).
            threshold (float, optional): Species frequency threshold for filtering. Defaults to 0.03.

        Returns:
            A sorted dataframe with columns: scientific_name, common_name, probability
        """
        # Make species probability prediction
        species_probs = self.species_probabilities(lat, lon, week)

        species_df = pd.DataFrame(
            {
                "scientific_name": self.scientific_names,
                "common_name": self.common_names,
                "relative_probability": species_probs,
            }
        )

        # Apply threshold
        filtered_df = species_df[species_df["relative_probability"] >= threshold]

        # Sort by relative probability and return
        return filtered_df.sort_values(
            by="relative_probability", ascending=False
        ).reset_index(drop=True)

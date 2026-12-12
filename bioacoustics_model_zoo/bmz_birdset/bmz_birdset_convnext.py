import functools

import torch
from opensoundscape import SpectrogramClassifier
from opensoundscape.ml.cnn import register_model_cls
from opensoundscape.preprocess.preprocessors import register_preprocessor_cls
from opensoundscape.preprocess.preprocessors import preprocessor_from_dict

from bioacoustics_model_zoo.bmz_birdset.birdset_preprocessing import BirdsetPreprocessor
from bioacoustics_model_zoo.utils import (
    from_pretrained_cached,
    register_bmz_model,
    require,
)
from bioacoustics_model_zoo.cache import get_model_cache_dir


@register_preprocessor_cls
class ConvNextBirdsetPreprocessor(BirdsetPreprocessor):
    """hard-code preprocessing parameters used for Birdset ConvNext XCL model"""

    def __init__(self, sample_duration=5, sample_rate=32000, overlay_df=None):
        super().__init__(
            sample_duration=sample_duration,
            sample_rate=sample_rate,
            overlay_df=overlay_df,
        )
        self.pipeline.to_spec.set(n_fft=1024, hop_length=320, power=2.0)
        self.pipeline.to_mel.set(n_mels=128, n_stft=513, sample_rate=32000)
        self.pipeline.power_to_db.set(top_db=80)
        self.pipeline.rescale.set(input_mean=-4.268, input_std=4.569)


@functools.cache
def _convnext_logits_cls():
    """Build ConvNextForImageClassificationLogits on first use

    The parent class comes from `transformers`, an optional dependency, so the
    subclass is created at use time rather than at import time.
    """
    transformers = require(
        "transformers",
        "pip install transformers torchvision",
        needed_by="BirdSetConvNeXT",
    )

    class ConvNextForImageClassificationLogits(
        transformers.ConvNextForImageClassification
    ):
        """simplfy forward call to just return logits

        parent class forward call returns object containing logits, loss, intermediate outputs
        """

        def forward(self, pixel_values=None, labels=None, **kwargs):
            # do not pass labels, so that loss is not computed
            # we compute the loss elsewhere if required
            # TODO: revisit - might be faster to allow forward to compute loss?
            return super().forward(pixel_values, labels=None, **kwargs).logits

    # make the class picklable as a module-level name (resolved by __getattr__ below)
    ConvNextForImageClassificationLogits.__module__ = __name__
    ConvNextForImageClassificationLogits.__qualname__ = (
        "ConvNextForImageClassificationLogits"
    )
    return ConvNextForImageClassificationLogits


def __getattr__(name):
    # lazily provide the transformers-based class as a module attribute
    if name == "ConvNextForImageClassificationLogits":
        return _convnext_logits_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@register_bmz_model
@register_model_cls
class BirdSetConvNeXT(SpectrogramClassifier):
    """BirdSet ConvNeXT global bird species foundation model

    > Rauch, Lukas, et al. "Birdset: A multi-task benchmark for classification in avian bioacoustics." arXiv e-prints (2024): arXiv-2403.

    BirdSet GitHub: https://github.com/DBD-research-group/BirdSet

    by default loads weights of model trained on Xeno Canto full (XCL Dataset)

    Args:
        cache_dir: optional, typically leave blank to use default caching directory
        if specified, overrides default Bioacoustics Model Zoo caching dir

    to prepare an environment run:
    ```
    conda create -n birdset python=3.10
    conda activate birdset
    pip install opensoundscape transformers torch torchvision torchaudio
    ```

    Implements standard api: .train(), .predict(), .embed(), .generate_cams(),
    .generate_samples()

    Example: predict and embed:
    ```
    import bioacoustics_model_zoo as bmz
    m=bmz.BirdSetEfficientConvNeXT()
    m.predict(['test.wav'],batch_size=64) # returns dataframe of per-class scores
    m.embed(['test.wav']) # returns dataframe of embeddings
    ```

    Example: train on different set of classes (see OpenSoundscape tutorials for details on training)
    ```
    import bioacoustics_model_zoo as bmz
    import pandas as pd

    # load pre-trained network and change output classes
    m=bmz.BirdSetEfficientConvNeXT()
    m.change_classes(['crazy_zebra_grunt','screaming_penguin'])

    # optionally, freeze feature extractor (only train final layer)
    m.freeze_feature_extractor()

    # load one-hot labels and train (index: (file,start_time,end_time))
    train_df = pd.read_csv('train_labels.csv',index_col=[0,1,2])
    val_df = pd.read_csv('val_labels.csv',index_col=[0,1,2])
    m.train(train_df, val_df,batch_size=128, num_workers=8)
    ```
    """

    def __init__(self, cache_dir=None):

        # Get cache directory for BirdSet models
        hf_cache_dir = str(get_model_cache_dir("birdset_convnext", cache_dir))

        model = from_pretrained_cached(
            _convnext_logits_cls(),
            "DBD-research-group/ConvNeXT-Base-BirdSet-XCL",
            cache_dir=hf_cache_dir,
            ignore_mismatched_sizes=True,
            # pinned commit of the HF repo: files are loaded from the cache once downloaded
            revision="136d36f4e29cb7f1b79309cc6f94a468aaa62622",
        )

        # note that this class list seems to use the Birdnet 2022 taxonomy
        # use name_conversions github repo to convert between these codes and common/scientific names
        classes = [model.config.id2label[i] for i in range(model.num_labels)]

        super().__init__(
            model,
            classes=classes,
            sample_duration=5,
            sample_rate=32000,
            preprocessor_cls=ConvNextBirdsetPreprocessor,
        )

        self.network.to(self.device)

        # define default classifier, embedding, and gradcam layers
        self.network.classifier_layer = "classifier"
        self.network.embedding_layer = "convnext.layernorm"
        self.network.cam_layer = "convnext.encoder.stages.2.layers.26"
        self.embedding_size = self.network.classifier.in_features

    @classmethod
    def load(cls, path, device=None):
        """load model from a local file path

        Args:
            path (str): local file path
            device (torch.device, optional): device to load model on
        """
        trained_model_content = torch.load(
            path, map_location=device, weights_only=False
        )
        m = cls()
        m.change_classes(trained_model_content["classes"])
        m.network.load_state_dict(trained_model_content["weights"])
        # re-apply any custom preprocessing
        m.preprocessor = preprocessor_from_dict(
            trained_model_content["preprocessor_dict"]
        )
        return m

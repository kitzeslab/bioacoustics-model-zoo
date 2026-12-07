__version__ = "0.13.4"

import torch
from bioacoustics_model_zoo import utils
from bioacoustics_model_zoo.utils import list_models, describe_models, BMZ_MODEL_LIST
from bioacoustics_model_zoo.utils import register_bmz_model
from bioacoustics_model_zoo import cache
from bioacoustics_model_zoo.cache import (
    get_default_cache_dir,
    set_default_cache_dir,
    clear_cached_model,
    clear_all_cached_models,
)

# import a sample audio file and path to that file in the top-level API
from opensoundscape import birds, birds_path

# handle optional dependencies
try:
    import tensorflow as tf
except:
    # allow use without tensorflow
    tf = None

try:
    import ai_edge_litert
except:
    # allow use without tflite
    ai_edge_litert = None

try:
    import britekit
except:
    # allow use without britekit
    britekit = None

try:
    import timm
except:
    timm = None

try:
    import torchaudio
except:
    torchaudio = None

try:
    import transformers
except:
    transformers = None

try:
    import sound_event_detection
    from sound_event_detection.models import FrameDetector
except:
    sound_event_detection = None

try:
    import batdetect2
except:
    batdetect2 = None

try:
    import safetensors
except:
    safetensors = None

# import with leading underscore to hide from torch.hub.list()
from opensoundscape import CNN as _CNN

# each function we import will be visible in bmz.utils.list_models()


class MissingTFDependency:
    """Tensorflow dependency missing! try `pip install tensorflow`"""

    def __init__(self, *args, **kwargs):
        raise ImportError(
            "Tensorflow is required to use this model and was not found in the environment"
        )


class MissingTFLiteDependency:
    """ai_edge_litert (tflite) dependency missing! try `pip install ai-edge-litert`"""

    def __init__(self, *args, **kwargs):
        raise ImportError(
            "ai_edge_litert (tflite) is required to use this model and was not found in the environment"
        )


# tflite requirement
if ai_edge_litert is None and tf is None:

    @register_bmz_model
    class BirdNET_V2(MissingTFLiteDependency):

        pass

    # deprecated alias for BirdNET_V2 (not registered)
    BirdNET = BirdNET_V2

    @register_bmz_model
    class BirdNETOccurrenceModel(MissingTFLiteDependency):

        pass

else:
    from bioacoustics_model_zoo.birdnet import (
        BirdNET,  # deprecated alias for BirdNET_V2
        BirdNET_V2,
        BirdNETOccurrenceModel,
    )
    from bioacoustics_model_zoo import perch_v2_litert
    from bioacoustics_model_zoo.perch_v2_litert import Perch2LiteRT

# tensorflow requirement
if tf is None:

    @register_bmz_model
    class SeparationModel(MissingTFDependency):
        pass

    @register_bmz_model
    class YAMNet(MissingTFDependency):
        pass

    @register_bmz_model
    class Perch(MissingTFDependency):
        pass

    @register_bmz_model
    class Perch2(MissingTFDependency):
        pass

    @register_bmz_model
    class HumpbackWhale(MissingTFDependency):
        pass

else:
    from bioacoustics_model_zoo.mixit_separation import SeparationModel
    from bioacoustics_model_zoo.yamnet import YAMNet
    from bioacoustics_model_zoo.perch import Perch
    from bioacoustics_model_zoo.perch_v2 import Perch2
    from bioacoustics_model_zoo import birdnet
    from bioacoustics_model_zoo import mixit_separation
    from bioacoustics_model_zoo import yamnet
    from bioacoustics_model_zoo import perch, perch_v2
    from bioacoustics_model_zoo.humpback_whale import HumpbackWhale
    from bioacoustics_model_zoo.multispecies_whale import MultiSpeciesWhale


# timm and torchaudio requirement
class MissingHawkearsDependency:
    """HawkEars dependency missing! try `pip install timm torchaudio`"""

    def __init__(self, *args, **kwargs):
        raise ImportError(
            "timm and torchaudio packages are required to use this model and at least one was not found in the environment"
        )


if timm is None or torchaudio is None:

    @register_bmz_model
    class HawkEars(MissingHawkearsDependency):
        pass

    @register_bmz_model
    class HawkEars_Embedding(MissingHawkearsDependency):
        pass

    @register_bmz_model
    class HawkEars_Low_Band(MissingHawkearsDependency):
        pass

    @register_bmz_model
    class HawkEars_v010(MissingHawkearsDependency):
        pass

else:
    from bioacoustics_model_zoo.bmz_hawkears.bmz_hawkears import (
        HawkEars,
        HawkEars_Embedding,
        HawkEars_Low_Band,
        HawkEars_v010,
    )
    from bioacoustics_model_zoo import bmz_hawkears


# timm and torchaudio requirement
class MissingHawkears2Dependency:
    """HawkEars dependency missing! try `pip install britekit`"""

    def __init__(self, *args, **kwargs):
        raise ImportError(
            "britekit package is required to use this model and at least one was not found in the environment"
        )


if britekit is None:

    @register_bmz_model
    class HawkEars2(MissingHawkears2Dependency):
        pass

else:
    from bioacoustics_model_zoo.bmz_hawkears.bmz_hawkears2 import HawkEars2


class MissingBirdSetDependency:
    """BirdSetConvNeXT dependency missing!

    try:
    pip install torch torchaudio torchvision transformers
    """

    def __init__(self, *args, **kwargs):
        raise ImportError(
            """BirdSetConvNeXT dependency missing!

            try:
            pip install torch torchaudio torchvision transformers
            """
        )


if transformers is None or torchaudio is None:

    @register_bmz_model
    class BirdSetConvNeXT(MissingBirdSetDependency):
        pass

    @register_bmz_model
    class BirdSetEfficientNetB1(MissingBirdSetDependency):
        pass

else:
    from bioacoustics_model_zoo import bmz_birdset
    from bioacoustics_model_zoo.bmz_birdset import (
        bmz_birdset_convnext,
        bmz_birdset_efficientnetB1,
        birdset_preprocessing,
    )
    from bioacoustics_model_zoo.bmz_birdset.bmz_birdset_convnext import BirdSetConvNeXT
    from bioacoustics_model_zoo.bmz_birdset.bmz_birdset_efficientnetB1 import (
        BirdSetEfficientNetB1,
    )


class MissingBirdCODEDependency:
    """BirdCODE dependency missing! try `pip install opensoundscape`"""

    def __init__(self, *args, **kwargs):
        raise ImportError(
            "ESP's sound-event-detection package is required to use this model and was not found in the environment. Install from github:"
            "`pip install git+https://github.com/earthspecies/sound-event-detection.git`"
        )


if sound_event_detection is None:

    @register_bmz_model
    class BirdCODE(MissingBirdCODEDependency):
        pass

else:
    from bioacoustics_model_zoo.birdcode import BirdCODE

from bioacoustics_model_zoo import rana_sierrae_cnn
from bioacoustics_model_zoo.rana_sierrae_cnn import RanaSierraeCNN
from bioacoustics_model_zoo.perch_v2_onnx import Perch2ONNX
from bioacoustics_model_zoo.birdnet_geomodel import BirdNETGeomodel
from bioacoustics_model_zoo.birdnet import BirdNET_V3

if safetensors is not None:
    from bioacoustics_model_zoo import bird_mixit
    from bioacoustics_model_zoo.bird_mixit import BirdMixIT
else:

    @register_bmz_model
    class BirdMixIT:
        """BirdMixIT dependency missing! try `pip install safetensors`"""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "safetensors package is required to use this model and was not found in the environment. "
                "Install with `pip install safetensors`"
            )


if batdetect2 is not None:
    from bioacoustics_model_zoo.bmz_bat_detect2 import BatDetect2
else:

    @register_bmz_model
    class BatDetect2:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                """batdetect2 package is required to use this model and was not found in the environment. Install with
                pip install --upgrade --pre batdetect2
                """
            )

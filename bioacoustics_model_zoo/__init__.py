__version__ = "0.14.2"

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

# Model classes are always imported, even when a model's optional dependencies
# (tensorflow, ai-edge-litert, timm, transformers, hawkears, ...) are missing:
# each model module imports its optional packages only when the model is used,
# and raises an informative ImportError then. This keeps the real classes (with
# their docstrings and signatures) visible to documentation tools and IDEs, and
# registers every model in list_models().

# import with leading underscore to hide from torch.hub.list()
from opensoundscape import CNN as _CNN

# each class decorated with @register_bmz_model is visible in bmz.utils.list_models()

# BirdNET (ai-edge-litert or tensorflow)
from bioacoustics_model_zoo import birdnet
from bioacoustics_model_zoo.birdnet import (
    BirdNET,  # deprecated alias for BirdNET_V2
    BirdNET_V2,
    BirdNET_V3,
    BirdNETOccurrenceModel,
)
from bioacoustics_model_zoo import birdnet_geomodel
from bioacoustics_model_zoo.birdnet_geomodel import BirdNETGeomodel

# Perch v2 via LiteRT (ai-edge-litert) and ONNX
from bioacoustics_model_zoo import perch_v2_litert
from bioacoustics_model_zoo.perch_v2_litert import Perch2LiteRT
from bioacoustics_model_zoo import perch_v2_onnx
from bioacoustics_model_zoo.perch_v2_onnx import Perch2ONNX

# tensorflow models
from bioacoustics_model_zoo import mixit_separation
from bioacoustics_model_zoo.mixit_separation import SeparationModel
from bioacoustics_model_zoo import yamnet
from bioacoustics_model_zoo.yamnet import YAMNet
from bioacoustics_model_zoo import perch, perch_v2
from bioacoustics_model_zoo.perch import Perch
from bioacoustics_model_zoo.perch_v2 import Perch2
from bioacoustics_model_zoo import humpback_whale
from bioacoustics_model_zoo.humpback_whale import HumpbackWhale
from bioacoustics_model_zoo import multispecies_whale
from bioacoustics_model_zoo.multispecies_whale import MultiSpeciesWhale
from bioacoustics_model_zoo import howlish
from bioacoustics_model_zoo.howlish import HOWLish

# HawkEars v1 (timm, opencv-python)
from bioacoustics_model_zoo import bmz_hawkears
from bioacoustics_model_zoo.bmz_hawkears.bmz_hawkears import (
    HawkEars,
    HawkEars_Embedding,
    HawkEars_Low_Band,
    HawkEars_v010,
)

# HawkEars v2 (hawkears)
from bioacoustics_model_zoo.bmz_hawkears.bmz_hawkears2 import HawkEars2

# BirdSet (transformers)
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

# BirdCODE (sound-event-detection, resampy)
from bioacoustics_model_zoo import birdcode
from bioacoustics_model_zoo.birdcode import BirdCODE

# Bird MixIT (safetensors)
from bioacoustics_model_zoo import bird_mixit
from bioacoustics_model_zoo.bird_mixit import BirdMixIT

# BatDetect2 (batdetect2)
from bioacoustics_model_zoo.bmz_bat_detect2 import BatDetect2

# no optional dependencies
from bioacoustics_model_zoo import rana_sierrae_cnn
from bioacoustics_model_zoo.rana_sierrae_cnn import RanaSierraeCNN

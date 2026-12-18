import warnings

from bioacoustics_model_zoo.perch_v2 import Perch2
from bioacoustics_model_zoo.utils import register_bmz_model


@register_bmz_model
class Perch2LiteRT(Perch2):
    """Deprecated: use `Perch2(format="litert")`

    Kept for one release cycle.

    Args:
        num_tflite_threads: number of threads to use for tflite inference (default: 1)
    """

    def __init__(self, num_tflite_threads=1):
        warnings.warn(
            'Perch2LiteRT is deprecated: use Perch2(format="litert", num_tflite_threads=...)',
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(format="litert", num_tflite_threads=num_tflite_threads)

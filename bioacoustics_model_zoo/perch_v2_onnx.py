import warnings

from bioacoustics_model_zoo.perch_v2 import Perch2, PERCH2_ONNX_HF_HANDLES
from bioacoustics_model_zoo.utils import register_bmz_model


@register_bmz_model
class Perch2ONNX(Perch2):
    """Deprecated: use `Perch2(format="onnx")`, which is also the default on CPU

    Kept for one release cycle. Note that it is now a `Perch2` (same preprocessing and
    outputs, but the model is no longer an OpenSoundscape `ONNXModel`).

    Args:
        headless (bool): If True, load the model without the classifier head
            for efficient embedding workflows.
        no_dft (bool): If True, load the model with DFT operation flattened for
            enhanced compatibility with ONNX runtimes that do not support DFT.
    """

    def __init__(self, headless=False, no_dft=True):
        warnings.warn(
            'Perch2ONNX is deprecated: use Perch2(format="onnx", headless=..., no_dft=...)',
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(format="onnx", headless=headless, no_dft=no_dft)

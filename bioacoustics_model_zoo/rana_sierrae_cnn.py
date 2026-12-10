from opensoundscape import CNN as _CNN
import opensoundscape
from opensoundscape.ml.cnn_architectures import resnet18
import torch
from packaging.version import Version
from bioacoustics_model_zoo.utils import register_bmz_model
import warnings


@register_bmz_model
class RanaSierraeCNN(_CNN):
    def __init__(self):
        """CNN trained to detect Rana sierrae calls

        This model has two classes 'rana_sierrae' and 'negative', and predicts
        the presence of Rana sierrae (Sierra Nevada Yellow-legged frog) calls in
        underwater audio recordings.

        Downloads the trained model weights from a public dropbox link.

        This model is described in the following publication:

        > Lapp, Sam, et al. "Aquatic Soundscape Recordings Reveal Diverse
        Vocalizations and Nocturnal Activity of an Endangered Frog." The
        American Naturalist 203.5 (2024): 618-627.

        Note: uses torch.hub, which caches files in ~/.cache/torch/hub/ by default
        rather than in the bioacoustics model zoo's cache location.

        Note 2: This model was traing with OpenSoundscape <0.13.0, which computed spectrograms
        differently than later versions. The model will produce different outputs if used with
        OpenSoundscape >=0.13.0, and performance may suffer dramatically.
        """
        # initialize resnet with random weights, since we will load pre-trained weights
        arch = resnet18(num_classes=2, weights=None)
        super().__init__(
            architecture=arch,
            classes=["rana_sierrae", "negative"],
            sample_duration=2.0,
            single_target=True,
            channels=3,
            sample_rate=None,
            # bandpass spectrograms to 300-2000 Hz
            # (opensoundscape >=0.13 only adds the bandpass action when a range is given)
            bandpass_range=(300, 2000),
        )

        # use legacy interpolation mode
        if Version(opensoundscape.__version__) >= Version("0.13.0"):
            warnings.warn(
                """This model was trained with OpenSoundscape <0.13.0, which
                computed spectrograms differently than later versions. The model
                will produce different outputs if used with OpenSoundscape
                >=0.13.0, and performance may suffer dramatically."""
            )
        else:
            self.preprocessor.pipeline.to_tensor.set(use_skimage=True)

        # modify augmentation routine parameters
        self.preprocessor.pipeline.frequency_mask.set(max_masks=5, max_width=0.1)
        self.preprocessor.pipeline.time_mask.set(max_masks=5, max_width=0.1)
        # note: the original training used add_noise(std=0.01), which has no
        # equivalent in opensoundscape >=0.13; the default adaptive_random_noise is kept

        # decrease the learning rate from the default value
        self.optimizer_params["lr"] = 0.002

        ## Load pre-trained weights ##
        dropbox_url = "https://www.dropbox.com/s/9uw1j8yvr75d1dl/BMZ0001_rana_seirrae_cnn_v1-0.model?dl=0"
        download_url = dropbox_url.replace("dropbox.com", "dl.dropboxusercontent.com")
        self.network.load_state_dict(
            torch.hub.load_state_dict_from_url(download_url, progress=False)
        )

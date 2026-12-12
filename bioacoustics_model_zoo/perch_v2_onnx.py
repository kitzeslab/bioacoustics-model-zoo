import pandas as pd
from opensoundscape import ONNXModel
from opensoundscape.preprocess.actions import Action
from bioacoustics_model_zoo.utils import (
    CenteredAudioTrim,
    hf_download_cached,
    perch_normalize,
    register_bmz_model,
)

PERCH2_ONNX_HF_HANDLES = {
    "with_classifier": {
        "repo": "justinchuby/Perch-onnx",
        # pinned commits of the HF repos: files are loaded from the cache once downloaded
        "revision": "da88bf8c37c0b3068fc706fe509f633b9fbd28c1",
        "checkpoint": "perch_v2.onnx",
        "no_dft_checkpoint": "perch_v2_no_dft.onnx",
    },
    "without_classifier": {
        "repo": "sammlapp/Perch_v2_headless",
        "revision": "7ba46c747c8704e0f39db43a5ace44445a6a6def",
        "checkpoint": "perch_v2_embedding_only.onnx",
        "no_dft_checkpoint": "perch_v2_no_dft_embedding_only.onnx",
    },
}


@register_bmz_model
class Perch2ONNX(ONNXModel):
    def __init__(self, headless=False, no_dft=True):
        """Initialize Perch V2 ONNX model, downloading checkpoint from HuggingFace

        Args:
            headless (bool): If True, load the model without the classifier head
                for efficient embedding workflows.
            no_dft (bool): If True, load the model with DFT operation flattened for
                enhanced compatibility with ONNX runtimes that do not support DFT
                operations. False is the default as it appears to be slightly more efficient.
        """
        key = "without_classifier" if headless else "with_classifier"
        checkpoint_key = "no_dft_checkpoint" if no_dft else "checkpoint"
        model_path = PERCH2_ONNX_HF_HANDLES[key][checkpoint_key]
        # download or get local cached path to model from HuggingFace Hub
        model_path = hf_download_cached(
            repo_id=PERCH2_ONNX_HF_HANDLES[key]["repo"],
            filename=model_path,
            revision=PERCH2_ONNX_HF_HANDLES[key]["revision"],
        )
        # load class list
        if headless:
            classes = []
        else:
            labels_path = hf_download_cached(
                repo_id="sammlapp/Perch_v2_headless",
                filename="labels.csv",
                revision=PERCH2_ONNX_HF_HANDLES["without_classifier"]["revision"],
            )
            classes = pd.read_csv(labels_path).values[:, 0].tolist()
        # Note: this will require onnx runtime in the environment
        super().__init__(
            onnx_model_path=model_path,
            sample_rate=32000,
            sample_duration=5.0,
            classes=classes,
            class_outputs_key="label",
        )
        self.add_channel_dim = False
        self.embedding_outputs_key = "embedding"
        self.embedding_size = 1536

        # specify preprocessing to match Perch / perch_hoplite (as in Perch2):
        # resample with librosa's polyphase resampler
        self.preprocessor.pipeline["load_audio"].params["resample_type"] = "polyphase"

        # center audio shorter than the 5 s window (librosa pad_center) rather than
        # padding at the end, for short files and the final clip with final_clip="extend"
        self.preprocessor.pipeline["trim_audio"] = CenteredAudioTrim(
            target_duration=self.preprocessor.sample_duration
        )

        # remove the mean, then peak-normalize each clip to 0.25
        normalize_action = Action(perch_normalize, peak_level=0.25)
        self.preprocessor.insert_action("normalize", normalize_action)

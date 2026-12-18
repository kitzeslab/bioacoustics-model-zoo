"""Files from the Hugging Face Hub are loaded from pinned commits, so that model
behavior only changes with a bmz release"""

import re

from bioacoustics_model_zoo.birdnet import BIRDNET_HF_HANDLES
from bioacoustics_model_zoo.birdnet_geomodel import GEOMODEL_HF_REVISION
from bioacoustics_model_zoo.perch_v2 import (
    PERCH2_COREML_HF_HANDLE,
    PERCH2_ONNX_HF_HANDLES,
)

COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


def test_handles_have_commit_hash_revisions():
    revisions = [h["revision"] for h in BIRDNET_HF_HANDLES.values()]
    revisions += [h["revision"] for h in PERCH2_ONNX_HF_HANDLES.values()]
    revisions.append(PERCH2_COREML_HF_HANDLE["revision"])
    revisions.append(GEOMODEL_HF_REVISION)
    assert all(COMMIT_HASH.fullmatch(r) for r in revisions)

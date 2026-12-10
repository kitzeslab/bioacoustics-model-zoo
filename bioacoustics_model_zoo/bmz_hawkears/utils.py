"""Checkpoint locations for the release tags of https://github.com/jhuus/HawkEars1

HawkEars1 no longer receives updates, so the checkpoints of every release tag are listed
here (read from the tags with `git ls-tree`) instead of being looked up through the
GitHub API.
"""

_REPO_RAW_URL = "https://github.com/jhuus/HawkEars1/raw/refs/tags"

_GERNET_HGNET_VOVNET_1_0_0 = ["gernet1", "hgnet1", "hgnet2", "hgnet3", "vovnet1"]
_HGNET_1_TO_6 = [f"hgnet{i}" for i in range(1, 7)]
_GERNET_HGNET_VOVNET_1_0_8 = [
    "gernet1",
    "gernet2",
    "hgnet1",
    "hgnet2",
    "vovnet1",
    "vovnet2",
]

# tag: (checkpoint stems in data/ckpt/, checkpoint stems in data/ckpt-search/)
# every tag also has data/low_band.ckpt
HAWKEARS1_CHECKPOINTS = {
    "0.1.0": ([f"hgnet{i}" for i in range(1, 6)], ["custom_efficientnet_5"]),
    "0.2.0": (["effnet1"] + [f"hgnet{i}" for i in range(1, 6)], []),
    "0.2.1": (["effnet1"] + [f"hgnet{i}" for i in range(1, 5)], []),
    **{
        f"1.0.{i}": (_GERNET_HGNET_VOVNET_1_0_0, ["effnet1"])
        for i in range(0, 6)  # 1.0.0 - 1.0.5
    },
    "1.0.6": (_HGNET_1_TO_6, ["effnet1"]),
    "1.0.7": (_HGNET_1_TO_6, ["effnet1"]),
    "1.0.7B": (_HGNET_1_TO_6, ["effnet1"]),
    "1.0.8": (_GERNET_HGNET_VOVNET_1_0_8, ["effnet1"]),
    "1.0.9": (_GERNET_HGNET_VOVNET_1_0_8, ["effnet1"]),
    "1.0.9B": (_GERNET_HGNET_VOVNET_1_0_8, ["effnet1"]),
}


def list_hawkears_checkpoints(tag, lowband=False, embedding=False):
    """download URLs of the checkpoints of a HawkEars1 release tag

    Args:
        tag: release tag of the HawkEars1 repo, a key of HAWKEARS1_CHECKPOINTS
        lowband: if True, the low-frequency (Ruffed Grouse drumming) classifier
        embedding: if True, the embedding model in data/ckpt-search/
            (otherwise, the bird species classifier ensemble in data/ckpt/)

    Returns:
        list of URLs
    """
    if tag not in HAWKEARS1_CHECKPOINTS:
        raise ValueError(
            f"Unknown HawkEars1 release tag {tag!r}. "
            f"Known tags: {list(HAWKEARS1_CHECKPOINTS)}"
        )
    ensemble, search = HAWKEARS1_CHECKPOINTS[tag]

    if lowband:  # classifier for low frequency sounds like ruffed grouse
        paths = ["data/low_band.ckpt"]
    elif embedding:  # embedding model
        if not search:
            raise ValueError(f"HawkEars1 tag {tag} has no embedding model")
        paths = [f"data/ckpt-search/{stem}.ckpt" for stem in search]
    else:  # typical bird species classifier ensemble
        paths = [f"data/ckpt/{stem}.ckpt" for stem in ensemble]

    return [f"{_REPO_RAW_URL}/{tag}/{path}" for path in paths]

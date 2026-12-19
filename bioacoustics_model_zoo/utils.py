import os
import requests
from opensoundscape.ml.dataloaders import SafeAudioDataloader
from opensoundscape.preprocess.actions import AudioTrim, register_action_cls
import numpy as np
from pathlib import Path
import torch
import hashlib
import importlib

BMZ_MODEL_LIST = []


def require(module, install_hint, needed_by=None):
    """Import and return an optional dependency, or raise an informative ImportError

    Model modules call this at use time (e.g. in a model's __init__) rather than
    importing optional packages at module level, so that every model class can be
    imported, documented, and registered even when its dependencies are missing.

    Args:
        module: name of the module to import, e.g. "tensorflow" or "timm.models"
        install_hint: shell command or instructions for installing the package
        needed_by: optional name of the model or feature that needs the package,
            used in the error message

    Returns:
        the imported module
    """
    try:
        return importlib.import_module(module)
    except ImportError as e:
        who = f"{needed_by} requires" if needed_by else "This model requires"
        raise ImportError(
            f"{who} the '{module}' package, which is missing from the environment. "
            f"Install with: {install_hint}"
        ) from e


def perch_normalize(audio, peak_level=0.25):
    """Subtract the mean, then scale so the max absolute value is `peak_level`

    Matches perch_hoplite's TaxonomyModelTF.normalize_audio, the preprocessing
    used for Perch v1 and Perch v2. Unlike opensoundscape.Audio.normalize, the
    mean (DC offset) is removed first. All-zero audio is returned unchanged.

    Args:
        audio: opensoundscape.Audio object
        peak_level: maximum absolute value of the returned samples [default: 0.25]

    Returns:
        new Audio object with normalized samples
    """
    samples = audio.samples - np.mean(audio.samples)
    peak = np.max(np.abs(samples)) if len(samples) > 0 else 0
    if peak > 0:
        samples = samples / peak * peak_level
    return audio._spawn(samples=samples)


@register_action_cls
class CenteredAudioTrim(AudioTrim):
    """AudioTrim that pads short audio with silence on both sides instead of the end

    Matches perch_hoplite's `frame_audio`, which centers audio shorter than the
    model's window (`librosa.util.pad_center`; with an odd number of padding
    samples, the extra one goes at the end). Applies to any clip shorter than
    `target_duration`: a whole file shorter than the window, or the final clip
    of a file when predicting with `final_clip="extend"`.

    Parameters are the same as AudioTrim (see opensoundscape trim_audio).
    """

    def __call__(self, sample, **kwargs):
        params = dict(self.params, **kwargs)
        audio = sample.data
        if (
            params.get("extend", True)
            and params["target_duration"] is not None
            and len(audio.samples) > 0
        ):
            padded = audio.pad_to(params["target_duration"])
            # Audio.pad builds the padding in float64; keep the input dtype
            sample.data = padded._spawn(
                samples=padded.samples.astype(audio.samples.dtype, copy=False)
            )
        # audio is now long enough, so trim_audio only trims (no end padding)
        self.action_fn(sample, **params)


def list_models():
    """return dictionary of available model names and classes"""
    global BMZ_MODEL_LIST
    return {c.__name__: c for c in BMZ_MODEL_LIST}


def describe_models():
    """return short description of each available model"""
    descriptions = {}
    for model in BMZ_MODEL_LIST:
        if model.__doc__ is not None:
            txt = model.__doc__.split("\n")[0]
        elif model.__init__ is not object.__init__ and model.__init__.__doc__:
            # skip object.__init__'s generic "Initialize self..." docstring
            txt = model.__init__.__doc__.split("\n")[0]
        else:
            txt = "no description"
        descriptions[model.__name__] = txt

    return descriptions


def register_bmz_model(model_cls):
    """add class to BMZ_MODEL_LIST

    this allows us to recreate the class when loading saved model file with load_model()
    """
    # register the model in dictionary
    BMZ_MODEL_LIST.append(model_cls)
    # return the function
    return model_cls


def download_file(url, save_dir=".", verbose=False, redownload_existing=False):
    save_path = Path(save_dir) / Path(url).name
    if Path(save_path).exists() and not redownload_existing:
        if verbose:
            print(f"File {save_path} already exists; skipping download.")
        return save_path

    if "github.com" in url:
        # format for github download url:
        # url = f"https://raw.githubusercontent.com/{github_username}/{github_repo}/master/{file_path}"
        # headers = {"Authorization": f"token {github_token}"}
        url = str(url).replace("/blob/", "/raw/")  # direct download link
    response = requests.get(url)  # , headers=headers)

    if response.status_code == 200:
        # write to a temporary name, then rename: an interrupted write must not leave
        # a partial file that later calls would treat as already downloaded
        partial_path = save_path.with_name(save_path.name + ".partial")
        with open(partial_path, "wb") as f:
            f.write(response.content)
        os.replace(partial_path, save_path)
        if verbose:
            print(f"Downloaded completed: {Path(url).name}")
    else:
        raise Exception(
            f"Failed to download file from url {url}. Status code: {response.status_code}"
        )

    return save_path


def verify_file_sha256(file_path: str, expected_sha256: str) -> bool:
    """Computes the SHA256 hash of a file and verifies it against an expected string."""
    sha256_hash = hashlib.sha256()

    # Open the file in binary read mode ('rb')
    with open(file_path, "rb") as f:
        # Read the file in 64KB blocks to prevent memory crashes on large files
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)

    # Get the hex string format of the calculated hash
    calculated_sha256 = sha256_hash.hexdigest()

    # Strip whitespace and compare case-insensitively
    return calculated_sha256.lower() == expected_sha256.strip().lower()


def download_cached_file(
    url,
    filename,
    model_name,
    model_version=None,
    cache_dir=None,
    verbose=False,
    redownload_existing=False,
    sha256=None,
):
    """Download a file to cache directory if not already cached.

    Args:
        url (str): URL to download from
        filename (str): Name to save file as (extracted from URL if None)
        model_name (str): Name of the model for cache organization
        model_version (str): Version of the model for cache organization
            - if specified, does not consider model to be cached if version mismatches
            and stores model in [cache_dir]/[model_name]/[model_version]/
            - if not specified, assumes model has not changed versions and
            stores model in [cache_dir]/[model_name]/
        cache_dir (str or Path, optional): Override cache directory
        verbose (bool): Print download messages
        redownload_existing (bool): Re-download even if file exists
        sha256 (str, optional): Expected SHA256 hash of the downloaded file
            - if file exists and hash does not match, re-downloads the file
    Returns:
        Path: Path to the cached file
    """
    from bioacoustics_model_zoo.cache import (
        get_cached_file_path,
        is_cached,
        get_model_cache_dir,
    )

    if filename is None:
        filename = Path(url).name

    cached_file_path = get_cached_file_path(
        filename=filename,
        model_name=model_name,
        model_version=model_version,
        cache_dir=cache_dir,
    )

    # Check if file already exists in cache
    if (
        is_cached(
            filename=filename,
            model_name=model_name,
            model_version=model_version,
            cache_dir=cache_dir,
        )
        and not redownload_existing
    ):
        # If sha256 is provided, verify the hash
        skip_download = verify_file_sha256(cached_file_path, sha256) if sha256 else True
        if skip_download:
            if verbose:
                print(f"File {filename} found in cache at {cached_file_path}")
            return cached_file_path
        else:
            if verbose:
                print(
                    f"File {filename} found in cache but SHA256 hash does not match. Re-downloading."
                )
            # remove the existing file with incorrect hash
            # Path(cached_file_path).unlink()

    # Download to cache directory
    model_cache_dir = get_model_cache_dir(
        model_name, model_version=model_version, cache_dir=cache_dir
    )
    downloaded_path = download_file(
        url,
        save_dir=str(model_cache_dir),
        verbose=verbose,
        redownload_existing=redownload_existing,
    )

    return Path(downloaded_path)


def hf_download_cached(repo_id, filename, **kwargs):
    """Get the local path of a Hugging Face Hub file, downloading it only if not cached

    `huggingface_hub.hf_hub_download` contacts the Hub even when the file is cached.
    Without an internet connection it retries for about 20 seconds per file before
    using the cached copy. This function checks the cache first and, if the file is
    there, does not use the internet.

    A cached file is used even if the Hub has a newer revision of it, so pass a
    pinned `revision` (a commit hash) to get predictable files: a different revision
    is a different cache entry and is downloaded when first requested.

    Args:
        repo_id (str): e.g., "owner/repo"
        filename (str): path of the file within the repo
        **kwargs: other arguments to hf_hub_download, e.g. revision

    Returns:
        str: path to the cached file
    """
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return huggingface_hub.hf_hub_download(
            repo_id=repo_id, filename=filename, local_files_only=True, **kwargs
        )
    except LocalEntryNotFoundError:
        return huggingface_hub.hf_hub_download(
            repo_id=repo_id, filename=filename, **kwargs
        )


def hf_snapshot_cached(repo_id, **kwargs):
    """Get the local path of a Hugging Face Hub repo snapshot, downloading it only if
    not cached

    Like `hf_download_cached`, but for `huggingface_hub.snapshot_download`.

    Args:
        repo_id (str): e.g., "owner/repo"
        **kwargs: other arguments to snapshot_download, e.g. revision

    Returns:
        str: path to the cached snapshot folder
    """
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return huggingface_hub.snapshot_download(
            repo_id=repo_id, local_files_only=True, **kwargs
        )
    except LocalEntryNotFoundError:
        return huggingface_hub.snapshot_download(repo_id=repo_id, **kwargs)


def from_pretrained_cached(model_cls, repo_id, **kwargs):
    """Load a `transformers` model, using the internet only if it is not cached

    Like `hf_download_cached`, uses a cached model even if the Hub has a newer one:
    pass a pinned `revision` (a commit hash) to get a predictable model.

    Args:
        model_cls: class with a transformers-style `from_pretrained` method
        repo_id (str): e.g., "owner/repo"
        **kwargs: other arguments to from_pretrained

    Returns:
        the model
    """
    try:
        return model_cls.from_pretrained(repo_id, local_files_only=True, **kwargs)
    except OSError:  # transformers raises OSError if a file is not in the cache
        return model_cls.from_pretrained(repo_id, **kwargs)


def collate_to_np_array(audio_samples):
    """
    takes list of AudioSample objects with type(sample.data)==opensoundscape.Audio
    and returns (samples, labels);
        - samples is np.array of shape [batch, length of audio signal]
        - labels is np.array of shape [batch, n_classes]
    """
    try:
        return (
            np.array([a.data.samples for a in audio_samples]),
            np.vstack([a.labels.values for a in audio_samples]),
        )
    except Exception as exc:
        raise ValueError(
            "Must pass list of AudioSample with Audio object as .data"
        ) from exc


def collate_to_torch_tensor(audio_samples):
    """
    takes list of AudioSample objects with type(sample.data)==opensoundscape.Audio
    and returns (samples, labels);
        - samples is torch.tensor of shape [batch, length of audio signal]
        - labels is torch.tensor of shape [batch, n_classes]
    """
    try:
        return (
            torch.from_numpy(np.array([a.data.samples for a in audio_samples])),
            torch.from_numpy(np.array([a.labels.values for a in audio_samples])),
        )
    except Exception as exc:
        raise ValueError(
            "Must pass list of AudioSample with Audio object as .data"
        ) from exc


class AudioSampleArrayDataloader(SafeAudioDataloader):
    def __init__(self, *args, **kwargs):
        """Load audio samples, collating to np.array of audio signals unless collate_fn is specified.

        Collate function takes list of AudioSample objects with type(.data)=opensoundscape.Audio
        and returns np.array of shape [batch, length of audio signal]

        Args:
            see SafeAudioDataloader
        """
        if not "collate_fn" in kwargs or kwargs["collate_fn"] is None:
            kwargs.update({"collate_fn": collate_to_np_array})
        super(AudioSampleArrayDataloader, self).__init__(*args, **kwargs)


class Ensemble(torch.nn.Module):
    """Ensemble of multiple models for classification

    Args:
        models: list of models to use in the ensemble
    """

    def __init__(self, models):
        super(Ensemble, self).__init__()
        self.models = models
        for i, m in enumerate(models):
            self.add_module(f"model_{i}", m)

    def forward(self, x):
        """forward pass through the ensemble, average outputs from across models"""
        outputs = [model(x) for model in self.models]
        return torch.mean(torch.stack(outputs), dim=0)


def assemble_mlpackage(downloaded_paths, files, package_name, cache_name, revision):
    """Copy downloaded .mlpackage files into a real .mlpackage folder; returns its path

    CoreML cannot compile a package whose files are symlinks, which is what the
    Hugging Face cache holds. Copies once per revision, into the bmz cache.

    Args:
        downloaded_paths: local paths of the files, in the order of `files`
        files: the files' paths relative to the .mlpackage folder
        package_name: name of the .mlpackage folder
        cache_name: name of the model's folder in the bmz cache
        revision: revision of the files (the first 12 characters name the subfolder)
    """
    import shutil
    from bioacoustics_model_zoo.cache import get_model_cache_dir

    target = get_model_cache_dir(cache_name, revision[:12]) / package_name
    for src, rel in zip(downloaded_paths, files):
        dst = target / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(src, tmp)  # follows the symlink
            tmp.rename(dst)
    return str(target)

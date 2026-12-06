"""Run HawkEars v2.x model ensembles through the HawkEars Analyzer

All inference methods (label, predict, predict_frames) run HawkEars' own
pipeline, hawkears.core.analyzer.Analyzer.run(). For each recording, it:
1. scores staggered clips with each model in the ensemble and averages the
   models' sound event detection (SED) outputs into one score per 0.25 s frame
2. runs heuristics that edit the frame scores in place. The default
   CanadaHeuristicsManager runs the low-band classifier (Ruffed Grouse and
   Spruce Grouse), then sound-alike, boost and lower-score adjustments
3. zeroes the scores of classes on the exclude list and, if a region or
   location is given, of species that are rare there
4. converts the frame scores to labels

label() returns the step 4 output. predict_frames() and predict() return the
frame scores after step 2: BMZ supplies the heuristics manager
(Analyzer._load_heuristics_manager), runs the selected heuristics, then keeps a
copy of the frame scores. If a region or lat/lon is given, classes that step 3
filters out as rare are set to NaN; the exclude list is not applied.
predict() takes the max frame score within each clip.
"""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import os
import tempfile
import threading
from typing import Literal
import warnings

import numpy as np
import pandas as pd
from opensoundscape.ml.cnn import register_model_cls
from opensoundscape.utils import generate_clip_times_df

from bioacoustics_model_zoo.utils import register_bmz_model
from bioacoustics_model_zoo.cache import get_model_cache_dir

try:
    from hawkears.core.analyzer import Analyzer
    from hawkears.heuristics.base import HeuristicsManager
except ImportError:
    # HawkEars2.__init__ raises an informative error if hawkears is missing
    Analyzer = object
    HeuristicsManager = object


class _FrameMapCapture(HeuristicsManager):
    """Run the selected heuristics on a recording's frame map, then keep a copy

    Analyzer calls process_recording() once per recording, after the ensemble
    has produced the frame map and before excluded or rare classes are zeroed.

    Args:
        analyzer: the _BMZAnalyzer that receives captured frame maps
        handler: callable(recording_path, frame_map, start_seconds) that edits
            frame_map in place, or None to apply no heuristics
    """

    def __init__(self, analyzer, handler):
        self.analyzer = analyzer
        self.handler = handler

    def process_recording(self, recording_path, frame_map, start_seconds):
        if frame_map is None:
            return
        if self.handler is not None:
            self.handler(recording_path, frame_map, start_seconds)
        if self.analyzer.capture_frame_maps:
            with self.analyzer.frame_maps_lock:
                self.analyzer.frame_maps[recording_path] = frame_map.copy()


class _BMZAnalyzer(Analyzer):
    """HawkEars Analyzer that can select heuristics and capture frame maps

    Args:
        cfg: HawkEars config. cfg.hawkears.low_band_classifier controls whether
            the low-band classifier runs.
        heuristics: if True, use the heuristics manager named in
            cfg.hawkears.heuristics_manager (by default CanadaHeuristicsManager,
            which includes the low-band classifier). If False, run only the
            low-band classifier (if enabled in cfg) and no other heuristics.
        capture_frame_maps: if True, store a copy of each recording's frame map
            in self.frame_maps, keyed by recording path. If location filtering
            is active, also store in self.occurrence_filtered a boolean array
            marking classes that HawkEars filters out as rare for that
            recording's location and date.
    """

    def __init__(self, cfg, heuristics=True, capture_frame_maps=False):
        super().__init__(cfg)
        self.heuristics = heuristics
        self.capture_frame_maps = capture_frame_maps
        self.frame_maps = {}
        self.occurrence_filtered = {}
        self.frame_maps_lock = threading.Lock()

    def _load_heuristics_manager(self, audio):
        if self.heuristics:
            manager = super()._load_heuristics_manager(audio)
            handler = None if manager is None else manager.process_recording
        elif self.cfg.hawkears.low_band_classifier:
            from britekit.core import util
            from hawkears.heuristics.canada.low_band import LowBandHeuristics

            handler = LowBandHeuristics(
                self.cfg, self.class_mgr, self.occur_mgr, audio, util.get_device()
            )
        else:
            handler = None
        return _FrameMapCapture(self, handler)

    def _update_frame_map(self, frame_map, recording_path):
        if self.capture_frame_maps and self.check_occurrence:
            # Let HawkEars decide which classes to filter: run its filter on one
            # frame of ones, then keep the changed classes that are not on the
            # exclude list (those are filtered for rarity at this location/date)
            n_classes = frame_map.shape[1]
            probe = np.ones((1, n_classes), dtype=frame_map.dtype)
            super()._update_frame_map(probe, recording_path)
            included = np.array(
                [
                    self.class_mgr.class_info_by_index(i).include
                    for i in range(n_classes)
                ]
            )
            with self.frame_maps_lock:
                self.occurrence_filtered[recording_path] = (probe[0] != 1) & included
        return super()._update_frame_map(frame_map, recording_path)


@contextmanager
def _ignore_mps_stft_warning():
    """Hide a PyTorch warning that torch.stft prints on Apple MPS devices

    On MPS, torch.stft (called by torchaudio spectrogram transforms in britekit)
    warns that "an output with one or more elements was resized". The warning
    comes from PyTorch internals and does not affect results.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="An output with one or more elements was resized",
            category=UserWarning,
        )
        yield


@contextmanager
def _britekit_device(device):
    """Select the device used by britekit during HawkEars inference

    Analyzer does not take a device: britekit chooses one with
    britekit.core.util.get_device(), which reads misc.device from britekit's
    global config (not from the HawkEars cfg passed to Analyzer). This sets the
    global misc.device for the duration of the context, then restores it.

    Args:
        device: str or torch.device (e.g. "cpu", "mps", "cuda:1"), or None to
            select a device as other bioacoustics_model_zoo / OpenSoundscape
            models do (CUDA, then MPS, then CPU)
    """
    from britekit.core.config_loader import get_config
    from opensoundscape.ml.cnn import _gpu_if_available

    if device is None:
        device = _gpu_if_available()
    device = str(device)

    bk_cfg = get_config()
    if "device" not in bk_cfg.misc:
        # TODO: remove this fallback once the hawkears2 extra requires a hawkears
        # version that depends on britekit>=2.0 (which added misc.device).
        # britekit<2.0 has only misc.force_cpu, so the only choices are "cpu"
        # or the device britekit selects automatically.
        with _britekit_force_cpu_device(bk_cfg, device):
            yield
        return

    previous = bk_cfg.misc.device
    bk_cfg.misc.device = device
    try:
        yield
    finally:
        bk_cfg.misc.device = previous


@contextmanager
def _britekit_force_cpu_device(bk_cfg, device):
    """Device selection for britekit<2.0, which has misc.force_cpu but not misc.device

    TODO: remove along with the fallback in _britekit_device
    """
    from britekit.core import util

    previous = bk_cfg.misc.force_cpu
    if device == "cpu":
        bk_cfg.misc.force_cpu = True
    else:
        bk_cfg.misc.force_cpu = False
        auto_device = util.get_device()
        # treat e.g. "cuda:0" as matching britekit's "cuda"
        if device not in (auto_device, f"{auto_device}:0"):
            bk_cfg.misc.force_cpu = previous
            raise ValueError(
                f"device={device!r} is not supported with britekit<2.0: HawkEars "
                f"inference runs on 'cpu' or on the device britekit selects "
                f"automatically ({auto_device!r}). Upgrade britekit to choose "
                "another device."
            )
    try:
        yield
    finally:
        bk_cfg.misc.force_cpu = previous


@register_bmz_model
@register_model_cls
class HawkEars2:

    _class_name_map = {
        "common": "names",
        "alpha": "codes",
        "scientific": "alt_names",
        "eBird": "alt_codes",
    }

    def __init__(self, cfg_path=None, force_redownload=False, cache_dir=None):
        """Initialize HawkEars2 with config file

        NOTE: the HawkEars models used are the ones bundled with the installed
        hawkears package version (requires hawkears>=2.3.0).

        NOTE: this implementation does not support training or generation of embeddings.

        Downloads the HawkEars2 model checkpoints to the bioacoustics_model_zoo
        cache directory if needed, and loads the HawkEars config. To use a
        custom config, save the current config, edit the file, and load it:
        ```
        from bioacoustics_model_zoo import HawkEars2
        HawkEars2().save_config("my_config.yaml")
        # edit my_config.yaml, then:
        he2 = HawkEars2(cfg_path="my_config.yaml")
        ```

        Args:
            cfg_path: str, path to config yaml file. If None, uses default config
            force_redownload: bool, if True, re-download model checkpoints even if
                they are present and current
            cache_dir: str, path to cache directory. If None, uses default cache
                directory for bioacoustics_model_zoo. Specifying a custom cache dir is
                not recommended unless you need advanced control (e.g., multi-user server).
        """
        try:
            import hawkears
        except ImportError:
            raise ImportError(
                "HawkEars2 requires the hawkears package to be installed (`pip install hawkears`)."
            )

        # currently, HawkEars model version is always the same as the installed hawkears package version
        self.version = hawkears.__version__
        print(
            f"HawkEars version: {self.version} (model version mirrors the installed hawkears package version)"
        )
        if cache_dir is None:
            cache_dir = get_model_cache_dir("hawkears2", self.version)
        self.cache_dir = Path(cache_dir)

        # install HawkEars resources and any missing or outdated model checkpoints
        from hawkears.core.initializer import initialize, is_initialized

        if force_redownload or not is_initialized(self.cache_dir):
            initialize(self.cache_dir, force=force_redownload)

        # load config; if cfg_path=None, uses default config file in package
        self.cfg = hawkears.core.config_loader.get_config(
            cfg_path=cfg_path, data_root=Path(cache_dir)
        )
        self.cfg.infer.label_field = "names"  # default to common names

    def save_config(self, path):
        """Save the current config to a YAML file"""
        from omegaconf import OmegaConf

        with open(path, "w") as f:
            OmegaConf.save(self.cfg, f)

    @property
    def classes(self):
        """return list of class names, matching the current label_field setting (common/alpha/scientific/eBird)"""
        return self._class_names(self.cfg)

    @staticmethod
    def _class_names(cfg):
        """Class names in model output order, using cfg.infer.label_field"""
        from hawkears.core.class_manager import ClassManager

        name_type = cfg.infer.label_field[:-1]  # remove trailing 's'
        return [getattr(c, name_type) for c in ClassManager(cfg).all_classes()]

    def set_class_name_type(
        self, name_type: Literal["common", "alpha", "scientific", "eBird"]
    ):
        """Select common/scientific/alpha/eBird as output class names

        Outputs such as clip predictions and species detection labels will use the selected
        naming convention for species names. The default is "common" (common names).

        Args:
            name_type: str, one of "common", "alpha", "scientific", "eBird"
        """
        self.cfg.infer.label_field = self._class_name_map[name_type]

    @property
    def frame_len(self):
        """duration in seconds of one frame of predict_frames() output"""
        return 1 / self.cfg.train.sed_fps

    def _inference_cfg(
        self,
        include_lowband_classifier,
        batch_size=None,
        num_workers=None,
        max_models=None,
        class_names=None,
    ):
        """Copy self.cfg and apply per-call settings"""
        cfg = deepcopy(self.cfg)
        cfg.hawkears.low_band_classifier = include_lowband_classifier
        if batch_size is not None:
            # spectrograms per forward pass (britekit BaseModel.predict)
            cfg.infer.block_size = batch_size
        if num_workers is not None:
            # Analyzer threads; each thread processes different recordings
            cfg.infer.num_threads = max(1, num_workers)
        if max_models is not None:
            cfg.infer.max_models = max_models
        if cfg.infer.max_models is None:
            # Analyzer requires an integer to choose clip offsets; None means all models
            cfg.infer.max_models = len(list(Path(cfg.misc.ckpt_folder).glob("*.ckpt")))
        if class_names is not None:
            cfg.infer.label_field = self._class_name_map[class_names]
        return cfg

    @staticmethod
    def _validate_files(files):
        """Return a list of audio file paths as str; accepts one path or a list"""
        if isinstance(files, (str, Path)):
            files = [files]
        # Analyzer.run normalizes recording paths with str(Path(path))
        files = [str(Path(f)) for f in files]
        for f in files:
            if Path(f).is_dir():
                raise ValueError(f"Expected audio files, got a folder: {f}")
            if not Path(f).is_file():
                raise FileNotFoundError(f"Audio file not found: {f}")
        return files

    @staticmethod
    def _set_location(cfg, region=None, lat=None, lon=None):
        """Set location used for HawkEars occurrence (rarity) filtering"""
        if region is not None:
            cfg.hawkears.region = region
        if lat is not None:
            cfg.hawkears.latitude = lat
        if lon is not None:
            cfg.hawkears.longitude = lon

    @staticmethod
    def _check_region(analyzer, region):
        """Raise ValueError if region is not in the HawkEars occurrence database"""
        if region is None:
            return
        from hawkears.core.occurrence_manager import OccurrenceManager

        om = OccurrenceManager(analyzer.cfg, analyzer.class_mgr, [])
        if not om._region_has_data(region):
            raise ValueError(
                f"Region {region} is not included in HawkEars occurrence database "
                "and cannot be used to filter detections."
            )

    @staticmethod
    def _run_analyzer(analyzer, files, output_path, **kwargs):
        """Run the Analyzer on an explicit list of audio files"""
        # input_path only sets the root for output names and file lists
        input_root = os.path.commonpath([str(Path(f).resolve().parent) for f in files])
        return analyzer.run(
            input_root,
            output_path,
            rtypes=[],
            start_seconds=0,
            recording_paths_override=files,
            **kwargs,
        )

    def _run_frame_maps(
        self,
        files,
        cfg,
        heuristics,
        progress_bar,
        device,
        date=None,
        region=None,
        lat=None,
        lon=None,
    ):
        """Run the Analyzer and return (ordered recording paths, {path: frame map})

        If a location is given, classes HawkEars filters out as rare for the
        recording's location and date are set to NaN.
        """
        files = self._validate_files(files)
        self._set_location(cfg, region, lat, lon)
        analyzer = _BMZAnalyzer(cfg, heuristics=heuristics, capture_frame_maps=True)
        self._check_region(analyzer, region)
        with (
            tempfile.TemporaryDirectory() as output_path,
            _britekit_device(cfg.misc.get("device") if device is None else device),
            _ignore_mps_stft_warning(),
        ):
            # rtypes=[]: no label files; output_path only receives a manifest
            self._run_analyzer(
                analyzer, files, output_path, date=date, quiet=not progress_bar
            )

        missing = [p for p in files if p not in analyzer.frame_maps]
        if missing:
            warnings.warn(
                f"HawkEars produced no scores for {len(missing)} file(s), which are "
                f"omitted from the output (failed to load or too short): {missing}"
            )
        frame_maps = analyzer.frame_maps
        for path, filtered in analyzer.occurrence_filtered.items():
            if path in frame_maps:
                frame_maps[path][:, filtered] = np.nan
        return files, frame_maps

    def label(
        self,
        files,
        threshold=None,
        num_workers=None,
        batch_size=None,
        max_models=None,
        class_names=None,
        date=None,
        region=None,
        lat=None,
        lon=None,
        heuristics=True,
        include_lowband_classifier=True,
        device=None,
        progress_bar=True,
    ):
        """Generate time-bounded species labels for audio files

        Runs the full HawkEars pipeline (Analyzer.run): ensemble frame scores,
        heuristics, exclusion of classes on the exclude list, region and date
        filtering, then conversion of frame scores to labels.
        By contrast, predict() and predict_frames() return frame or clip scores
        without applying the exclude list, and apply region/date filtering only
        if a location is given.

        All settings come from self.cfg unless overridden by arguments. Settings not
        exposed in arguments can be modified directly in the configuration dictionary.

        Args:
            files: str or Path to an audio file, or a list of audio file paths
            threshold: float, minimum score threshold for a frame to be
                considered a positive detection
                - scores below the threshold will result in nothing being
                  returned for that species and time window
            num_workers: int, number of threads; each thread loads its own copy
                of the ensemble and processes different files. If None, uses config
            batch_size: int, number of spectrograms per model forward pass. If None, uses config
            max_models: int, maximum number of models to use for inference. If None, uses config
            class_names: str, one of "common", "alpha", "scientific", "eBird" to
                select which class names to use in output
            date (str, optional): Date as YYYYMMDD, MMDD, or 'file'. Specifying
                'file' extracts the date from the file name.
            region (str, optional): eBird region code, e.g. 'CA-AB' for Alberta. Use as an alternative to latitude/longitude.
                - Note that only a subset of regions are supported by HawkEars occurrence db
            lat (float, optional): Latitude. Used for location-based species filtering from the HawkEars occurrence db.
            lon (float, optional): Longitude. Used for location-based species filtering from the HawkEars occurrence db.
            heuristics: bool, if True (default) apply score post-processing using the heuristics manager from the
                config (CanadaHeuristicsManager by default). If False, apply only
                the low-band classifier, if include_lowband_classifier is True
            include_lowband_classifier: bool, whether to also use the low-band
                model for Ruffed Grouse and Spruce Grouse detection
            device: str or torch.device for inference, e.g. "cpu", "mps",
                "cuda", or "cuda:1". If None, uses cfg.misc.device; if that is
                also None, selects CUDA, then MPS, then CPU, as other
                bioacoustics_model_zoo models do
            progress_bar: bool, whether to show a progress bar

        Returns:
            pd.DataFrame with columns file, start_time, end_time, class, score
        """
        files = self._validate_files(files)
        cfg = self._inference_cfg(
            include_lowband_classifier,
            batch_size=batch_size,
            num_workers=num_workers,
            max_models=max_models,
            class_names=class_names,
        )
        if threshold is not None:
            cfg.infer.min_score = threshold
        self._set_location(cfg, region, lat, lon)

        analyzer = _BMZAnalyzer(cfg, heuristics=heuristics, capture_frame_maps=False)
        self._check_region(analyzer, region)

        with (
            tempfile.TemporaryDirectory() as tmp,
            _britekit_device(cfg.misc.get("device") if device is None else device),
            _ignore_mps_stft_warning(),
        ):
            # analyzer saves outputs in analyzer.result_dataframes
            self._run_analyzer(
                analyzer,
                files,
                tmp,
                date=date,
                quiet=not progress_bar,
                return_results=True,
            )

        # aggregate results from analyzer into output dataframe
        columns = ["file", "start_time", "end_time", "class", "score"]
        all_results = []
        for f, df in analyzer.result_dataframes:
            df = df.rename(columns={"name": "class"})
            df["file"] = str(f)
            all_results.append(df[columns])
        if not all_results:
            return pd.DataFrame(columns=columns)
        return pd.concat(all_results, ignore_index=True)

    def predict_frames(
        self,
        files,
        batch_size=None,
        num_workers=None,
        max_models=None,
        date=None,
        region=None,
        lat=None,
        lon=None,
        heuristics=False,
        include_lowband_classifier=True,
        device=None,
        progress_bar=True,
    ):
        """Generate species scores on 0.25 s frames, as computed by HawkEars

        Runs HawkEars' Analyzer and returns each recording's frame scores
        after heuristics. The exclude list is not applied. If a location is
        given, classes HawkEars filters out as rare there have NaN scores.


        All settings come from self.cfg unless overridden by arguments. Settings not
        exposed in arguments can be modified directly in the configuration dictionary.

        Args:
            files: str or Path to an audio file, or a list of audio file paths
            batch_size: int, number of spectrograms per model forward pass. If None, uses config
            num_workers: int, number of threads; each thread loads its own copy
                of the ensemble and processes different files. If None, uses config
            max_models: int, maximum number of models to use for inference. If None, uses config
            date (str, optional): Date as YYYYMMDD, MMDD, or 'file' (extract the
                date from each file name). Used only with region or lat/lon.
            region (str, optional): eBird region code, e.g. 'CA-AB' for Alberta,
                as an alternative to lat/lon. Only a subset of regions are
                supported by the HawkEars occurrence database.
            lat (float, optional): Latitude, used with lon.
            lon (float, optional): Longitude, used with lat.
                If region or lat/lon is given, classes that HawkEars filters out
                as rare for that location (and date, if given) have NaN scores.
                By default no location filtering is applied.
            heuristics: bool, if True apply the heuristics manager from the config
                (CanadaHeuristicsManager by default). If False (default), apply
                only the low-band classifier, if include_lowband_classifier is True
            include_lowband_classifier: bool, whether to use the low-band model
                for Ruffed Grouse and Spruce Grouse (max of the main and low-band scores)
            device: str or torch.device for inference, e.g. "cpu", "mps",
                "cuda", or "cuda:1". If None, uses cfg.misc.device; if that is
                also None, selects CUDA, then MPS, then CPU, as other
                bioacoustics_model_zoo models do
            progress_bar: bool, whether to show a progress bar

        Returns:
            pd.DataFrame with one row per frame, a multi-index of file,
            start_time, end_time, and one column of scores per class
        """
        cfg = self._inference_cfg(
            include_lowband_classifier,
            batch_size=batch_size,
            num_workers=num_workers,
            max_models=max_models,
        )
        paths, frame_maps = self._run_frame_maps(
            files,
            cfg,
            heuristics,
            progress_bar,
            device,
            date=date,
            region=region,
            lat=lat,
            lon=lon,
        )
        class_names = self._class_names(cfg)
        frame_len = 1 / cfg.train.sed_fps

        dfs = []
        for path in paths:
            if path not in frame_maps:
                continue
            frame_map = frame_maps[path]
            start_times = np.arange(frame_map.shape[0]) * frame_len
            index = pd.MultiIndex.from_arrays(
                [[path] * len(start_times), start_times, start_times + frame_len],
                names=["file", "start_time", "end_time"],
            )
            dfs.append(pd.DataFrame(frame_map, index=index, columns=class_names))
        return self._concat(dfs, class_names)

    def predict(
        self,
        files,
        batch_size=None,
        num_workers=None,
        clip_overlap=None,
        overlap_fraction=None,
        clip_step=None,
        final_clip="extend",
        max_models=None,
        date=None,
        region=None,
        lat=None,
        lon=None,
        heuristics=False,
        include_lowband_classifier=True,
        device=None,
        progress_bar=True,
    ):
        """Generate species scores on fixed-length clips across all audio

        Each clip's score for a class is the maximum of that class's HawkEars
        frame scores (see predict_frames()) within the clip. HawkEars computes
        frame scores by averaging staggered clips from each ensembled model, so
        clip scores do not depend on how the audio is divided into clips here.

        Clips are cfg.audio.spec_duration (3 s) long. The exclude list is not
        applied. If a location is given, classes HawkEars filters out as rare
        there have NaN scores.


        All settings come from self.cfg unless overridden by arguments. Settings not
        exposed in arguments can be modified directly in the configuration dictionary.

        Args:
            files: str or Path to an audio file, or a list of audio file paths
            batch_size: int, number of spectrograms per model forward pass. If None, uses config
            num_workers: int, number of threads; each thread loads its own copy
                of the ensemble and processes different files. If None, uses config
            clip_overlap, overlap_fraction, clip_step, final_clip: control how
                audio is divided into clips, as in
                opensoundscape.SpectrogramClassifier.predict(). Default: no
                overlap, and the final clip is extended past the end of the audio
            max_models: int, maximum number of models to use for inference. If None, uses config
            date (str, optional): Date as YYYYMMDD, MMDD, or 'file' (extract the
                date from each file name). Used only with region or lat/lon.
            region (str, optional): eBird region code, e.g. 'CA-AB' for Alberta,
                as an alternative to lat/lon. Only a subset of regions are
                supported by the HawkEars occurrence database.
            lat (float, optional): Latitude, used with lon.
            lon (float, optional): Longitude, used with lat.
                If region or lat/lon is given, classes that HawkEars filters out
                as rare for that location (and date, if given) have NaN scores.
                By default no location filtering is applied.
            heuristics: bool, if True apply the heuristics manager from the config
                (CanadaHeuristicsManager by default). If False (default), apply
                only the low-band classifier, if include_lowband_classifier is True
            include_lowband_classifier: bool, whether to use the low-band model
                for Ruffed Grouse and Spruce Grouse (max of the main and low-band scores)
            device: str or torch.device for inference, e.g. "cpu", "mps",
                "cuda", or "cuda:1". If None, uses cfg.misc.device; if that is
                also None, selects CUDA, then MPS, then CPU, as other
                bioacoustics_model_zoo models do
            progress_bar: bool, whether to show a progress bar

        Returns:
            pd.DataFrame with one row per clip, a multi-index of file,
            start_time, end_time, and one column of scores per class
        """
        import librosa

        cfg = self._inference_cfg(
            include_lowband_classifier,
            batch_size=batch_size,
            num_workers=num_workers,
            max_models=max_models,
        )
        paths, frame_maps = self._run_frame_maps(
            files,
            cfg,
            heuristics,
            progress_bar,
            device,
            date=date,
            region=region,
            lat=lat,
            lon=lon,
        )
        class_names = self._class_names(cfg)
        fps = cfg.train.sed_fps

        dfs = []
        for path in paths:
            if path not in frame_maps:
                continue
            frame_map = frame_maps[path]
            clip_times = generate_clip_times_df(
                full_duration=librosa.get_duration(path=path),
                clip_duration=cfg.audio.spec_duration,
                clip_overlap=clip_overlap,
                overlap_fraction=overlap_fraction,
                clip_step=clip_step,
                final_clip=final_clip,
            )
            starts = clip_times["start_time"].to_numpy()
            ends = clip_times["end_time"].to_numpy()
            # frame i covers [i / fps, (i + 1) / fps)
            first = np.floor(starts * fps + 1e-6).astype(int)
            last = np.ceil(ends * fps - 1e-6).astype(int)
            keep = (first < frame_map.shape[0]) & (last > first)
            scores = (
                np.stack(
                    [
                        frame_map[f:l].max(axis=0)
                        for f, l in zip(first[keep], last[keep])
                    ]
                )
                if keep.any()
                else np.zeros((0, len(class_names)), dtype=np.float32)
            )
            index = pd.MultiIndex.from_arrays(
                [[path] * int(keep.sum()), starts[keep], ends[keep]],
                names=["file", "start_time", "end_time"],
            )
            dfs.append(pd.DataFrame(scores, index=index, columns=class_names))
        return self._concat(dfs, class_names)

    @staticmethod
    def _concat(dfs, class_names):
        if dfs:
            return pd.concat(dfs)
        index = pd.MultiIndex.from_arrays(
            [[], [], []], names=["file", "start_time", "end_time"]
        )
        return pd.DataFrame(columns=class_names, index=index, dtype=np.float32)

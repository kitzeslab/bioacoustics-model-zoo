# Changelog

Notable changes to the Bioacoustics Model Zoo. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Documented

- `HawkEars2` on `device="cpu"` is about 7x faster when `openvino` is installed
  (`pip install openvino`): the upstream britekit predictor then runs the ONNX models
  bundled with the HawkEars download through OpenVINO. No BMZ code change; scores match
  PyTorch to within 0.005. See `benchmarking/RESULTS.md`.

### Changed

- **`Perch2` has a new `format` argument, and by default (`format="auto"`) no longer
  always runs TensorFlow.** `"auto"` picks the fastest runtime: on CPU ONNX Runtime
  (`pip install onnxruntime`; 171x vs 42x real time on an Apple M5, scores within 1.3e-4
  of TensorFlow), else TensorFlow, else LiteRT; with CUDA (or `device="cuda"`) TensorFlow;
  an explicit `version=` selects TensorFlow. Formats: `"tensorflow"` (`device` still selects
  the CPU or GPU Kaggle checkpoint), `"onnx"` (with `headless=` and `no_dft=`), `"litert"`
  (`num_tflite_threads=`) and `"coreml"` (`coreml_path=`; only the `label` and `embedding`
  outputs, logits within 0.03 of TensorFlow; auto uses it on Apple MPS when coremltools is installed). Code that relied on the TensorFlow default should pass `format="tensorflow"`
  (`Perch2.ebird_codes` is only set for TensorFlow). `Perch2.tf_model` now holds the runtime
  backend rather than the SavedModel (for tensorflow: `.tf_model.saved_model`). Only the outputs requested in
  `targets` are computed.
  `Perch2ONNX` and `Perch2LiteRT` are deprecated (they warn, and are now `Perch2` subclasses
  with the same preprocessing, outputs and classes; `Perch2ONNX` is no longer an OpenSoundscape
  `ONNXModel`, so it has no `.ort_session`) and will be removed after one release.

- **`BirdNET_V3` has a new `format` argument, and by default (`format="auto"`) no
  longer always runs the PyTorch model.** `"auto"` uses the CoreML model when Apple MPS
  is available (`pip install coremltools`), PyTorch when CUDA is available, and on CPU the
  ONNX model with OpenVINO (`pip install openvino`), or with ONNX Runtime
  (`pip install onnxruntime`) if openvino is not installed; if none of these packages is
  installed it falls back to PyTorch with a warning. Formats: `"torch"` (the only one that supports
  training, and the only one that uses the `device` setting), `"coreml"`, `"onnx"`,
  `"tflite"` (`pip install ai-edge-litert`) and `"openvino"` (`pip install openvino`).
  On an Apple M5 CPU, 30 min of audio takes 17.1 s with ONNX Runtime, 12.2 s with
  OpenVINO and 14.5 s with TFLite, vs 150.6 s with PyTorch; CoreML takes 4.8 s
  (see `benchmarking/RESULTS.md`). All formats match PyTorch to about 2e-4 in
  scores (`parity_tests/README.md`). OpenVINO needs float32 precision and a fixed input shape to
  do so, which BMZ sets (with OpenVINO's defaults on Apple silicon scores were up to
  0.2 off, and up to 0.87 on clipped audio). The model files are loaded from a newer pinned
  commit of `sammlapp/BirdNET-v3.0` (the PyTorch checkpoint and labels are unchanged).

- **`BirdNETGeomodel` now loads BirdNET+ Geomodel V4.0 by default, and has a new
  API.** V4.0 scores 17,612 species of the BirdNET taxonomy (V3.0.3: 12,314) and its
  scores follow encounter rates (a score of 0.1 is about 0.3% of eBird checklists);
  V3 scored anything ever recorded nearby close to 1. BMZ runs the release's
  TorchScript export, so `onnxruntime` is no longer needed (except for
  `version="3.0.3"`, still available). Scores match the geomodel repository's
  `predict.py` to within 4e-6.
  - `geo(lat, lon, week=None)` now returns every species' score, unfiltered: a
    DataFrame with one row per query (indexed by lat, lon, week) and one column per
    species (`geo.classes`, scientific names). lat, lon and week can be arrays, and
    are scored in one pass. It used to return a filtered, sorted species list.
  - New `get_species_list(lat, lon, week=None, threshold=0.1)` returns that list:
    columns species_id, scientific_name, common_name, probability, sorted. 0.1 is
    the BirdNET team's recommended threshold for V4.0 (the old `min_probability`
    default was 0.05). Arrays of lat/lon/week give a list of DataFrames;
    `lat=None, lon=None` gives every species with probability NaN.
  - `week=None` (the default), -1 or 0 now means year-round: the maximum score over
    the 48 weeks, as in the geomodel's `predict.py`. Previously the week was passed
    to the model as given, and a V4.0 model reads week -1 or 0 as week 47 or 48.
  - lat, lon and week are checked: lat in [-90, 90], lon in [-180, 180], week 1-48
    (or None, -1, 0).
  - The species id column is now `species_id` (was `ebird_code`; the ids are
    BirdNET ids in V4.0 and GBIF taxon keys in V3.0.3, not eBird codes).
  - New `checkpoint_path` and `label_path` arguments, for a local TorchScript `.pt`
    or `.onnx` file.
  - `BirdNETGeomodel` is now registered, so it appears in `list_models()`.
- **`BirdNETOccurrenceModel` now uses the current BirdNET 2.4 occurrence (meta)
  model.** BMZ used to download BirdNET-Analyzer's original 2.4 meta-model from
  June 2023. BirdNET-Analyzer replaced that model in January 2024 with a retrained,
  larger network but kept the 2.4 version number. BMZ now downloads the FP32 file that the
  upstream `birdnet` package and BirdNET-Analyzer 3.x use, and its scores match
  upstream exactly. Results from a default `BirdNETOccurrenceModel()` will change:
  scores differed by up to 0.9994, and species lists at the default threshold of
  0.03 differed (for example 119 vs 132 species at Ithaca, NY in week 20, and 200
  vs 255 year-round).
- **`BirdNETOccurrenceModel.get_species_list()`: `lat` and `lon` are now required, and
  `week` defaults to `None` (year-round).** Pass `lat=None, lon=None` to get every
  class without thresholding (relative_probability is NaN), as BirdNET-Analyzer 2.x
  did with -1/-1. Previously lat, lon and week defaulted to -1, which ran the model
  at latitude -1, longitude -1 (a point in the Gulf of Guinea) and filtered by those
  scores. `week=-1` is still accepted for year-round.

- **`BirdNET_V2` now loads the FP32 TFLite checkpoint by default, instead of FP16.**
  FP32 is the checkpoint that the upstream `birdnet` package and BirdNET-Analyzer
  use, so BMZ's default scores now match theirs. Predictions and embeddings from a
  default `BirdNET_V2()` will change: on the same audio, the FP16 and FP32
  checkpoints differ by up to about 1.2 logits (about 0.3 in embeddings), which can
  reorder the top-ranked classes. Previously saved FP16 outputs won't exactly match
  new ones.

  To keep the old behavior, pass the FP16 checkpoint explicitly:

  ```python
  import huggingface_hub
  import bioacoustics_model_zoo as bmz
  from bioacoustics_model_zoo.birdnet import BIRDNET_HF_HANDLES

  handle = BIRDNET_HF_HANDLES["2.4"]
  fp16_path = huggingface_hub.hf_hub_download(
      handle["repo_id"], handle["tflite_FP16_checkpoint"]
  )
  model = bmz.BirdNET_V2(tflite_path=fp16_path)
  ```

  The FP32 file is about twice the size of the FP16 file. `BirdNETOccurrenceModel`
  (the location/date meta-model) is unchanged.

- **`Perch` and `Perch2` now pad short audio on both sides, centering it in the
  5 s window, instead of padding at the end.** This matches `perch_hoplite`, which
  centers a file shorter than one window (`librosa.util.pad_center`). It changes
  two cases: files shorter than 5 s, and the final partial clip of any file (with
  the default `final_clip="extend"`). For a 0.2 s file, end padding changed Perch
  v1 logits by up to 9.2 (0.66 in sigmoid score, with a different top class) and
  Perch v2 logits by up to 4.1 (0.69 in sigmoid score); BMZ now matches upstream
  exactly. Scores for full 5 s clips are unchanged. Training is affected too: the
  same centering applies when clips are prepared for training. To restore end
  padding:

  ```python
  from opensoundscape.preprocess.actions import AudioTrim

  model = bmz.Perch2()
  model.preprocessor.pipeline["trim_audio"] = AudioTrim(
      **model.preprocessor.pipeline["trim_audio"].params
  )
  ```

- **`Perch2LiteRT` and `Perch2ONNX` now preprocess audio like `Perch2` and
  `perch_hoplite`.** Both center audio shorter than the 5 s window (and the final
  partial clip) instead of padding at the end, as `Perch` and `Perch2` now do.
  `Perch2ONNX` also resamples with librosa's polyphase resampler instead of
  OpenSoundscape's default `soxr_hq`. Before, `Perch2ONNX` embeddings differed
  from `perch_hoplite` by up to 0.37 on a 0.2 s file and 0.04 on 44.1 and 48 kHz
  audio. Logits from both now agree with `perch_hoplite` within 1.4e-4 at 32 kHz
  and 6.6e-3 at 22.05 kHz. Both models' outputs change for short files and final
  clips, and `Perch2ONNX` outputs also change for audio that isn't at 32 kHz. To
  restore end padding, replace
  `model.preprocessor.pipeline["trim_audio"]` with `AudioTrim` as shown for
  `Perch2` above; to restore the old `Perch2ONNX` resampler, set
  `model.preprocessor.pipeline["load_audio"].params["resample_type"] = "soxr_hq"`.

- **`HawkEars`, `HawkEars_Low_Band`, `HawkEars_Embedding` and `HawkEars_v010`
  now compute scores like upstream HawkEars1 at the requested release tag.**
  Before, every version used a mel spectrogram power of 1.0, the same
  low-band spectrogram (which matched no tag exactly), and the mean of the
  networks' logits. Each of these
  now follows the tag (see `hawkears1_inference_settings`):
  - Mel spectrogram power at inference: 0.85 up to 1.0.6, 0.75 for 1.0.7 and
    0.7 for 1.0.8 and later. Upstream trains with 1.0 but infers with these.
  - Ensemble score: the model output is now the logit of upstream's score.
    Upstream averages per-network sigmoid scores, Platt-scaled from 1.0.4 on,
    and raises the average to the power 0.6 before 1.0.4. A sigmoid of BMZ's
    output therefore gives upstream's score, before upstream's species
    heuristics and filters, which BMZ does not apply.
  - Low-band model: the spectrogram (STFT window, frequency band, resizing) and
    the output activation (softmax up to 1.0.7, Platt-scaled sigmoid from
    1.0.8) match each tag.

  Scores from every HawkEars model change. Scores match upstream within 1e-3 on
  full 3 s clips of native-rate, 44.1 kHz and 48 kHz audio, and within 0.04 on
  22.05 kHz audio. The final partial clip differs by up to 0.05, because
  upstream pads it differently. Embeddings change only through the mel power.

  Training is unaffected: `change_classes`/`recreate_clf` set
  `model.network.calibrate = False`, so a retrained ensemble outputs the mean
  of its networks' logits, as before. `HawkEars` supports tags 1.0.0 to 1.0.9
  (plus 1.0.7B and 1.0.9B).

- **`BatDetect2` now processes 0.5 s clips by default (`sample_duration=0.5`),
  instead of 10 s**, as upstream `batdetect2` does. Preprocessing normalizes over
  the whole clip, so detections and scores change: on 1.5 s of bat calls, 45
  detections above 0.3 instead of 37. `predict()` now returns one row per 0.5 s.
  Pass `sample_duration=10` for the old clip length.
- **`BatDetect2` now resamples audio with `resample_type="polyphase"`**
  (`scipy.signal.resample_poly`), as upstream `batdetect2` does, instead of
  OpenSoundscape's default, soxr_hq. Scores change slightly for audio not at
  256 kHz: on 384 kHz bat recordings, by up to 0.005. With this and the new
  default clip length, detections match upstream's `process_files` to within
  2e-6 in score on mono bat recordings.

- **`YAMNet` now returns the same frames as Google's original YAMNet, with correct
  start times.** `predict()`, `embed()` and `generate_logmelspecs()` return
  different rows:
  - Start times are now seconds from the start of each file. Previously they were
    wrong for every file after the first in a call, and for clips given as a
    DataFrame with start and end times. **Re-run any saved results from these.**
  - Files and clips are no longer padded to 60 s, so silent frames after the end
    of the audio are no longer returned: a 10 s file gives 21 rows, not 124.
    Averages over a file's rows will change.
  - Files longer than `input_duration` (60 s) no longer miss the frame across each
    60 s boundary, or cut short the one before it (score changes up to 0.05).
  - Clips longer than `input_duration` are scored in full, not truncated.
  - A file or clip that fails to load gives one row of NaN under its own name.
    Previously it gave scores of silence under the first file's name.
  - `input_duration` must be at least 0.975 s.
- **`YAMNet` now resamples audio with `resample_type="kaiser_best"` (resampy)**, as
  Google's YAMNet code does, instead of soxr_hq, and reproduces its scores to
  within 1e-4. Scores and embeddings change for audio not at 16 kHz: on our test
  recordings, scores by up to 0.13, and the top class in up to 3 of 21 frames.
  `YAMNet(resample_type="soxr_hq")` gives the previous resampling. YAMNet now requires
  `resampy`, which the `tensorflow` extra installs. Don't mix embeddings from before
  and after this change; retrain classifiers fit on the old ones.

- **HawkEars no longer calls the GitHub API to find checkpoints.** Each
  `HawkEars(...)` made three unauthenticated GitHub API calls, even when its
  checkpoints were cached. GitHub allows 60 such calls per hour, so loading
  models repeatedly could hit the limit. The checkpoint files of every
  HawkEars1 release tag are now listed in
  `bmz_hawkears.utils.HAWKEARS1_CHECKPOINTS`. An unknown `version` now raises
  a `ValueError` that lists the known tags.

### Added

- **`resample_type` argument for `BirdNET_V2` and `BirdNET_V3`.** The default,
  `"soxr_hq"`, is unchanged. `resample_type="scipy"` resamples each 3 s clip
  with `scipy.signal.resample`, exactly as the upstream `birdnet` package and
  BirdNET-Analyzer 3.x analysis do, and reproduces their scores to within
  numerical noise (2e-5 logits) on every test recording.

  The two resamplers only differ for audio that is not already at the model's
  sample rate (48 kHz for BirdNET 2.4, 32 kHz for BirdNET 3.0), and the
  difference can be large. On 21 Xeno-canto recordings at 16, 22.05, 44.1 and
  48 kHz:
  - BirdNET 2.4: logits differ by up to 3.1 at 16 kHz (0.7 on logits above 0),
    4.9 at 22.05 kHz (1.4 on logits above 0) and 0.8 at 44.1 kHz; sigmoid
    scores by up to 0.11. The top class changed on up to half of the 3 s clips
    of a 16 kHz recording.
  - BirdNET 3.0: sigmoid scores differ by up to 0.35 at 16 kHz (also on scores
    above 0.5; one score was 0.59 with soxr_hq and 0.23 with scipy), 0.17 at
    22.05 kHz and 0.06 at 44.1 and 48 kHz.

  The FFT resample treats each clip as periodic and is the
  less accurate of the two, so `"soxr_hq"` stays the default. Use `"scipy"`
  when you need results that match BirdNET-Analyzer. The discrepancy is
  tracked upstream in
  [BirdNET-Analyzer#1116](https://github.com/birdnet-team/BirdNET-Analyzer/issues/1116).

  ```python
  model = bmz.BirdNET_V3(resample_type="scipy")
  # or, on an existing model:
  model.preprocessor.pipeline["load_audio"].params["resample_type"] = "scipy"
  ```

- Parity test comparing BMZ with the original implementation for BirdNET 2.4
  (`parity_tests/test_birdnet_v2_parity.py`, against the `birdnet` package).
  See `parity_tests/README.md`.
- Parity test comparing BMZ with the original implementation for Perch v1
  (`parity_tests/test_perch_v1_parity.py`, against `perch_hoplite`).
- Parity tests now also run on corner-case audio: a 0.2 s file, digital
  silence, stereo, clipped 16-bit audio and a 37 kHz file. Each run prints a
  table of score differences on the logit and sigmoid scales, over all scores
  and over scores above 0.5.

- Parity test comparing the HawkEars1 models with the upstream repository at
  tags 0.1.0, 1.0.3, 1.0.5, 1.0.7 and 1.0.8
  (`parity_tests/test_hawkears1_parity.py`; needs a clone of HawkEars1 given
  as `HAWKEARS1_REPO`).
- Parity tests comparing `Perch2LiteRT` and `Perch2ONNX` (all four checkpoints)
  with `perch_hoplite` (`parity_tests/test_perch_v2_litert_parity.py` and
  `parity_tests/test_perch_v2_onnx_parity.py`).
- Parity test comparing `SeparationModel` with Google's `process_wav.py`
  (`parity_tests/test_separation_model_parity.py`; needs a clone of
  google-research/sound-separation given as `SOUND_SEPARATION_REPO`). Separated
  audio is identical for the 4- and 8-source checkpoints.
- Parity test comparing `BirdSetConvNeXT` and `BirdSetEfficientNetB1` with
  BirdSet's own inference wrappers (`parity_tests/test_birdset_parity.py`;
  needs a clone of BirdSet given as `BIRDSET_REPO`). Full clips match to
  float32 precision on every test recording.
- `Perch2ONNX` is now registered, so it appears in `bmz.list_models()`.

### Fixed

- **`YAMNet.predict()` dropped files that fail to load** instead of returning NaN
  scores for them, since opensoundscape 0.13.5 drops invalid samples by default.
  The dataloader now keeps them, so a failed file again gets one row of NaN.
- **Models from the Hugging Face Hub no longer contact it once their files are
  cached** (`BirdNET_V2`, `BirdNET_V3`, `BirdNETOccurrenceModel`, `BirdNETGeomodel`,
  `BirdCODE`, `BirdMixIT`, `Perch2ONNX`, `Perch2LiteRT`, `BirdSetConvNeXT`,
  `BirdSetEfficientNetB1`). Offline, they took about 20 extra seconds per file to load.
  If a file is updated on the Hub, the cached copy is now used until it is deleted
  from the cache. To keep updates predictable, `BirdNET_V3`, `BirdNETGeomodel`
  and `BirdCODE` now load files from a pinned commit of their Hub repo (like
  `BirdMixIT`), rather than the latest one; so do `BirdNET_V2`,
  `BirdNETOccurrenceModel`, `Perch2ONNX`, `Perch2LiteRT` and the BirdSet models. A new
  release of the zoo bumps the pins.
  `BirdCODE(version=...)` still accepts another revision. Perch (v1) and YAMNet,
  which use `kagglehub` with a versioned handle, already load offline once cached.
- An interrupted download no longer leaves a partial file that is later used as if it
  were complete (files downloaded from a URL, e.g. HawkEars).
- **`BatDetect2.predict()` raised a `ValueError` if any clip had no detections**,
  such as a trailing clip of a few milliseconds. Such clips now score 0.
- **`MultiSpeciesWhale` now classifies the center of each 5 s window, as upstream
  does.** BMZ passed the first 128 of 161 spectrogram frames to the classifier;
  the model's own `score` function uses the center 128. Scores, embeddings and
  the returned spectrogram will change (on test audio, by up to 6.4 logits).
  Custom classifiers trained on the old embeddings should be retrained.
- **`Perch2LiteRT.forward()` raised a `TypeError` on every call.** Its
  `return_values` argument is renamed to `targets`, matching `Perch2.forward()`.
- **HawkEars models saved with `.save()` (the default, `pickle=False`) now
  reload correctly with `.load()`.** Before, `load()`:
  - failed on recent torch, which loads with `weights_only=True` by default;
  - rebuilt the default model (version 1.0.8, standard ensemble), so files from
    other versions failed to load and low-band files raised
    `NotImplementedError`;
  - always replaced the classifier heads, which turned off score calibration
    even when the classes were unchanged;
  - discarded changes to the preprocessor.

  `save()` now also stores the HawkEars version, the model type and config,
  and whether scores are calibrated. `HawkEarsSpec` now saves its settings as
  plain values instead of pickled torchaudio transforms. `load()` rebuilds the
  saved model type and version, and replaces the heads only if the classes
  changed. It also restores the saved preprocessor, including changes to it,
  and takes `device`, `unpickle` and `__init__` arguments such as
  `cache_dir`. Files saved before this change load with the default
  arguments and preprocessor, with a warning. Pass e.g. `version="1.0.7"` to
  `load()` for those.

### Removed

- `BirdNETGeomodel.batched_predict()`. Pass arrays of lat, lon and week to
  `geo(lat, lon, week)` or `geo.get_species_list(lat, lon, week)` instead.
- The `cache_dir` argument of `BirdNETOccurrenceModel`, which was never used:
  downloads are cached by `huggingface_hub`. Passing it now raises a
  `TypeError`; drop the argument.
- The `PyGithub` dependency, now unused.
- Unused fields of the HawkEars config (`hawkears_base_config.Audio`):
  `mel_scale`, `choose_channel`, `check_seconds`, `low_band_win_length`,
  `low_band_min_audio_freq`, `low_band_max_audio_freq` and `low_band_scale`.
  They had no effect; the low-band settings now depend on the release tag.

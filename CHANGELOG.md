# Changelog

Notable changes to the Bioacoustics Model Zoo. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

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

### Added

- **`resample_type` argument for `BirdNET_V2` and `BirdNET_V3`.** The default,
  `"soxr_hq"`, is unchanged. `resample_type="scipy"` resamples each 3 s clip
  with `scipy.signal.resample`, exactly as the upstream `birdnet` package and
  BirdNET-Analyzer 3.x analysis do, and reproduces their scores to within
  numerical noise (2e-5 logits) on every test recording.

  The two resamplers only differ for audio that is not already at the model's
  sample rate (48 kHz for BirdNET 2.4, 32 kHz for BirdNET 3.0), and the
  difference can be large. On 22.05 kHz audio, scores differ by up to 1.0 logit
  for BirdNET 2.4 and up to 0.08 in sigmoid score (0.2 logits on scores above
  0.5) for BirdNET 3.0. The FFT resample treats each clip as periodic and is the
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

### Removed

- The `cache_dir` argument of `BirdNETOccurrenceModel`, which was never used:
  downloads are cached by `huggingface_hub`. Passing it now raises a
  `TypeError`; drop the argument.

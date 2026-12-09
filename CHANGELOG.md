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

- Parity tests comparing `Perch2LiteRT` and `Perch2ONNX` (all four checkpoints)
  with `perch_hoplite` (`parity_tests/test_perch_v2_litert_parity.py` and
  `parity_tests/test_perch_v2_onnx_parity.py`).
- `Perch2ONNX` is now registered, so it appears in `bmz.list_models()`.

### Fixed

- **`Perch2LiteRT.forward()` raised a `TypeError` on every call.** Its
  `return_values` argument is renamed to `targets`, matching `Perch2.forward()`.

### Removed

- The `cache_dir` argument of `BirdNETOccurrenceModel`, which was never used:
  downloads are cached by `huggingface_hub`. Passing it now raises a
  `TypeError`; drop the argument.

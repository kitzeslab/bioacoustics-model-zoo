# Source-parity tests

These tests check that a Bioacoustics Model Zoo (BMZ) model gives the same
numbers as the model's original (upstream) implementation. Each test runs the
BMZ model and the upstream code on the same audio and compares scores, logits
and embeddings.

They are for developers. They are not part of CI. Run them by hand:

- when adding a model to the zoo,
- after changing a model's preprocessing or inference code,
- after upgrading the upstream package or a model checkpoint.

The tests in `tests/` check that BMZ works. These tests check that it is
correct: a model can run without errors and still differ from the original,
for example by preprocessing audio differently 
(spectrogram settings and audio normalization are common culprits).

## Running

Each test file needs its upstream package installed, in the same environment
as BMZ and the model's own BMZ dependencies. A test module whose upstream
package is missing is skipped.

| Test file | BMZ model | Upstream reference | Install | Differences (max \|BMZ − upstream\|) |
|---|---|---|---|---|
| `test_birdnet_v3_parity.py` | `BirdNET_V3` | [`birdnet`](https://github.com/birdnet-team/birdnet) (PyTorch backend) | `pip install birdnet` | With `resample_type="scipy"`: ≤ 1e-4 logits everywhere. Default soxr_hq on resampled audio: 0.08 sigmoid (22.05 kHz test file); on Xeno-canto 0.35 sigmoid at 16 kHz, 0.17 at 22.05 kHz |
| `test_perch_v2_parity.py` | `Perch2` | [`perch_hoplite`](https://github.com/google-research/perch-hoplite) | `pip install perch-hoplite` (also needs `tensorflow`) | Native rate: 6e-6 logits. Resampled: up to 6.5e-3 logits (22.05 kHz; BMZ resamples per clip). 0.2 s file and silence identical |
| `test_hawkears2_parity.py` | `HawkEars2` | [`hawkears`](https://github.com/jhuus/HawkEars) `analyze()` | none beyond BMZ's `hawkears2` extra | None: 0 for labels, frame and clip scores on every recording |
| `test_bird_mixit_parity.py` | `BirdMixIT` | Google's bird MixIT TF checkpoints via BMZ `SeparationModel` | `tensorflow`, `safetensors`, and the TF checkpoints in `resources/bird_mixit_model_checkpoints/` (see module docstring) | 1.1e-6 in separated audio (2.3e-5 on clipped input, the same relative error) |
| `test_birdnet_v2_parity.py` | `BirdNET_V2` | [`birdnet`](https://github.com/birdnet-team/birdnet) (TFLite backend; what BirdNET-Analyzer 3.x runs) | `pip install birdnet` | With `resample_type="scipy"`: 2e-5 logits everywhere. Default soxr_hq on resampled audio: 1.0 logit (22.05 kHz test file); on Xeno-canto 4.9 logits at 22.05 kHz and 3.1 at 16 kHz, top class changes |
| `test_perch_v2_litert_parity.py` | `Perch2LiteRT` | [`perch_hoplite`](https://github.com/google-research/perch-hoplite) (Kaggle SavedModel) | `pip install perch-hoplite ai-edge-litert` (also needs `tensorflow`) | Native rate: 1.4e-4 logits (2e-4 on the 0.2 s file and silence). Resampled: up to 6.5e-3 logits (22.05 kHz; BMZ resamples per clip) |
| `test_perch_v2_onnx_parity.py` | `Perch2ONNX` (all 4 checkpoints: dft/no_dft, with/without classifier) | [`perch_hoplite`](https://github.com/google-research/perch-hoplite) (Kaggle SavedModel) | `pip install perch-hoplite onnxruntime` (also needs `tensorflow`) | Native rate: 1.4e-4 logits, all checkpoints. Resampled: up to 6.6e-3 logits (22.05 kHz; BMZ resamples per clip) |
| `test_perch_v1_parity.py` | `Perch` (versions 8 and 4) | [`perch_hoplite`](https://github.com/google-research/perch-hoplite) | `pip install perch-hoplite` (also needs `tensorflow`) | Native rate: 5e-5 logits. Resampled: up to 5e-3 logits. 0.2 s file and silence identical |
| `test_hawkears1_parity.py` | `HawkEars`, `HawkEars_Low_Band`, `HawkEars_Embedding`, `HawkEars_v010` | [HawkEars1](https://github.com/jhuus/HawkEars1) repository code at each tested tag (`analyze.py` inference path) | a clone of HawkEars1, given as `HAWKEARS1_REPO=/path/to/HawkEars1`, and `pytorch-lightning` | Full clips: 2.1e-4 in scores at 32, 44.1 and 48 kHz, 2.8e-2 at 22.05 kHz. Clips past the end of the file: up to 3.5e-2 |
| `test_birdcode_parity.py` | `BirdCODE` | [`sound_event_detection`](https://github.com/earthspecies/sound-event-detection) `FrameDetector.run()` | none beyond BMZ's BirdCODE requirement | Native rate: 4e-6 in frame scores. Resampled: up to 2.2e-3 (BMZ resamples per clip) |
| `test_birdnet_occurrence_parity.py` | `BirdNETOccurrenceModel` | [`birdnet`](https://github.com/birdnet-team/birdnet) geo model 2.4 (TFLite; what BirdNET-Analyzer 3.x runs) | `pip install birdnet` | None: 0 in scores on every query; species lists identical. No audio: compares (lat, lon, week) queries |
| `test_birdnet_geomodel_parity.py` | `BirdNETGeomodel` (V4.0; TorchScript, and ONNX via `checkpoint_path`) | [geomodel](https://github.com/birdnet-team/geomodel) `predict.py` at tag v4.0, on the release `FP32.pt` checkpoint | a clone of geomodel, given as `GEOMODEL_REPO=/path/to/geomodel` | None: 3.2e-6 in scores (TorchScript), 2.4e-6 (ONNX); species lists at 0.1 identical. No audio: compares (lat, lon, week) queries |
| `test_birdset_parity.py` | `BirdSetConvNeXT`, `BirdSetEfficientNetB1` | [BirdSet](https://github.com/DBD-research-group/BirdSet) `ConvNextBirdSet` / `EfficientNetBirdSet` (`preprocess()` then forward, per 5 s clip, as BirdSet's inference tutorial) | a clone of BirdSet, given as `BIRDSET_REPO=/path/to/BirdSet` (the test loads only the inference files from it; the `birdset` package itself does not import on Python ≥ 3.11) | Full clips: 1.3e-5 logits, embeddings 3e-7 relative (ConvNeXT identical), every recording. Trailing partial clip of resampled files: ConvNeXT 0.049 logits at 22.05 kHz, 0.004 at 44.1/48 kHz; none on scores > 0.5 |
| `test_batdetect2_parity.py` | `BatDetect2` | [`batdetect2`](https://github.com/macaodha/batdetect2) 2.x `BatDetect2API.process_files()` | `pip install --pre --upgrade batdetect2`; downloads upstream's example bat recordings from GitHub | Same detections on bat recordings, 1.7e-6 in scores. Bird recordings (almost nothing in the 10–120 kHz band): 0.011 in detection scores, 0.048 in clip scores. With `sample_duration=10`, matches upstream `process_audio()` |
| `test_separation_model_parity.py` | `SeparationModel` (4 and 8 sources) | Google's [sound-separation](https://github.com/google-research/sound-separation) `process_wav.py` and `inference.py` | `tensorflow`, the TF checkpoints (as for `test_bird_mixit_parity.py`), and a clone of sound-separation, given as `SOUND_SEPARATION_REPO=/path/to/sound-separation` | None: 0 in separated audio on every recording; 1 LSB in the written 16-bit WAVs |
| `test_whale_parity.py` | `HumpbackWhale`, `MultiSpeciesWhale` | the Kaggle SavedModels' own `score` signature, on the whole file | none beyond BMZ's requirements (`tensorflow`, `kagglehub`) | HumpbackWhale: 6e-5 logits. MultiSpeciesWhale: 1.1e-4 logits. No score > 0.5 on the test audio (no whales) |
| `test_howlish_parity.py` | `HOWLish` | the authors' [detection pipeline](https://github.com/CamposRF/HOWLish/tree/84954ba347de99f544357c6e54b45d178501326f/detection_pipeline) v1.0.0 (`vggish_input.py` and the scoring steps of `HOWLish_pipeline.py`), on BMZ's frozen graph | a clone of HOWLish, given as `HOWLISH_REPO=/path/to/HOWLish`, and `pip install resampy` (also needs `tensorflow`); optional: the authors' toy dataset as `HOWLISH_TOY_DATA` | Test audio: 6e-6 (1.9e-5 at 48 kHz, resampling). Toy recordings (wolf howls): within 1e-5 except examples that start one sample early, up to 0.066 (0.022 after the moving average). Same examples and start times |
| `test_yamnet_parity.py` | `YAMNet` | the original [YAMNet code](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) and `yamnet.h5` weights | a clone of tensorflow/models with `yamnet.h5` downloaded into it, given as `YAMNET_REPO=/path/to/models` (see module docstring), and `pip install tf_keras resampy` (also needs `tensorflow`, `kagglehub`) | None beyond floating point: 8e-5 scores (1e-5 except in the last frame at 44.1 kHz). Same frames and start times |

### Models without a parity test yet

None. `RanaSierraeCNN` needs none: the BMZ copy is its original release.

Run all parity tests, or one model's:

```bash
pytest parity_tests -v
pytest parity_tests/test_perch_v2_parity.py -v
```

The first run downloads checkpoints for both BMZ and upstream; the upstream
packages keep their own copies.

## What is compared

All audio comes from `tests/data/birds_10s.wav` (32 kHz, mono, about 10 s).
`conftest.py` derives these versions of it, each parametrized as a separate
test case:

| Key | Purpose |
|---|---|
| `native_32k` | the original file; no resampling for 32 kHz models |
| `resampled_48k`, `resampled_44k1` | downsampling path |
| `resampled_22k05` | upsampling path |
| `dc_offset` | original plus a constant 0.02; exercises normalization and DC removal |
| `short_0s2` | 0.2 s (from 0.8 s, the loudest part): shorter than any model's clip, so it is padded |
| `silence` | 5 s of digital silence (all zeros) at 32 kHz |
| `stereo` | 2 channels: the original, and the original at half amplitude delayed 0.25 s |
| `clipped` | amplified so about 2% of samples clip at ±1, written as 16-bit PCM |
| `nonstandard_37k` | resampled to 37 kHz, a rate no model uses |

The last five are the corner cases, listed in `conftest.CORNER_CASES`. Every
parity test runs on them where they apply (`test_bird_mixit_parity.py` feeds
waveforms, so stereo and sample rate don't apply there). The other derived
files are written as 32-bit float WAV, so no quantization noise is added.

## Score-difference report

Each test passes its scores to `conftest.record_score_diffs`, and pytest prints
a table at the end of the run with, for every model and recording, the max
|BMZ − upstream| difference:

- on the logit scale and on the sigmoid scale (whichever the model doesn't
  output is computed from the other; for models that output probabilities,
  logits come from probabilities clipped to [1e-7, 1 − 1e-7], so the
  all-scores logit difference is dominated by scores near 0 and is noisy);
- over all scores, and over the "positive" scores only (`pos`): those where
  either side has logit > 0, i.e. sigmoid > 0.5, the scores a user acts on.
  `NaN` means no score was positive.

Each test module checks, where it applies:

1. **Same weights and classes.** For example, the checkpoint file hash or
   model version and the class list.
2. **Same segmentation.** Clip start times match.
3. **Same values.** Element-wise absolute tolerance on scores or logits and on
   embeddings, using `assert_allclose_report`. On failure it reports the
   largest difference, where it occurs and what fraction of elements are out
   of tolerance.
4. **Same ranking.** The top-k classes of every clip are identical and in the
   same order (`assert_same_top_k`).

## Tolerances

Tolerances are set per test case from measured differences, with some
headroom. Each module's docstring records the measured agreement and the
package versions it was measured with. Update it when re-measuring.

On audio at the model's native sample rate, the only differences should be
floating-point noise. Resampled audio may differ more, because BMZ
(OpenSoundscape) and the upstream code often use different resamplers, or
resample each clip rather than the whole file. Where a tolerance is loose,
the module explains why.

A failure means one of three things:

- **BMZ diverges from upstream**, such as a missing preprocessing step. Fix
  BMZ.
- **Upstream changed**, for example a new package version. Check upstream's
  changelog, then fix BMZ or update the tolerance and docstring.
- **A known, accepted difference grew**, such as resampling. Re-measure, and
  update the tolerance and docstring.

Don't loosen a tolerance only to make a test pass: first find out why the
numbers differ.

## Known differences

Differences that are intentional are listed in each module's docstring, and
the tests compare only what both implementations produce. For example,
`Perch2` keeps the trailing partial clip (zero-padded on both sides), but `perch_hoplite`
drops it, so only the shared clips are compared.

Differences found so far (details and numbers in each module's docstring):

| Model | Difference | Size | Status |
|---|---|---|---|
| `BirdNET_V2`, `BirdNET_V3` | Resampler: BMZ default soxr_hq per clip; upstream `birdnet` scipy FFT per 3 s segment | Test file at 22.05 kHz: V2 up to 1.0 logit (0.17 on positive scores), V3 0.08 sigmoid (0.04 on scores > 0.5). 21 Xeno-canto recordings (IDs in the test docstrings): V2 up to 4.9 logits at 22.05 kHz and 3.1 at 16 kHz (1.4 on positive scores), top class changes; V3 up to 0.35 sigmoid at 16 kHz, also on scores > 0.5 | `resample_type="scipy"` reproduces upstream exactly; [BirdNET-Analyzer#1116](https://github.com/birdnet-team/BirdNET-Analyzer/issues/1116) |
| `Perch`, `Perch2` | Files shorter than 5 s: `perch_hoplite` centers them in the window, BMZ padded at the end | 0.2 s file: v1 up to 9.2 logits (0.66 sigmoid, top class changes); v2 4.1 logits (0.69 sigmoid) | fixed: BMZ now centers short files and the final partial clip; identical |
| `Perch`, `Perch2` | Stereo: `perch_hoplite` cannot process it (runs out of memory); BMZ mixes to mono | n/a | upstream limitation; tests give upstream the mono mix |
| `Perch`, `Perch2` | Silence: `perch_hoplite` normalization leaves all-zero windows uninitialized | matched in our runs | upstream bug; not a BMZ issue |
| `Perch2LiteRT`, `Perch2ONNX` | Short files and final clip padded at the end, not centered; `Perch2ONNX` also resampled with soxr_hq instead of polyphase | ONNX embeddings up to 0.37 (0.2 s file), 0.04 (44.1/48 kHz) | fixed: same preprocessing as `Perch2`; logits within 1.4e-4 at 32 kHz |
| `BirdNETOccurrenceModel` | Checkpoint: BMZ downloaded BirdNET-Analyzer's original 2.4 meta-model (June 2023); Analyzer replaced it in January 2024 without a version bump, and upstream `birdnet` uses the FP32 version of the newer model | Scores up to 0.9994; at threshold 0.03, Ithaca week 20 gave 119 vs 132 species, the poles 13 vs 43 | fixed: BMZ downloads upstream's FP32 file; identical |
| `BirdNETOccurrenceModel` | No location: `get_species_list(lat=None, lon=None)` returns every class unscored (as BirdNET-Analyzer 2.x did for -1/-1); upstream `birdnet` requires a location | n/a | intentional |
| `BirdSetConvNeXT`, `BirdSetEfficientNetB1` | Trailing partial clip of a resampled file: BMZ zero-pads before resampling, BirdSet after | ConvNeXT up to 0.049 logits (22.05 kHz), none on scores > 0.5; full clips identical to float32 precision | accepted |
| `BirdSetConvNeXT`, `BirdSetEfficientNetB1` | PowerToDB's 80 dB floor is relative to the max of the whole tensor: BMZ applies it per clip; upstream's `preprocess()` given a batch of clips applies it per batch | not measured; the test calls upstream one clip at a time | upstream behavior |
| `BirdSetEfficientNetB1` | Clips that are mostly digital silence (zero-padded trailing clip, all-zero file) give logits of −5e5 to −3e7 and embedding values up to 8.5e5, in both BMZ and upstream | sigmoid scores 0 | upstream model behavior; tolerances are relative to max \|upstream\| |
| `MultiSpeciesWhale` | Spectrogram crop: BMZ classified the first 128 of 161 frames, upstream the center 128 | up to 6.4 logits, 0.27 sigmoid | fixed: BMZ center-crops; logits within 1.1e-4 |
| `HumpbackWhale` | Upstream's `score` rounds the hop down to a multiple of 0.03 s, so its 1 s hop is 0.99 s; BMZ's `clip_step=1.0` is exactly 1 s | up to 1.2 logits between same-numbered clips at 1 s; none at 0.9 s | upstream behavior |
| `BatDetect2` | Clip length: BMZ defaulted to 10 s clips; upstream's file functions use 0.5 s. PCEN and spectral mean subtraction run over the whole clip, so clip length changes the results | 1.5 s of bat calls, threshold 0.3: 37 vs 45 detections, 21 in the same place, with detection scores up to 0.17 apart | fixed: BMZ now defaults to 0.5 s |
| `BatDetect2` | Resampler: BMZ used soxr_hq; upstream polyphase | up to 0.005 in scores at 384 kHz | fixed: BMZ now uses polyphase |
| `BatDetect2` | Stereo: upstream keeps channel 0; BMZ mixes to mono | not measured; the test gives upstream the mono mix | intentional |
| `BatDetect2` | Trailing partial clip: BMZ keeps it; upstream's `process_files` drops it, and raises an error on files shorter than 0.5 s | extra detections at the end of a file | intentional; only upstream's clips are compared |
| `HawkEars2` | none (0.2 s file skipped by both) | 0 | |
| `BirdNETGeomodel` | Year-round: a V4.0 export reads week -1/0 as week 47/48; BMZ (like `predict.py`) takes the max over weeks 1-48 | n/a | handled: BMZ never passes -1/0 to the model |
| `SeparationModel` | Upstream does not resample or mix to mono: it expects 22.05 kHz files and separates only the left channel of stereo. BMZ resamples and mixes to mono | stereo recording: up to 0.025, as large as the output peak | intentional |
| `YAMNet` | Every file or clip was padded to 60 s and the padding's frames returned as predictions | 10 s file: 124 rows, upstream 21 | fixed: audio is not padded; same frames |
| `YAMNet` | `start_time` was computed from the batch number: wrong for every file after the first, and for clips given as a DataFrame | off by 60 s or more | fixed |
| `YAMNet` | Files over 60 s ran as separate 60 s pieces: no frame spanned two pieces, and the last frame of each was cut short | 1 frame in 125 missing; last frame up to 0.053 | fixed: pieces overlap; scores within 5e-6 |
| `YAMNet` | Resampler: BMZ used soxr_hq; upstream resampy kaiser_best, which attenuates 7-7.5 kHz, inside YAMNet's mel range | up to 0.13 in scores, top class differs in up to 3 of 21 frames | fixed: BMZ default is now `resample_type="kaiser_best"` |
| `YAMNet` | Audio loading: the last sample or two of a resampled file can differ, and a 60 s piece or a clip can start one sample early (the loader truncates start × sample rate) | last frame at 44.1 kHz: 8e-5; one-sample shift: up to 2.5e-3 | accepted |
| `HOWLish` | Example start: the loader truncates start × sample rate, so examples k = 67, 134, 268, 273, 536, ... start one sample early | toy recordings: 11 of 1,828 and 13 of 1,869 examples, up to 0.066 in scores (0.022 averaged) | accepted |
| `HOWLish` | Resampler: upstream resamples the whole file with resampy kaiser_best, BMZ each example with soxr_hq | up to 1.9e-5 (48 kHz) | accepted |
| `HOWLish` | Digital silence: upstream's per-example scaling to [-1, 1] divides by zero and returns NaN; BMZ scales a constant example to -1 | NaN vs a score | intentional |
| `BirdCODE`, `BirdMixIT` | none beyond per-clip vs whole-file resampling (BirdCODE) | ≤ 2e-3 | |

## Adding a parity test

Create `test_<model>_parity.py` with:

1. A module docstring that gives:
   - the upstream reference and the exact calls the test makes;
   - upstream's preprocessing (audio loading, resampling, framing,
     normalization);
   - the install command;
   - known differences;
   - measured agreement, with package versions.
2. `pytest.importorskip(...)` for the upstream package, so the module skips
   cleanly when it is missing.
3. Module-scoped fixtures for the upstream and BMZ models, so each loads once.
4. A `run_upstream(model, path)` helper that returns arrays in BMZ's layout:
   clips as rows, classes in BMZ's order.
5. A `TOLERANCES` dict keyed by the `audio_files` keys, including every key in
   `conftest.CORNER_CASES`, and a test parametrized over it.
6. A call to `record_score_diffs(...)` for each score comparison, so the
   differences show up in the end-of-run table.

Compare the rawest output both sides expose: logits rather than thresholded
detections, and embeddings where available. Turn off post-processing such as
`top_k` and confidence thresholds on the upstream side.

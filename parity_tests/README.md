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
for example by normalizing audio differently.

## Running

Each test file needs its upstream package installed, in the same environment
as BMZ and the model's own BMZ dependencies. A test module whose upstream
package is missing is skipped.

| Test file | BMZ model | Upstream reference | Install |
|---|---|---|---|
| `test_birdnet_v3_parity.py` | `BirdNET_V3` | [`birdnet`](https://github.com/birdnet-team/birdnet) (PyTorch backend) | `pip install birdnet` |
| `test_perch_v2_parity.py` | `Perch2` | [`perch_hoplite`](https://github.com/google-research/perch-hoplite) | `pip install perch-hoplite` (also needs `tensorflow`) |
| `test_hawkears2_parity.py` | `HawkEars2` | [`hawkears`](https://github.com/jhuus/HawkEars) `analyze()` | none beyond BMZ's `hawkears2` extra |
| `test_bird_mixit_parity.py` | `BirdMixIT` | Google's bird MixIT TF checkpoints via BMZ `SeparationModel` | `tensorflow`, `safetensors`, and the TF checkpoints in `resources/bird_mixit_model_checkpoints/` (see module docstring) |
| `test_birdcode_parity.py` | `BirdCODE` | [`sound_event_detection`](https://github.com/earthspecies/sound-event-detection) `FrameDetector.run()` | none beyond BMZ's BirdCODE requirement |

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

The derived files are written as 32-bit float WAV, so no quantization noise is
added.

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
`Perch2` keeps the trailing partial clip (zero-padded), but `perch_hoplite`
drops it, so only the shared clips are compared.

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
5. A `TOLERANCES` dict keyed by the `audio_files` keys, and a test
   parametrized over it.

Compare the rawest output both sides expose: logits rather than thresholded
detections, and embeddings where available. Turn off post-processing such as
`top_k` and confidence thresholds on the upstream side.

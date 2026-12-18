# Inference speed benchmarks

End-to-end `model.predict()` on **30 minutes of audio** (single 32 kHz mono WAV, so no resampling),
Apple M5 (10 cores), 32 GB, macOS 26, torch 2.11, onnxruntime 1.32, ai-edge-litert 2.2, coremltools 9.0,
tensorflow 2.21. Each configuration ran in a fresh process; the table shows the mean of the timed
runs, converted to a real-time factor.

| Model | PyTorch CPU | TensorFlow CPU | TFLite CPU (1 thread) | TFLite CPU (10 threads) | ONNX Runtime CPU | OpenVINO CPU | CoreML CPU | PyTorch GPU | ONNX Runtime GPU (CoreML EP) | CoreML GPU | CoreML GPU+ANE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HawkEars v1 | 13 |  |  |  |  |  |  | 178 |  |  |  |
| HawkEars v2 | 29 |  |  |  | 119 | 220 | crash | 208 | 136 | 367 | 357 |
| Perch v2 |  | 42 | 12 | 13 | 171 | 93* | 211 |  | 34 | 1212 | 747 |
| BirdNET v3 | 12 |  | 124 | 136 | 105 | 147 | 147 | 205 | 87 | 374 | 375 |

Values are real-time factors (x): minutes of audio processed per minute of compute, so higher is better. Blank = not run or not applicable; "crash" = segfaulted. "GPU" means CPU + Apple GPU (MPS / CoreML GPU); "GPU+ANE" adds the Neural Engine. Per-run times and clips/s are in `results.jsonl`. \* OpenVINO for Perch v2 used OpenVINO defaults (float16, dynamic batch), whose accuracy was not checked; see the notes.

**What is timed:** audio loading + preprocessing (single process, `num_workers=0`) + forward pass +
building the score DataFrame, with batch size 32 and model load / a 60 s warm-up predict excluded.
Clip length is 3 s for BirdNET v3 and HawkEars, 5 s for Perch v2, so clips/s are not comparable
across models; compare real-time factors. Scores were *not* checked for parity
between formats here (see `parity_tests/`).

**Hardware labels:** "CPU + GPU" is the Apple GPU (torch `mps`; ONNX Runtime CoreML execution
provider; CoreML `CPU_AND_GPU`). "CPU + GPU + ANE" is CoreML `ALL`, which also allows the Neural Engine.
TensorFlow and LiteRT have no Apple-GPU path here, so Perch v2 TensorFlow / TFLite are CPU only
(the zoo's Perch2 notes that there is no MPS support).

## Takeaways

- **GPU (MPS) is the big win for PyTorch models**: 17x for BirdNET v3 (150.6 s -> 8.8 s), 13x for HawkEars v1
  (136.6 -> 10.1 s) and 7x for HawkEars v2 (62.2 -> 8.6 s).
- **On CPU, ONNX Runtime is far faster than PyTorch/TorchScript**: BirdNET v3 16.8 s vs 150.6 s,
  and Perch v2 ONNX (10.5 s) is 4x faster than Perch v2 TensorFlow (43.1 s) and ~14x faster than LiteRT (145 s).
  The Perch v2 LiteRT model is slow (and extra threads did not help).
- **CoreML is the fastest BirdNET v3 option**: 4.8 s for 30 min (375x real time), ~1.8x faster than torch+MPS
  (8.8 s) and 3.5x faster than ONNX Runtime on CPU, using fixed batch=1 inputs. CoreML on CPU only (12.2 s) is
  slightly faster than TFLite/ONNX on CPU. `CPU_AND_GPU` and `ALL` give the same time here, so the ANE does not appear
  to be used for this model.
- **ONNX Runtime's CoreML execution provider does not help**: it was slower than ONNX Runtime on CPU for both
  BirdNET v3 (20.7 vs 16.8 s) and Perch v2 (53.5 vs 10.5 s), probably because only part of the graph is
  supported by the provider and the rest falls back to the CPU.
- **CoreML for HawkEars v2 and Perch v2**: HawkEars v2 CoreML takes 4.9 s (8.6 s with torch MPS, 62.2 s torch CPU), Perch v2 CoreML takes
  1.5 s (1212x real time; ONNX Runtime CPU 10.5 s, TensorFlow CPU 43.1 s). Both are FP16 and matched the reference scores closely.
  For both, CPU+GPU and CPU+GPU+ANE are within noise or slightly slower with the ANE.
- **OpenVINO for HawkEars v2** (the upstream `britekit`/`hawkears` CPU path): 8.2 s vs 62.2 s for PyTorch on CPU, a 7.6x speedup, about
  as fast as torch on the Apple GPU (8.6 s), though still slower than CoreML (4.9 s). Even on this Apple Silicon Mac it is therefore the best CPU option.
  Parity vs PyTorch CPU on a 60 s file: top-1 agreement 1.00, max score diff 0.005. **Using it from BMZ needs only `pip install openvino`**: no
  code changes, no extra export step (see notes).
- **HawkEars v2 on ONNX Runtime CPU is 4.1x faster than PyTorch CPU** (15.1 s vs 62.2 s; `export_hawkears2_onnx.py`, dynamic batch,
  opset 17, same 8 checkpoints as the CoreML export). Parity vs PyTorch on a 5 min file: max score diff 1.1e-6, top-1 agreement 1.00
  (per-checkpoint max logit diff <= 3e-5). The ONNX Runtime CoreML EP gives only 13.3 s (vs 4.9 s native CoreML), as for the other models.
  The ONNX numbers were taken while the machine had load average ~4 (another job), so treat them as approximate.
- **OpenVINO vs ONNX Runtime on the same ONNX files:**
  - **BirdNET v3 (BMZ `BirdNET_V3(format="openvino")`, 2 runs):** 12.2 s (147x) vs 17.1 s (105x) for ONNX Runtime, 1.4x faster, with the same
    scores as PyTorch (2e-4; `parity_tests/README.md`). An earlier version of this benchmark showed 6.7 s (267x), but that used OpenVINO's defaults
    (float16 inference and a dynamic batch size on Apple silicon), which gave wrong scores: up to 0.2 off, 0.87 on clipped audio. The fix
    (float32, fixed input shape per batch size) costs about half of that speedup. Backbone in float16 with a float32 front end (tested outside
    BMZ) would take about 12.4 ms/clip instead of 19.4 ms/clip for float32 but scores are still up to 0.04 off, so it is not used.
  - **Perch v2 (bench.py wrapper, dynamic batch, float16 default):** 19.3 s vs 10.5 s (1.8x *slower*). Not re-run with float32 / fixed shapes,
    so this row is not comparable to the BirdNET one; its accuracy was not checked.
  - **HawkEars v2 forward pass only** (100 spectrograms, per model, ONNX Runtime CPU vs OpenVINO): 0.5-0.8 s vs 0.14-0.37 s, i.e. 2-4x faster.
    HawkEars computes its spectrograms outside the model, so it is not affected by the BirdNET problem (parity 0.005 vs PyTorch).
- Fastest per model: Perch v2 CoreML (1.5 s) < BirdNET v3 CoreML (4.8 s) ~ HawkEars v2 CoreML (4.9 s) < HawkEars v1 MPS (10.1 s).
- At these speeds, with single-process loading, the preprocessing (audio read + resample/normalize in
  `num_workers=0`) is probably a notable share of the time for the fastest configurations, so their
  differences are likely understated by the model-only difference; using `num_workers` may help.

## Why are some runtimes slow?

**Perch v2 on ONNX Runtime's CoreML execution provider (53.5 s vs 10.5 s on CPU)**: the provider could only take part of the graph
(447 of 725 nodes, split into 162 separate CoreML partitions). This ONNX export decomposes every Swish as Neg/Exp/Add/Div/Mul and
keeps BatchNorm as Mul/Add; the provider's default (NeuralNetwork) format does not support `Exp` (104x), `ReduceSum` (29x) or
`Unsqueeze` (27x), so the graph is chopped up and every boundary copies activations CPU <-> CoreML. Measured on 32 random clips: CPU
0.81 s/batch, CoreML EP 4.6 s/batch. The `MLProgram` model format (which supports more ops) fails to compile this model
(`Conv ... Required param 'pad' is missing`).
**BirdNET v3 on the same provider (20.7 s vs 16.8 s)**: same mechanism, milder: 23 partitions, 602 of 805 nodes supported (dynamic
`batch_size`/`samples` input shapes and unsupported ops split the graph).

**Perch v2 on TFLite (145 s, extra threads do not help)**: not profiled per op; this is from inspecting the model. It has 2103 ops
of which only 140 are XNNPACK delegate partitions; ~1,960 run as ordinary TFLite kernels: 365 `BROADCAST_TO`, 154 `CONCATENATION`,
108 `UNSORTED_SEGMENT_PROD`, 57 `SHAPE`, 54 `GATHER` (dynamic-batch shape arithmetic left in the graph by the converter) plus the unfused
elementwise Swish/BatchNorm ops (258 ADD, 191 MUL, 133 DIV, 104 NEG, 104 EXP) on large fp32 activations. A fixed-batch export with
fused ops would likely be much faster, but this was not tested.

**Perch v2 on CoreML: the layout of the classifier head decides GPU speed**. The ONNX head is a ProtoPNet-style
`(B,16,4,1536) @ (1536,59180)` matmul (14,795 classes x 4 prototypes, about 186 GMAC per 32 clips, far more than the backbone) followed by
a 5-D reshape and a max over two axes. Converted as-is it ran at 18.9 s on CPU+GPU (slower than CPU, 8.5 s); the compute plan showed
854/886 ops on the ANE under `ALL`, with the same ~19 s. Embedding-only (no head) took 0.9 s, and the same math on `(B,64,1536)` with a
single-axis max took 0.03 s per batch in isolation vs 1.5 s in the 4-D form. Flattening the 16x4 positions to 64 gives **1.5 s** end to
end (12x faster than the first conversion, 7x faster than ONNX Runtime CPU). Fusing the 5-op Swish into `silu` did not help and
increased FP16 error, so it is not used. The CPU-only time is unchanged by the layout (8.5 s). The first load of the `ALL` model
compiles for the Neural Engine and took minutes (cached afterwards).

## Sustained throughput and optimization headroom

Re-check on 3 freshly generated 1 h files (different gain, shift and noise per file, 16-bit WAV, new process, warm-up on an unrelated
60 s clip), CoreML on CPU+GPU, `batch_size=32`:

| Model | Per 1 h file (s) | Real-time factor over 3 h |
|---|---|---|
| Perch v2 | 3.0 / 3.0 / 3.0 | 1185x (the 30 min result of 1212x is sustained) |
| HawkEars v2 | 9.2 / 8.9 / 8.7 | 404x (503x with CPU spectrograms, see below) |
| BirdNET v3 | 9.2 / 9.1 / 9.2 | 393x |

Where the time goes (model forward stubbed out, 30 min file): BirdNET v3 pipeline/preprocessing is only 0.27 s of 4.8 s, so it is
bound by the model; HawkEars v2 pipeline is 3.9 s of 4.9 s (about 1 s of that is a fixed per-`predict()` cost for re-loading the
checkpoints, the rest is the britekit spectrogram step, whose per-chunk GPU syncs (`.cpu()`) dominate), so it is bound by preprocessing.

- **HawkEars v2**: computing britekit's spectrograms on the CPU (`device="cpu"`) while the CoreML models run on the GPU is faster than on
  MPS: 3 h in 21.5 s (503x) vs 27.6 s (392x). (`HE2_SPEC_DEVICE=cpu`; unlike CoreML CPU-only, this did not crash.) Passing several files
  with `num_workers=3` did not help. Further gains would need a batched spectrogram implementation and loading the checkpoints once
  instead of per `predict()` call; the model itself is already about 15% of the time, so ~600x looks like the ceiling without that.
- **BirdNET v3**: the supplied CoreML file has FP32 weights and a fixed batch of 1 (about 7 ms/clip). Perch v2 and HawkEars v2 were
  converted to FP16, batch 32, so an FP16, batched BirdNET v3 conversion is the obvious thing to try. Running the existing model from
  1-8 threads gave no speedup (4.2 s per 600 clips in every case). I could not produce a batched FP16 conversion: coremltools fails on the
  TorchScript checkpoint (shape arithmetic ops), and onnx2torch fails on the ONNX file (`Reshape allowzero=1`), so the actual speedup
  is untested. Needs either a re-export from the original training code with a fixed batch, or converting the ONNX graph by hand
  as was done for Perch v2.

## Notes and caveats

- CoreML conversions: HawkEars v2 (the 3 ensemble models + 2 low-band models actually used by default, FP16, batch 32,
  `export_hawkears2_coreml.py`) replaces britekit's forward pass only; Perch v2 (`export_perch2_coreml.py`: ONNX -> small torch
  interpreter -> CoreML, spectrogram frontend kept in FP32 because FP16 overflows, backbone + head FP16, batch 32) outputs
  embedding + logits. Parity on a 60 s test file vs the reference runtime: Perch v2 top-1 agreement 1.00, max score diff 0.009;
  HawkEars v2 top-1 agreement 1.00, max score diff 0.0009 (BirdNET v3 not re-checked). HawkEars v2 / Perch v2 CoreML **CPU only** is
  not reported for HawkEars: that configuration segfaulted (exit -11, also in a separate worker process) in this pipeline.
  BirdNET v3 ONNX / TFLite / CoreML
  files (FP32) were supplied locally in this folder (the zoo's `BirdNET_V3` class only loads the PyTorch
  checkpoint), and are run through the same OpenSoundscape preprocessing by `bench.py`. The BirdNET v3 TFLite and
  CoreML models take a fixed batch of one 3 s clip, so clips are run one at a time. The ONNX model outputs
  probabilities and PyTorch outputs logits (irrelevant for timing).
- OpenVINO (openvino 2026.5): britekit's `Predictor` checks `importlib.util.find_spec("openvino")` and, if the device is `cpu`, loads the
  `*.onnx` files that sit next to the `*.ckpt` files instead of the checkpoints. The HawkEars v2 download already includes those ONNX files
  (in the BMZ cache dir), so `pip install openvino` is enough for `HawkEars2().predict(..., device="cpu")` to use it. Nothing is logged
  when it is active. Only `device="cpu"` is affected (cuda/mps still use PyTorch); the `hawkears2` PyTorch-CPU row is run with `openvino`
  import blocked (`sys.modules["openvino"] = None`) to keep it plain PyTorch. Scores are Platt-scaled sigmoids computed from ONNX logits;
  OpenVINO runs in blocks of `cfg.infer.openvino_block_size` (100) independent of `batch_size`. HawkEars v1 (`bmz.HawkEars`) does not use OpenVINO.
- HawkEars v2 is run with its default configuration (ensemble and thread settings from its config); HawkEars v1 uses the zoo default ensemble.
- Test audio is the 10 s OpenSoundscape example recording tiled 180x plus low-level noise; model speed
  does not depend on the content, apart from minor HawkEars post-processing.
- One BirdNET v3 ONNX + CoreML-EP run failed once at session creation (intermittent) and was re-run.
- Single machine, light variation between runs (up to ~15% for the LiteRT and HawkEars v1 CPU runs).

## Reproduce

```
uv pip install onnxruntime coremltools openvino
python benchmarking/run_all.py --repeats 2   # writes results.jsonl, builds the 30 min test file
python benchmarking/make_report.py           # markdown table
```
Export CoreML models first: `python benchmarking/export_hawkears2_coreml.py --batch 32` and `python benchmarking/export_perch2_coreml.py --batch 32` (needs `onnx`, `coremltools`).
Single configuration: `python benchmarking/bench.py --model birdnet3_coreml --device mps --audio file.wav`.
Model files (*.onnx, *.tflite, *.mlpackage) and the generated audio are git-ignored.

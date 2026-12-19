"""Benchmark end-to-end `predict()` speed of one model variant on one audio file.

Each configuration is meant to run in its own process (see run_all.py) so that
timings are not affected by other models' memory / caches.

    python benchmarking/bench.py --model birdnet3_pt --device mps --audio long.wav

Models (variant = checkpoint format / runtime):
    hawkears1          HawkEars v1 (PyTorch, ensemble)        cpu | mps
    hawkears2          HawkEars v2 (PyTorch, britekit)        cpu | mps
    hawkears2_openvino HawkEars v2, OpenVINO (britekit uses it on cpu when installed)  cpu
    hawkears2_onnx     HawkEars v2, ONNX Runtime (export_hawkears2_onnx.py)  cpu | mps (CoreML EP)
    hawkears2_coreml   HawkEars v2, CoreML FP16 (batch 32)    cpu | mps (CPU+GPU) | all (CPU+GPU+ANE)
    perch2_tf          Perch v2 TensorFlow SavedModel         cpu (no MPS support)
    perch2_litert      Perch v2 TFLite / LiteRT               cpu (--threads)
    perch2_onnx        Perch v2 ONNX Runtime                  cpu | mps (CoreML EP)
    perch2_coreml      Perch v2 CoreML (FP16 backbone)        cpu | mps (CPU+GPU) | all (CPU+GPU+ANE)
    birdnet3_pt        BirdNET v3 TorchScript                 cpu | mps
    birdnet3_onnx      BirdNET v3 ONNX Runtime (FP32)         cpu | mps (CoreML EP)
    birdnet3_tflite    BirdNET v3 TFLite / LiteRT (FP32)      cpu (--threads)
    birdnet3_coreml    BirdNET v3 CoreML (coremltools)        cpu | mps (CPU+GPU) | all (CPU+GPU+ANE)

"mps" means "CPU + Apple GPU": the GPU is used for what the backend can place
there, the rest runs on the CPU.

The timed region is `model.predict(audio)`, i.e. audio loading, preprocessing
(single process, num_workers=0), the forward pass, and building the output
DataFrame. Model loading is timed separately; a short warm-up predict on a
few clips is run first (not timed) so one-time compilation is excluded.
Prints one JSON line.
"""

import argparse
import json
import sys
import platform
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
BIRDNET3_ONNX = HERE / "BirdNET+_V3.0_Global_12K_FP32.onnx"
BIRDNET3_TFLITE = HERE / "BirdNET+_V3.0_Global_12K_FP32.tflite"


def find_coreml():
    for pat in ("*.mlpackage", "*.mlmodel", "*.mlmodelc"):
        hits = sorted(HERE.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError("no CoreML model (.mlpackage/.mlmodel) in benchmarking/")


def birdnet3_classes():
    import pandas as pd
    from bioacoustics_model_zoo.birdnet import BIRDNET_HF_HANDLES
    from bioacoustics_model_zoo.utils import hf_download_cached

    h = BIRDNET_HF_HANDLES["3.0"]
    p = hf_download_cached(h["repo_id"], h["labels"], revision=h["revision"])
    return pd.read_csv(p)["scientific_name"].values.tolist()


class OVSession:
    """Minimal stand-in for onnxruntime.InferenceSession.run() backed by OpenVINO
    (reads the same .onnx file directly; dynamic batch)."""

    def __init__(self, path, cores=None):
        import openvino as ov

        self.compiled = ov.Core().compile_model(str(path), "CPU")
        self.n_out = len(self.compiled.outputs)

    def run(self, _names, feed):
        (x,) = feed.values()
        res = self.compiled(x)
        return [res[self.compiled.output(i)] for i in range(self.n_out)]

    def get_providers(self):
        return ["OpenVINO"]


def make_birdnet3_runtime(kind, device, threads, batch_size):
    """ONNXModel subclass-based wrapper so every format uses the same OpenSoundscape
    preprocessing + predict() machinery as BirdNET_V3 (3 s clips at 32 kHz)."""
    from opensoundscape import ONNXModel

    classes = birdnet3_classes()
    common = dict(
        sample_rate=32000,
        sample_duration=3.0,
        classes=classes,
        class_outputs_key="predictions",
        embedding_outputs_key="embeddings",
    )
    if kind == "openvino":
        # BMZ's own OpenVINO backend (float32, fixed batch shapes)
        import bioacoustics_model_zoo as bmz

        m = bmz.BirdNET_V3(format="openvino")
        m._active_providers = "openvino (BMZ BirdNET_V3 format)"
        return m
    if kind == "onnx":
        providers = (
            ("CPUExecutionProvider",)
            if device == "cpu"
            else ("CoreMLExecutionProvider", "CPUExecutionProvider")
        )
        m = ONNXModel(str(BIRDNET3_ONNX), execution_providers=providers, **common)
        m.add_channel_dim = False
        m._active_providers = m.ort_session.get_providers()
        return m

    # tflite / coreml: borrow the ONNXModel scaffolding (cheap CPU session is
    # created but never used) and replace the forward pass
    class _Alt(ONNXModel):
        def batch_forward(self, batch_samples, targets=None, avgpool=False):
            X = np.stack([s.data.samples for s in batch_samples]).astype(np.float32)
            preds, embs = self._run(X)
            out = {"predictions": preds, "embeddings": embs}
            keys = out.keys() if targets is None else targets
            return {k: v for k, v in out.items() if k in keys}

    m = _Alt(
        str(BIRDNET3_ONNX), execution_providers=("CPUExecutionProvider",), **common
    )
    m.add_channel_dim = False

    if kind == "tflite":
        from ai_edge_litert.interpreter import Interpreter

        interp = Interpreter(model_path=str(BIRDNET3_TFLITE), num_threads=threads)
        # the stored input shape is (1, 1); resize to one 3 s clip at 32 kHz
        interp.resize_tensor_input(interp.get_input_details()[0]["index"], [1, 96000])
        interp.allocate_tensors()
        runner = interp.get_signature_runner("serving_default")

        def run(X):
            # the graph is run with input shape (1, 96000): clips are run one at a time
            preds, embs = [], []
            for x in X:
                o = runner(x=x[None, :])
                preds.append(o["predictions"])
                embs.append(o["embeddings"])
            return np.concatenate(preds), np.concatenate(embs)

        m._run = run
        return m

    if kind == "coreml":
        import coremltools as ct

        units = {
            "cpu": ct.ComputeUnit.CPU_ONLY,
            "mps": ct.ComputeUnit.CPU_AND_GPU,
            "all": ct.ComputeUnit.ALL,
        }[device]
        cm = ct.models.MLModel(str(find_coreml()), compute_units=units)
        spec = cm.get_spec()
        in_name = spec.description.input[0].name
        out_names = [o.name for o in spec.description.output]
        m._coreml_io = (in_name, out_names)

        def run(X):
            # the CoreML model has a fixed input shape of (1, 96000): clips are run one at a time
            preds, embs = [], []
            for x in X:
                o = cm.predict({in_name: x[None, :]})
                preds.append(np.asarray(o["predictions"]).reshape(1, -1))
                embs.append(np.asarray(o["embeddings"]).reshape(1, -1))
            return np.concatenate(preds), np.concatenate(embs)

        m._run = run
        return m
    raise ValueError(kind)


def patch_britekit_coreml(device_key, batch_size):
    """Replace britekit's BaseModel.predict with CoreML models exported by
    export_hawkears2_coreml.py (looked up by checkpoint file name). Everything
    else (audio loading, spectrograms, heuristics, ensemble averaging) is unchanged."""
    from britekit.models import model_loader
    from britekit.models.base_model import BaseModel

    # NOTE: device "cpu" (CoreML CPU_ONLY) is not benchmarked: in this pipeline it segfaults
    # (exit -11, in-process or in a worker process) after the first predict(), unlike
    # CPU_AND_GPU / ALL. A standalone replay of the crashing input does not crash.
    pkg_dir = HERE / "coreml_hawkears2" / f"b{batch_size}"
    orig_load = model_loader.load_from_checkpoint
    cache = {}
    calls = {}

    def load(path, *a, **k):
        m = orig_load(path, *a, **k)
        m._bmz_ckpt = Path(path).stem
        return m

    def predict(self, x, device=None):
        name = self._bmz_ckpt
        if name not in cache:
            import coremltools as ct

            units = {
                "cpu": ct.ComputeUnit.CPU_ONLY,
                "mps": ct.ComputeUnit.CPU_AND_GPU,
                "all": ct.ComputeUnit.ALL,
            }[device_key]
            cache[name] = ct.models.MLModel(
                str(pkg_dir / f"{name}.mlpackage"), compute_units=units
            )
        calls[name] = calls.get(name, 0) + 1
        x = np.asarray(x, dtype=np.float32)
        n = len(x)
        segs, frames = [], []
        for i in range(0, n, batch_size):
            blk = x[i : i + batch_size]
            if len(blk) < batch_size:  # fixed batch: zero-pad the last block
                blk = np.concatenate(
                    [blk, np.zeros((batch_size - len(blk), *blk.shape[1:]), np.float32)]
                )
            o = cache[name].predict({"spec": blk})
            m = min(batch_size, n - i)
            segs.append(np.asarray(o["out0"])[:m])
            if "out1" in o:
                frames.append(np.asarray(o["out1"])[:m])
        seg = np.concatenate(segs)
        fr = np.concatenate(frames) if frames else None
        w = self.cfg.infer.scaling_coefficient
        b = self.cfg.infer.scaling_intercept
        if self.multi_label:
            sig = lambda z: 1 / (1 + np.exp(-(z * w + b)))
            seg = sig(seg)
            fr = None if fr is None else sig(fr)
        else:
            sm = lambda z, ax: np.exp(z - z.max(ax, keepdims=True)) / np.exp(
                z - z.max(ax, keepdims=True)
            ).sum(ax, keepdims=True)
            seg = sm(seg, 1)
            fr = None if fr is None else sm(fr, 1)
        return seg.astype(np.float32), None if fr is None else fr.astype(np.float32)

    model_loader.load_from_checkpoint = load
    BaseModel.predict = predict
    return calls


def patch_britekit_onnx(device_key, batch_size):
    """Replace britekit's BaseModel.predict with ONNX Runtime sessions of the models exported by
    export_hawkears2_onnx.py (dynamic batch; looked up by checkpoint file name). Same post-processing
    (Platt scaling + sigmoid/softmax) as britekit's BaseModel.predict and the CoreML patch.
    """
    import onnxruntime as ort
    from britekit.models import model_loader
    from britekit.models.base_model import BaseModel

    pkg_dir = HERE / "onnx_hawkears2"
    orig_load = model_loader.load_from_checkpoint
    cache = {}
    calls = {}
    providers = {
        "cpu": ["CPUExecutionProvider"],
        "mps": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    }[device_key]

    def load(path, *a, **k):
        m = orig_load(path, *a, **k)
        m._bmz_ckpt = Path(path).stem
        return m

    def predict(self, x, device=None):
        name = self._bmz_ckpt
        if name not in cache:
            cache[name] = ort.InferenceSession(
                str(pkg_dir / f"{name}.onnx"), providers=providers
            )
        sess = cache[name]
        calls[name] = calls.get(name, 0) + 1
        x = np.asarray(x, dtype=np.float32)
        outs = [
            sess.run(None, {"spec": x[i : i + batch_size]})
            for i in range(0, len(x), batch_size)
        ]
        seg = np.concatenate([o[0] for o in outs])
        fr = np.concatenate([o[1] for o in outs]) if len(outs[0]) > 1 else None
        w = self.cfg.infer.scaling_coefficient
        b = self.cfg.infer.scaling_intercept
        if self.multi_label:
            sig = lambda z: 1 / (1 + np.exp(-(z * w + b)))
            seg = sig(seg)
            fr = None if fr is None else sig(fr)
        else:
            sm = lambda z, ax: np.exp(z - z.max(ax, keepdims=True)) / np.exp(
                z - z.max(ax, keepdims=True)
            ).sum(ax, keepdims=True)
            seg = sm(seg, 1)
            fr = None if fr is None else sm(fr, 1)
        return seg.astype(np.float32), None if fr is None else fr.astype(np.float32)

    model_loader.load_from_checkpoint = load
    BaseModel.predict = predict
    return calls


def make_perch2_coreml(device, batch_size):
    """Perch2ONNX preprocessing/predict() scaffolding with the forward pass replaced by the
    CoreML model from export_perch2_coreml.py (fixed batch; the last block is zero-padded).
    """
    import coremltools as ct
    import bioacoustics_model_zoo as bmz

    units = {
        "cpu": ct.ComputeUnit.CPU_ONLY,
        "mps": ct.ComputeUnit.CPU_AND_GPU,
        "all": ct.ComputeUnit.ALL,
    }[device]
    cm = ct.models.MLModel(
        str(HERE / "coreml_perch2" / f"b{batch_size}.mlpackage"), compute_units=units
    )

    class _Perch2CoreML(bmz.Perch2ONNX):
        def batch_forward(self, batch_samples, targets=None, avgpool=False):
            X = np.stack([s.data.samples for s in batch_samples]).astype(np.float32)
            n = len(X)
            if n < batch_size:
                X = np.concatenate(
                    [X, np.zeros((batch_size - n, X.shape[1]), np.float32)]
                )
            o = cm.predict({"audio": X})
            out = {
                "label": np.asarray(o["label"])[:n],
                "embedding": np.asarray(o["embedding"])[:n],
            }
            keys = out.keys() if targets is None else targets
            return {k: v for k, v in out.items() if k in keys}

    return _Perch2CoreML()


def load_model(name, device, threads, batch_size):
    if name == "hawkears1":
        import bioacoustics_model_zoo as bmz

        m = bmz.HawkEars()
        m.device = device
        return m
    if name == "hawkears2":
        # britekit silently switches to OpenVINO on CPU when it is installed;
        # block the import so this row is always plain PyTorch
        sys.modules["openvino"] = None
        import bioacoustics_model_zoo as bmz

        m = bmz.HawkEars2()
        m._active_providers = "pytorch"
        return m
    if name == "hawkears2_openvino":
        import openvino
        import bioacoustics_model_zoo as bmz

        m = bmz.HawkEars2()
        m._active_providers = f"openvino {openvino.__version__}"
        return m
    if name == "hawkears2_coreml":
        import bioacoustics_model_zoo as bmz

        m = bmz.HawkEars2()
        m._coreml_calls = patch_britekit_coreml(device, batch_size)
        return m
    if name == "hawkears2_onnx":
        sys.modules["openvino"] = (
            None  # keep britekit's own OpenVINO path out of this row
        )
        import bioacoustics_model_zoo as bmz

        m = bmz.HawkEars2()
        m._active_providers = "onnxruntime"
        m._coreml_calls = patch_britekit_onnx(device, batch_size)
        return m
    if name == "perch2_coreml":
        return make_perch2_coreml(device, batch_size)
    if name == "perch2_tf":
        import bioacoustics_model_zoo as bmz

        return bmz.Perch2(format="tensorflow", device="cpu")
    if name == "perch2_litert":
        import bioacoustics_model_zoo as bmz

        return bmz.Perch2LiteRT(num_tflite_threads=threads)
    if name == "perch2_openvino":
        import bioacoustics_model_zoo as bmz

        m = bmz.Perch2ONNX()
        m.ort_session = OVSession(m.ort_session._model_path)
        m._active_providers = "openvino"
        return m
    if name == "perch2_onnx":
        import bioacoustics_model_zoo as bmz
        import onnxruntime as ort

        m = bmz.Perch2ONNX()
        if device != "cpu":
            path = m.ort_session._model_path
            m.ort_session = ort.InferenceSession(
                path, providers=["CoreMLExecutionProvider", "CPUExecutionProvider"]
            )
        m._active_providers = m.ort_session.get_providers()
        return m
    if name == "birdnet3_pt":
        import bioacoustics_model_zoo as bmz

        m = bmz.BirdNET_V3()
        m.device = device
        return m
    if name.startswith("birdnet3_"):
        return make_birdnet3_runtime(name.split("_", 1)[1], device, threads, batch_size)
    raise ValueError(name)


def predict(model, name, audio, device, batch_size, clips=None):
    kw = dict(batch_size=batch_size, progress_bar=False)
    if name in ("hawkears2", "hawkears2_openvino"):
        return model.predict(audio, device=device, **kw)
    if name in ("hawkears2_coreml", "hawkears2_onnx"):
        # britekit runs audio/spectrogram work on CPU for "cpu", on MPS otherwise
        # HE2_SPEC_DEVICE=cpu: compute spectrograms on the CPU while the CoreML models use `device`
        import os

        spec_dev = os.environ.get(
            "HE2_SPEC_DEVICE", "cpu" if device == "cpu" else "mps"
        )
        return model.predict(audio, device=spec_dev, **kw)
    return model.predict(audio, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "all"])
    ap.add_argument("--audio", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1, help="tflite threads")
    ap.add_argument("--warmup-audio", default=None, help="short file for warm-up")
    ap.add_argument("--note", default="")
    ap.add_argument(
        "--save-scores",
        default=None,
        help="pickle the timed predict() DataFrame here (for parity checks)",
    )
    a = ap.parse_args()

    import torch

    t0 = time.perf_counter()
    model = load_model(a.model, a.device, a.threads, a.batch_size)
    load_s = time.perf_counter() - t0

    warm = a.warmup_audio or a.audio
    if a.warmup_audio is None:
        # warm up on the first 60 s only
        import soundfile as sf
        import tempfile, os

        x, sr = sf.read(a.audio, frames=60 * 32000)
        fd, warm = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        sf.write(warm, x, sr)
    t0 = time.perf_counter()
    predict(model, a.model, warm, a.device, a.batch_size)
    warm_s = time.perf_counter() - t0

    import soundfile as sf

    dur = sf.info(a.audio).duration
    t0 = time.perf_counter()
    df = predict(model, a.model, a.audio, a.device, a.batch_size)
    run_s = time.perf_counter() - t0

    if a.save_scores:
        df.to_pickle(a.save_scores)
    res = dict(
        model=a.model,
        device=a.device,
        batch_size=a.batch_size,
        threads=a.threads,
        audio_s=dur,
        n_clips=len(df),
        n_classes=df.shape[1],
        load_s=round(load_s, 2),
        warmup_s=round(warm_s, 2),
        predict_s=round(run_s, 2),
        realtime_x=round(dur / run_s, 1),
        clips_per_s=round(len(df) / run_s, 2),
        providers=getattr(model, "_active_providers", None),
        coreml_calls=getattr(model, "_coreml_calls", None),
        torch=torch.__version__,
        machine=platform.platform(),
        note=a.note,
    )
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()

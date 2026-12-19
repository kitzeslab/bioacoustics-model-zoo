"""Export the HawkEars v2 (britekit) checkpoints to CoreML .mlpackage files.

    python benchmarking/export_hawkears2_coreml.py --batch 32 [--only 1-bkn5]

Input: spectrogram (B, 1, 192, 384) float32 (after britekit's audio_power scaling).
Outputs: raw segment logits and frame logits (sigmoid / Platt scaling is applied
outside the model, as in britekit's BaseModel.predict).
Files go to benchmarking/coreml_hawkears2/b{B}/<ckpt name>.mlpackage (git-ignored).
"""

import argparse, glob, os, time
from pathlib import Path
import numpy as np
import torch
import coremltools as ct

from bioacoustics_model_zoo.cache import get_model_cache_dir
from britekit.models import model_loader
from britekit.models.export_util import fold_scaled_std_convs

HERE = Path(__file__).parent


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        seg, frame = self.m(x)
        return (seg,) if frame is None else (seg, frame)


def export(ckpt, out, batch, precision, hw):
    model = (
        model_loader.load_from_checkpoint(ckpt, apply_training_config=False)
        .to("cpu")
        .eval()
    )
    fold_scaled_std_convs(model)
    # the SED frame count is baked into the trace (F.interpolate to sed_fps * spec_duration): use the
    # inference-time spectrogram duration (3 s main models, 4 s low band), not the checkpoint's (5 s)
    model.cfg.audio.spec_duration = 4.0 if hw[0] == 64 else 3.0
    shape = (batch, 1, *hw)
    x = torch.randn(shape)
    w = Wrap(model).eval()
    with torch.inference_mode():
        ref = w(x)
    traced = torch.jit.trace(w, x, check_trace=False)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="spec", shape=shape, dtype=np.float32)],
        outputs=[ct.TensorType(name=f"out{i}") for i in range(len(ref))],
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.macOS14,
    )
    ml.save(str(out))
    return ml, x, ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument(
        "--fp32", action="store_true", help="FP32 instead of FP16 weights/compute"
    )
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    precision = ct.precision.FLOAT32 if a.fp32 else ct.precision.FLOAT16
    data = (
        Path(get_model_cache_dir("hawkears2", __import__("hawkears").__version__))
        / "data"
    )
    outdir = HERE / "coreml_hawkears2" / f"b{a.batch}{'_fp32' if a.fp32 else ''}"
    outdir.mkdir(parents=True, exist_ok=True)
    for ck in sorted(glob.glob(str(data / "ckpt*" / "*.ckpt"))):
        name = Path(ck).stem
        if a.only not in name:
            continue
        out = outdir / f"{name}.mlpackage"
        t0 = time.time()
        # spectrogram size used at inference comes from the HawkEars config, not the
        # (training) config stored in the checkpoint: default.yaml 192x384; low_band.yaml 64x384
        hw = (64, 384) if "low-band" in ck else (192, 384)
        ml, x, ref = export(ck, out, a.batch, precision, hw)
        pred = ml.predict({"spec": x.numpy()})
        diffs = [
            float(np.abs(np.asarray(pred[f"out{i}"]) - r.numpy()).max())
            for i, r in enumerate(ref)
        ]
        print(
            f"{name}: {time.time()-t0:.0f}s outputs={[tuple(r.shape) for r in ref]} max|coreml-torch|={diffs}",
            flush=True,
        )

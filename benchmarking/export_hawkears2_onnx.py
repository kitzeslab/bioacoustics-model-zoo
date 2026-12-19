"""Export the HawkEars v2 (britekit) checkpoints to ONNX files, and check parity vs PyTorch.

    python benchmarking/export_hawkears2_onnx.py [--only 1-bkn5] [--fixed-batch 32]

Same interface as export_hawkears2_coreml.py: input "spec" (B, 1, H, W) float32, outputs
"out0" (segment logits) and "out1" (frame logits, if the model has an SED head).
Batch dimension is dynamic unless --fixed-batch is given.
Files go to benchmarking/onnx_hawkears2/<ckpt name>.onnx (git-ignored).
"""

import argparse, glob, time
from pathlib import Path
import numpy as np
import torch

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


def export(ckpt, out, hw, fixed_batch=None, opset=17):
    model = (
        model_loader.load_from_checkpoint(ckpt, apply_training_config=False)
        .to("cpu")
        .eval()
    )
    fold_scaled_std_convs(model)
    model.cfg.audio.spec_duration = 4.0 if hw[0] == 64 else 3.0
    b = fixed_batch or 2
    x = torch.randn(b, 1, *hw)
    w = Wrap(model).eval()
    with torch.inference_mode():
        ref = w(x)
    names = [f"out{i}" for i in range(len(ref))]
    dyn = (
        None
        if fixed_batch
        else {"spec": {0: "batch"}, **{n: {0: "batch"} for n in names}}
    )
    torch.onnx.export(
        w,
        (x,),
        str(out),
        input_names=["spec"],
        output_names=names,
        dynamic_axes=dyn,
        opset_version=opset,
        dynamo=False,
    )
    return w, x, ref


if __name__ == "__main__":
    import onnxruntime as ort

    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed-batch", type=int, default=None)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    data = (
        Path(get_model_cache_dir("hawkears2", __import__("hawkears").__version__))
        / "data"
    )
    outdir = HERE / "onnx_hawkears2"
    outdir.mkdir(exist_ok=True)
    for ck in sorted(glob.glob(str(data / "ckpt*" / "*.ckpt"))):
        name = Path(ck).stem
        if a.only not in name:
            continue
        out = outdir / f"{name}.onnx"
        t0 = time.time()
        hw = (64, 384) if "low-band" in ck else (192, 384)
        w, x, ref = export(ck, out, hw, a.fixed_batch)
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        # parity on a different batch size and data than the trace (checks dynamic batch)
        xt = torch.randn(a.fixed_batch or 5, 1, *hw)
        with torch.inference_mode():
            reft = w(xt)
        pred = sess.run(None, {"spec": xt.numpy()})
        diffs = [float(np.abs(p - r.numpy()).max()) for p, r in zip(pred, reft)]
        print(
            f"{name}: {time.time()-t0:.0f}s outputs={[tuple(r.shape) for r in reft]} max|onnx-torch|={diffs}",
            flush=True,
        )

"""Export Perch v2 (ONNX, no-DFT variant) to CoreML.

The ONNX graph only uses 17 op types, so a small ONNX -> torch interpreter (below) is
used (onnx2torch lacks converters for several opset-18 ops), then torch.jit.trace ->
coremltools. The interpreter is checked against onnxruntime before conversion.

    python benchmarking/export_perch2_coreml.py --batch 16

Input: audio (B, 160000) float32 (5 s at 32 kHz, already normalized as in Perch2ONNX).
Outputs kept: embedding (B,1536) and label (B,14795) logits (spectrogram and
spatial_embedding outputs are dropped).
"""

import argparse, time
from pathlib import Path
import numpy as np, onnx, torch, torch.nn.functional as F, coremltools as ct
from onnx import numpy_helper

HERE = Path(__file__).parent


class OnnxInterp(torch.nn.Module):
    def __init__(self, model, keep, fuse_silu=True):
        super().__init__()
        g = model.graph
        self.keep = keep
        self.inp = g.input[0].name
        self.consts = {}
        for i in g.initializer:
            a = numpy_helper.to_array(i)
            if a.dtype.kind == "f":
                self.register_buffer(
                    self._k(i.name), torch.from_numpy(a.astype(np.float32))
                )
            else:
                self.consts[i.name] = a
        self.nodes = list(g.node)
        self.fused_silu = (
            {}
        )  # Mul node output name -> its x input; intermediate nodes are skipped
        self.skip = set()
        if fuse_silu:
            self._find_silu()

    def _find_silu(self):
        """Swish/SiLU is exported as x * (1 / (1 + exp(-x))): Neg, Exp, Add, Div, Mul (5 ops, 104x).
        Replace each with one silu op (fewer memory-bound elementwise ops on GPU / ANE).
        """
        cons = {}
        for k, n in enumerate(self.nodes):
            for i in n.input:
                cons.setdefault(i, []).append(k)
        for k, n in enumerate(self.nodes):
            if n.op_type != "Neg":
                continue
            chain, cur, ok = [k], n, True
            for want in ("Exp", "Add", "Div", "Mul"):
                nxt = cons.get(cur.output[0], [])
                if len(nxt) != 1 or self.nodes[nxt[0]].op_type != want:
                    ok = False
                    break
                chain.append(nxt[0])
                cur = self.nodes[nxt[0]]
            if ok and n.input[0] in self.nodes[chain[-1]].input:
                for c in chain[:-1]:
                    self.skip.add(c)
                self.fused_silu[chain[-1]] = n.input[0]

    @staticmethod
    def _k(n):
        return "c_" + "".join(ch if ch.isalnum() else "_" for ch in n)

    def forward(self, x):
        env = {self.inp: x}

        def get(name):
            if name in env:
                return env[name]
            k = self._k(name)
            if hasattr(self, k):
                return getattr(self, k)
            return self.consts[name]

        def ints(name):
            return [int(v) for v in np.asarray(self.consts[name]).reshape(-1)]

        for k, nd in enumerate(self.nodes):
            if k in self.skip:
                continue
            if k in self.fused_silu:
                env[nd.output[0]] = F.silu(get(self.fused_silu[k]))
                continue
            op = nd.op_type
            at = {a.name: onnx.helper.get_attribute_value(a) for a in nd.attribute}
            i = [get(n) if n else None for n in nd.input]
            if op == "Add":
                o = i[0] + i[1]
            elif op == "Mul":
                o = i[0] * i[1]
            elif op == "Div":
                o = i[0] / i[1]
            elif op == "Neg":
                o = -i[0]
            elif op == "Exp":
                o = torch.exp(i[0])
            elif op == "Log":
                o = torch.log(i[0])
            elif op == "Sqrt":
                o = torch.sqrt(i[0])
            elif op == "MatMul":
                a_, b_ = i[0], i[1]
                if a_.dim() == 4 and b_.dim() == 2:
                    # Classifier head: (B,16,4,D) @ (D,N). CoreML's GPU path is ~50x slower with this
                    # 4-D layout than with (B,64,D) @ (D,N), so keep the 16x4 positions flattened to
                    # 64 (3-D) through the head (see the Reshape / ReduceMax rules below).
                    o = torch.matmul(a_.reshape(a_.shape[0], -1, a_.shape[-1]), b_)
                else:
                    o = torch.matmul(a_, b_)
            elif op == "Max":
                # elementwise max with a scalar constant (a floor value)
                o = (
                    torch.clamp(i[0], min=float(np.asarray(i[1])))
                    if not torch.is_tensor(i[1]) or i[1].dim() == 0
                    else torch.maximum(i[0], i[1])
                )
            elif op == "Transpose":
                o = i[0].permute(*at["perm"])
            elif op == "Reshape":
                shp = ints(nd.input[1])
                if i[0].dim() == 3 and shp[1:3] == [16, 4]:
                    shp = [
                        shp[0],
                        64,
                        *shp[3:],
                    ]  # head: (B,64,N) -> (B,64,C,K) instead of (B,16,4,C,K)
                o = i[0].reshape(*shp)
            elif op == "Unsqueeze":
                o = i[0]
                for ax in sorted(ints(nd.input[1])):
                    o = o.unsqueeze(ax)
            elif op == "Conv":
                p = at.get("pads", [0, 0, 0, 0])
                x_in = i[0]
                if p[0] != p[2] or p[1] != p[3]:  # asymmetric ("SAME") padding
                    x_in = F.pad(x_in, (p[1], p[3], p[0], p[2]))
                    p = [0, 0, 0, 0]
                o = F.conv2d(
                    x_in,
                    i[1],
                    i[2] if len(i) > 2 else None,
                    stride=at["strides"],
                    padding=(p[0], p[1]),
                    dilation=at["dilations"],
                    groups=at["group"],
                )
            elif op == "Pad":
                p = ints(nd.input[1])
                nd_ = len(p) // 2
                assert all(v == 0 for v in p[: nd_ - 1]) and all(
                    v == 0 for v in p[nd_ : 2 * nd_ - 1]
                )
                o = F.pad(i[0], (p[nd_ - 1], p[2 * nd_ - 1]))
            elif op == "ReduceSum":
                o = torch.sum(i[0], dim=ints(nd.input[1]), keepdim=bool(at["keepdims"]))
            elif op == "ReduceMax":
                ax = ints(nd.input[1])
                if i[0].dim() == 4 and ax == [1, 2]:
                    ax = [
                        1
                    ]  # head: max over the 64 flattened positions (was axes 1,2 of a 5-D tensor)
                o = torch.amax(i[0], dim=ax, keepdim=bool(at["keepdims"]))
            elif op == "ReduceL2":
                o = torch.sqrt(
                    torch.sum(
                        i[0] * i[0], dim=ints(nd.input[1]), keepdim=bool(at["keepdims"])
                    )
                )
            else:
                raise NotImplementedError(op)
            env[nd.output[0]] = o
        return tuple(env[k] for k in self.keep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument(
        "--fuse-silu",
        action="store_true",
        help="fuse the 5-op Swish pattern into silu (no faster, and less accurate in FP16: off by default)",
    )
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument(
        "--outputs",
        default="embedding,label",
        help="comma list of ONNX outputs to keep",
    )
    a = ap.parse_args()
    from bioacoustics_model_zoo import Perch2
    import onnxruntime as ort

    path = Perch2(format="onnx", no_dft=True).tf_model.path
    keep = a.outputs.split(",")
    mdl = onnx.load(path)
    t0 = time.time()
    w = OnnxInterp(mdl, keep, fuse_silu=a.fuse_silu).eval()
    print("fused silu:", len(w.fused_silu))
    x = torch.randn(a.batch, 160000) * 0.1
    with torch.inference_mode():
        ref = w(x)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ort_out = dict(
        zip([o.name for o in sess.get_outputs()], sess.run(None, {"inputs": x.numpy()}))
    )
    for k, r in zip(keep, ref):
        print(
            f"interpreter vs onnxruntime {k}: max abs diff {np.abs(r.numpy() - ort_out[k]).max():.2e} (range {ort_out[k].min():.2f}..{ort_out[k].max():.2f})",
            flush=True,
        )
    traced = torch.jit.trace(w, x, check_trace=False)
    # FP16 overflows in the spectrogram frontend (sums of squares over the DFT), so keep all
    # ops up to and including the log-mel in FP32 and run the backbone in FP16.
    state = {"seen_log": False}

    def op_selector(op):
        if state["seen_log"]:
            return True
        if op.op_type == "log":
            state["seen_log"] = True
        return False

    precision = (
        ct.transform.FP16ComputePrecision(op_selector=op_selector)
        if not a.fp32
        else ct.precision.FLOAT32
    )
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="audio", shape=(a.batch, 160000), dtype=np.float32)],
        outputs=[ct.TensorType(name=n) for n in keep],
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.macOS14,
    )
    out = (
        HERE
        / "coreml_perch2"
        / f"b{a.batch}{'_fp32' if a.fp32 else ''}{'_fused' if a.fuse_silu else ''}{a.tag}.mlpackage"
    )
    out.parent.mkdir(exist_ok=True)
    ml.save(str(out))
    pred = ml.predict({"audio": x.numpy()})
    for n in keep:
        d = np.abs(np.asarray(pred[n]) - ort_out[n])
        print(
            f"coreml vs onnxruntime {n}: max abs diff {d.max():.4f}, mean {d.mean():.5f}"
        )
    print(f"saved {out} in {time.time()-t0:.0f}s")
    # the process can hang at interpreter shutdown after a CoreML predict: exit immediately
    import os

    os._exit(0)

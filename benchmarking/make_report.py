"""Summarize benchmarking/results.jsonl as a markdown table (printed to stdout)."""

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
LABEL = {
    "hawkears1": ("HawkEars v1", "PyTorch"),
    "hawkears2": ("HawkEars v2", "PyTorch"),
    "hawkears2_openvino": ("HawkEars v2", "OpenVINO (ONNX)"),
    "hawkears2_coreml": ("HawkEars v2", "CoreML (FP16)"),
    "perch2_tf": ("Perch v2", "TensorFlow"),
    "perch2_litert": ("Perch v2", "TFLite (LiteRT)"),
    "perch2_coreml": ("Perch v2", "CoreML (FP16 backbone)"),
    "perch2_onnx": ("Perch v2", "ONNX Runtime"),
    "birdnet3_pt": ("BirdNET v3", "PyTorch (TorchScript)"),
    "birdnet3_onnx": ("BirdNET v3", "ONNX Runtime"),
    "birdnet3_tflite": ("BirdNET v3", "TFLite (LiteRT)"),
    "birdnet3_coreml": ("BirdNET v3", "CoreML"),
}
DEV = {"cpu": "CPU only", "mps": "CPU + GPU", "all": "CPU + GPU + ANE"}

rows = defaultdict(list)
for l in open(HERE / "results.jsonl"):
    r = json.loads(l)
    rows[(r["model"], r["device"], r["threads"])].append(r)

print(
    "| Model | Format / runtime | Hardware | Time for 30 min audio (s) | Real-time factor (x) | Clips/s |"
)
print("|---|---|---|---|---|---|")
for (m, d, t), rs in rows.items():
    name, fmt = LABEL[m]
    if "tflite" in m or "litert" in m:
        fmt += f", {t} thread{'s' if t > 1 else ''}"
    times = [r["predict_s"] for r in rs]
    mean = sum(times) / len(times)
    dur = rs[0]["audio_s"]
    runs = " / ".join(f"{x:.1f}" for x in times)
    print(
        f"| {name} | {fmt} | {DEV[d]} | {mean:.1f} ({runs}) | {dur/mean:.0f} | {rs[0]['n_clips']/mean:.1f} |"
    )

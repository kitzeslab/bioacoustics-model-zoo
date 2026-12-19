"""Run the full benchmark matrix (each config in a fresh process) and write
benchmarking/results.jsonl. Then run `python benchmarking/make_report.py`.

    python benchmarking/run_all.py [--repeats 2] [--only birdnet3]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).parent
AUDIO = HERE / "audio_30min_32k.wav"  # generated, git-ignored

# (model, device, threads)
CONFIGS = [
    ("hawkears1", "cpu", 1),
    ("hawkears1", "mps", 1),
    ("hawkears2", "cpu", 1),
    ("hawkears2", "mps", 1),
    ("hawkears2_openvino", "cpu", 1),
    ("hawkears2_onnx", "cpu", 1),
    ("hawkears2_coreml", "mps", 1),
    ("hawkears2_coreml", "all", 1),
    ("perch2_tf", "cpu", 1),
    ("perch2_litert", "cpu", 1),
    ("perch2_litert", "cpu", 10),
    ("perch2_coreml", "cpu", 1),
    ("perch2_coreml", "mps", 1),
    ("perch2_coreml", "all", 1),
    ("perch2_onnx", "cpu", 1),
    ("perch2_onnx", "mps", 1),
    ("birdnet3_pt", "cpu", 1),
    ("birdnet3_pt", "mps", 1),
    ("birdnet3_onnx", "cpu", 1),
    ("birdnet3_onnx", "mps", 1),
    ("birdnet3_tflite", "cpu", 1),
    ("birdnet3_tflite", "cpu", 10),
    ("birdnet3_coreml", "cpu", 1),
    ("birdnet3_coreml", "mps", 1),
    ("birdnet3_coreml", "all", 1),
]


def make_audio(minutes=30, sr=32000):
    """30 min of audio at 32 kHz (the native rate of Perch v2 and BirdNET v3, so no
    resampling cost): the 10 s OpenSoundscape example bird recording tiled, plus
    low-level noise. Speed does not depend on audio content (except HawkEars
    post-processing, which is minor)."""
    from opensoundscape import birds_path

    x, file_sr = sf.read(birds_path, dtype="float32")
    assert file_sr == sr
    n = minutes * 60 * sr
    y = np.tile(x, n // len(x) + 1)[:n]
    y = y + np.random.default_rng(0).normal(0, 0.003, n).astype("float32")
    sf.write(AUDIO, y, sr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(HERE / "results.jsonl"))
    a = ap.parse_args()
    if not AUDIO.exists():
        make_audio()
    for model, device, threads in CONFIGS:
        if a.only not in model:
            continue
        for rep in range(a.repeats):
            cmd = [
                sys.executable,
                str(HERE / "bench.py"),
                "--model",
                model,
                "--device",
                device,
                "--threads",
                str(threads),
                "--audio",
                str(AUDIO),
                "--note",
                f"rep{rep}",
            ]
            print(" ".join(cmd[2:]), flush=True)
            p = subprocess.run(cmd, capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                print("FAILED:", p.stderr[-800:], flush=True)
                continue
            print(line[0][:300], flush=True)
            with open(a.out, "a") as f:
                f.write(line[0][7:] + "\n")

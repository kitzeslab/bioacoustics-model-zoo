r"""Bird MixIT (TF): BMZ `SeparationModel` vs Google's process_wav.py

Upstream reference: google-research/sound-separation, models/tools/process_wav.py
with models/tools/inference.py, run on Google's bird MixIT checkpoints
(models/bird_mixit/README.md):

    python3 process_wav.py --model_dir .../output_sources4 \
        --checkpoint .../output_sources4/model.ckpt-3223090 \
        --num_sources 4 --input in.wav --output out.wav

process_wav.py reads the WAV with `inference.read_wav_file` (tf.audio.decode_wav,
which accepts only integer PCM WAV; no resampling, no downmixing),
feeds it as [1, mics, samples] into the inference graph via
`tf.import_graph_def(..., input_map=...)`, and writes each source with
tf.audio.encode_wav (16-bit PCM). The models assume 22.05 kHz input; resampling
is left to the user. Defaults: --input_channels 0 (keep all channels),
--scale_input False.

BMZ: `SeparationModel.separate_audio(Audio.from_file(path, sample_rate=22050))`,
which loads with opensoundscape (librosa: mono mix by averaging, whole-file
soxr_hq resampling), clips to [-1, 1], and runs the same checkpoint through the
same graph with a feed_dict. `load_separate_write` does the same and writes each
source with soundfile (16-bit PCM by default).

The tests:
1. `test_same_graph_inputs` (all `audio_files` keys): upstream graph built
   exactly as process_wav.py builds it, but fetching the float output tensor
   instead of the encode_wav ops; BMZ given the same 22.05 kHz PCM file. Each
   recording is first prepared as a user of process_wav.py must: mono mix,
   soxr_hq to 22.05 kHz, 16-bit PCM.
2. `test_bmz_file_loading` (all keys): BMZ on the original recording (any rate,
   float or stereo) vs upstream's `inference.SeparationModel.separate()` on the
   recording mixed to mono and resampled with soxr_hq. This one passes float
   waveforms, not 16-bit files, because the model amplifies small input
   differences: 16-bit rounding of the input (1.5e-5) alone changes the output
   by up to 5e-4 (4 sources) / 7e-4 (8 sources).
3. `test_process_wav_cli`: the process_wav.py CLI itself (subprocess) vs BMZ
   `load_separate_write`, comparing the written 16-bit WAVs.
4. `test_upstream_stereo_uses_left_channel`: upstream only; pins down the stereo
   difference listed below.

Because upstream does not resample or mix to mono, the reference for those two
steps is this module's own `load_reference`, not upstream code.

Requires: tensorflow, the TF checkpoints in resources/bird_mixit_model_checkpoints/
(or BIRD_MIXIT_TF_CHECKPOINTS; see test_bird_mixit_parity.py), and a clone of
https://github.com/google-research/sound-separation given as
    SOUND_SEPARATION_REPO=/path/to/sound-separation pytest parity_tests/test_separation_model_parity.py -v
(only models/tools/ is used; `git clone --sparse` + `git sparse-checkout set models/tools` is enough).

Known differences:
- Sample rate: upstream does not resample (a 32 kHz file would run as if it
  were 22.05 kHz); BMZ resamples to 22.05 kHz with soxr_hq.
- Channels: given a stereo file, upstream separates the left channel only; BMZ
  mixes to mono. On the `stereo` recording the outputs differ by as much as
  their peak (0.019 for 4 sources, 0.025 for 8). Tests 1 and 2 give upstream
  the mono mix.
- Float WAVs: upstream cannot read them (decode_wav: "Expected 1 (PCM)"); BMZ can.
- Output files: upstream names them <output>_source{i}.wav, BMZ <input>_stem{i}.wav.

Measured agreement (tensorflow 2.21.0, opensoundscape 0.13.2, librosa 0.11.0,
sound-separation 678e737 (2024-10-02), CPU, macOS arm64; outputs peak ~3e-2,
~1 on the clipped file):
    same graph inputs, BMZ file loading: identical (0) on every recording, 4 and
        8 sources
    process_wav.py CLI vs load_separate_write: 1 LSB in the 16-bit WAVs
    upstream on stereo vs upstream on its left channel: identical (0)
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import CORNER_CASES, REPO_ROOT, assert_allclose_report

pytest.importorskip("tensorflow", reason="tensorflow not installed")

CHECKPOINT_DIR = Path(
    os.environ.get(
        "BIRD_MIXIT_TF_CHECKPOINTS",
        REPO_ROOT / "resources" / "bird_mixit_model_checkpoints",
    )
)
TF_CHECKPOINTS = {
    4: CHECKPOINT_DIR / "output_sources4" / "model.ckpt-3223090",
    8: CHECKPOINT_DIR / "output_sources8" / "model.ckpt-2178900",
}
if not (CHECKPOINT_DIR / "output_sources4" / "inference.meta").exists():
    pytest.skip(
        f"bird MixIT TF checkpoints not found in {CHECKPOINT_DIR}",
        allow_module_level=True,
    )

REPO = os.environ.get("SOUND_SEPARATION_REPO")
if not REPO:
    pytest.skip(
        "set SOUND_SEPARATION_REPO to a clone of "
        "https://github.com/google-research/sound-separation",
        allow_module_level=True,
    )
TOOLS = Path(REPO) / "models" / "tools"
if not (TOOLS / "process_wav.py").exists():
    pytest.skip(f"{TOOLS} has no process_wav.py", allow_module_level=True)

SR = 22050

# max |BMZ - upstream|, in output units (outputs peak ~3e-2; ~1 for "clipped")
SAME_INPUT_ATOL = 1e-6  # measured 0: same graph, same samples
# BMZ and the test load the recording separately, and the model amplifies input
# differences ~30-50x, so allow for float round-off in mixing and resampling
FILE_LOADING_ATOL = 1e-5
AUDIO_KEYS = (
    "native_32k",
    "resampled_48k",
    "resampled_44k1",
    "resampled_22k05",
    "dc_offset",
) + CORNER_CASES


def load_upstream_inference():
    """Upstream models/tools/inference.py, imported as a module"""
    spec = importlib.util.spec_from_file_location(
        "sound_separation_inference", TOOLS / "inference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_upstream(inference, num_sources, wav_path):
    """process_wav.py's main() with default arguments, returning the float output

    Identical to process_wav.py except that it fetches `output_wav` instead of
    running the encode_wav/write_file ops. Returns (num_sources, num_samples).
    """
    import tensorflow.compat.v1 as tf

    checkpoint = str(TF_CHECKPOINTS[num_sources])
    meta_graph_filename = str(Path(checkpoint).parent / "inference.meta")
    with tf.Graph().as_default() as g:
        saver = tf.train.import_meta_graph(meta_graph_filename)
        meta_graph_def = g.as_graph_def()

    with tf.Graph().as_default():  # process_wav: tf.reset_default_graph()
        input_wav, _ = inference.read_wav_file(str(wav_path), 0, False)
        input_wav = tf.transpose(input_wav)
        input_wav = tf.expand_dims(input_wav, axis=0)  # [1, mics, samples]
        (output_wav,) = tf.import_graph_def(
            meta_graph_def,
            name="",
            input_map={"input_audio/receiver_audio:0": input_wav},
            return_elements=["denoised_waveforms:0"],
        )
        output_wav = tf.squeeze(output_wav, 0)  # [sources, samples]
        with tf.Session() as sess:
            saver.restore(sess, checkpoint)
            return sess.run(output_wav)


def run_bmz(model, path):
    from opensoundscape import Audio

    sources = model.separate_audio(Audio.from_file(path, sample_rate=SR))
    assert all(s.sample_rate == SR for s in sources)
    return np.stack([s.samples for s in sources])


def load_reference(path):
    """Mono mix, whole-file soxr_hq to 22.05 kHz, clipped to [-1, 1], as float32"""
    import librosa
    import soundfile as sf

    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return np.clip(y, -1.0, 1.0)


def prepare_for_process_wav(path, out_path):
    """What a process_wav.py user must do first: mono, 22.05 kHz, 16-bit PCM"""
    import soundfile as sf

    sf.write(out_path, load_reference(path), SR, subtype="PCM_16")
    return str(out_path)


def report(name, actual, expected):
    print(
        f"\n[diff] {name}: max |BMZ - upstream| {np.abs(actual - expected).max():.3g}, "
        f"upstream peak {np.abs(expected).max():.3g}"
    )


@pytest.fixture(scope="module")
def inference():
    return load_upstream_inference()


@pytest.fixture(scope="module")
def prepared_files(audio_files, tmp_path_factory):
    out = tmp_path_factory.mktemp("process_wav_inputs")
    return {
        key: prepare_for_process_wav(path, out / f"{key}.wav")
        for key, path in audio_files.items()
    }


@pytest.fixture(scope="module", params=[4, 8], ids=["4src", "8src"])
def bmz_model(request):
    from bioacoustics_model_zoo import SeparationModel

    return request.param, SeparationModel(str(TF_CHECKPOINTS[request.param]))


@pytest.fixture(scope="module")
def upstream_outputs(bmz_model, inference, prepared_files):
    """Upstream output per prepared file, computed once per model"""
    n, _ = bmz_model
    return {
        key: run_upstream(inference, n, path) for key, path in prepared_files.items()
    }


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_same_graph_inputs(bmz_model, upstream_outputs, prepared_files, audio_key):
    n, model = bmz_model
    expected = upstream_outputs[audio_key]
    actual = run_bmz(model, prepared_files[audio_key])
    assert expected.shape[0] == n
    assert np.isfinite(actual).all()
    report(f"graph {n}-source {audio_key}", actual, expected)
    assert_allclose_report(
        actual, expected, atol=SAME_INPUT_ATOL, name=f"{n}-source {audio_key}"
    )


@pytest.fixture(scope="module")
def upstream_model(bmz_model, inference):
    """Upstream's own inference.SeparationModel, which takes float waveforms"""
    checkpoint = TF_CHECKPOINTS[bmz_model[0]]
    return inference.SeparationModel(
        str(checkpoint), str(checkpoint.parent / "inference.meta")
    )


@pytest.mark.parametrize("audio_key", AUDIO_KEYS)
def test_bmz_file_loading(bmz_model, upstream_model, audio_files, audio_key):
    n, model = bmz_model
    expected = upstream_model.separate(load_reference(audio_files[audio_key]))
    actual = run_bmz(model, audio_files[audio_key])
    assert np.isfinite(actual).all()
    report(f"loading {n}-source {audio_key}", actual, expected)
    assert_allclose_report(
        actual, expected, atol=FILE_LOADING_ATOL, name=f"{n}-source {audio_key}"
    )


def test_process_wav_cli(bmz_model, prepared_files, tmp_path):
    """process_wav.py run as documented vs BMZ load_separate_write: written WAVs"""
    import soundfile as sf

    n, model = bmz_model
    src = prepared_files["resampled_22k05"]
    checkpoint = TF_CHECKPOINTS[n]
    upstream_out = tmp_path / "upstream" / "out.wav"
    upstream_out.parent.mkdir()
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "process_wav.py"),
            "--model_dir",
            str(checkpoint.parent),
            "--checkpoint",
            str(checkpoint),
            "--num_sources",
            str(n),
            "--input",
            src,
            "--output",
            str(upstream_out),
        ],
        check=True,
        capture_output=True,
    )
    bmz_out = tmp_path / "bmz" / "in.wav"
    bmz_out.parent.mkdir()
    model.load_separate_write(src, bmz_out)

    for i in range(n):
        up, up_sr = sf.read(upstream_out.with_stem(f"out_source{i}"), dtype="int16")
        bm, bm_sr = sf.read(bmz_out.with_stem(f"in_stem{i}"), dtype="int16")
        assert up_sr == bm_sr == SR
        report(f"cli {n}-source source{i} (int16)", bm.astype(int), up.astype(int))
        # at most 1 LSB from int16 rounding conventions
        assert_allclose_report(bm, up, atol=1, name=f"{n}-source source{i} (int16)")


def test_upstream_stereo_uses_left_channel(
    bmz_model, inference, audio_files, upstream_outputs, tmp_path
):
    """Known difference: upstream ignores all but the left channel; BMZ mixes to mono

    Upstream only; not a BMZ check.
    """
    import librosa
    import soundfile as sf

    n, _ = bmz_model
    y, sr = sf.read(audio_files["stereo"], dtype="float32")
    y = librosa.resample(y.T, orig_sr=sr, target_sr=SR, res_type="soxr_hq").T
    sf.write(tmp_path / "stereo.wav", y, SR, subtype="PCM_16")
    sf.write(tmp_path / "left.wav", y[:, 0], SR, subtype="PCM_16")
    stereo = run_upstream(inference, n, tmp_path / "stereo.wav")
    left = run_upstream(inference, n, tmp_path / "left.wav")
    assert_allclose_report(
        stereo, left, atol=SAME_INPUT_ATOL, name=f"{n}-source stereo vs left"
    )
    # the mono mix BMZ uses really is a different input
    assert np.abs(stereo - upstream_outputs["stereo"]).max() > 1e-3

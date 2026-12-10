"""BatDetect2: BMZ `BatDetect2` vs the upstream `batdetect2` package (v2 API)

Upstream reference: `batdetect2.BatDetect2API` loaded from the same default
checkpoint as BMZ, run on files the way `BatDetect2API.process_file` and the
`batdetect2 predict` CLI do:

    api = BatDetect2API.from_checkpoint(None)
    clip_dets = api.process_files([path], detection_threshold=t)  # one per clip

Upstream preprocessing (`inference.process_file_list`): files are split into
0.5 s clips (`InferenceConfig.clipping`: no overlap; a trailing clip that runs
past the end of the file is dropped). Each clip is loaded with `soundevent`,
keeps channel 0 only, and is resampled to 256 kHz with
`scipy.signal.resample_poly`. The checkpoint's preprocessor then computes an
STFT (2 ms Hann window, 75% overlap), crops 10-120 kHz, applies PCEN and
spectral mean subtraction over the clip, and resizes to 128 frequency bins at
1000 frames/s. The detector gives detection, class and feature maps; the
postprocessor picks peaks (NMS kernel 9, top 100 per second) above the
detection threshold.

BMZ uses the same checkpoint, preprocessor, detector and postprocessor objects
(`BatDetect2.bd` is a `BatDetect2API`). Only clipping and audio loading are
BMZ's own: OpenSoundscape loads each clip, mixes channels to mono, and
resamples with librosa `res_type="polyphase"` (`scipy.signal.resample_poly`).

What is compared:
- checkpoint weights, classes and preprocessing/postprocessing configs;
- spectrograms (the detector's input) for every clip;
- detections: `BatDetect2.detect` and `.features` vs upstream `process_files`
  at the same threshold, matched by time and low frequency; detection scores,
  class scores and features of matched detections;
- clip scores: `BatDetect2.predict(agg="max")` (max class score over the
  clip's detections at threshold 0) vs the same reduction of upstream's
  threshold-0 detections.

Besides the shared `conftest.audio_files` recordings (bird audio at 32 kHz:
nothing in the 10-120 kHz band, so scores are low), the test uses BatDetect2's
own example recordings (macaodha/batdetect2 `example_data/audio`, commit
0dba8a6; three 0.5 s recordings of Myotis mystacinus at 500 kHz and of
Eptesicus serotinus and Rhinolophus ferrumequinum at 384 kHz):
- "bat_500k": the M. mystacinus file as is (16-bit PCM, one clip);
- "bat_384k": the three concatenated at 384 kHz (1.5 s, three clips);
- "bat_256k": "bat_384k" resampled to 256 kHz, the model's rate (no
  resampling by either side).

Requires: pip install --pre --upgrade batdetect2 (tested with 2.0.0b3).
On Apple silicon, upstream's Lightning Trainer chooses MPS, where the
postprocessor fails (`aten::take` is not implemented); this module sets
DISABLE_MPS=1 so upstream runs on CPU, as BMZ does.

Known differences:
- Clip length changes the results, because PCEN and spectral mean subtraction
  run over the whole clip. BMZ's default `sample_duration` is upstream's 0.5 s;
  it used to be 10 s. On "bat_384k" (above 0.3), 10 s clips give 37 detections
  and 0.5 s clips 45, 21 of them in the same place, with detection scores
  differing by up to 0.17 and class scores by up to 0.31. (That file joins three
  recordings, which may exaggerate the effect.) `test_long_clip_length` checks
  that 10 s clips match upstream `process_audio` on the whole recording.
- BMZ also returns the trailing partial clip of a file; upstream's
  `process_files` drops it, and raises TypeError on a file shorter than 0.5 s.
  Only upstream's clips are compared, and "short_0s2" is compared with upstream
  `process_audio` on the whole file.
- Stereo: upstream keeps channel 0; BMZ mixes channels to mono. The test gives
  upstream the mono mix.

Measured agreement (batdetect2 2.0.0b3, BMZ 0.13.2, opensoundscape 0.13.2,
torch 2.11, CPU, macOS arm64; maximum absolute differences; detections above
0.1):
    bat recordings:  spectrograms 4.8e-5 (values up to 3.7), detection and
                     class scores 1.7e-6, features 1.9e-5 (values up to 15),
                     clip scores 1.5e-6; same detections
    silence:         identical
    0.2 s file:      scores 2e-4, features 2.1e-3; same detections
    bird recordings: spectrograms 0.09, scores 0.011, features 0.075, clip
                     scores 0.048; under 2% of detections on one side only
                     (peaks that shift by up to 3 ms count as the same)

The bird recordings agree less well because almost all of the model's frequency
range is empty in them, and PCEN scales up the rounding noise found there.
Audio loaded by BMZ and upstream differs by 7e-9 (checked on one clip of
"native_32k"); adding random noise of 1e-8 to upstream's own input changes its
spectrogram by 0.08. So these cases test for crashes and gross errors, and the
bat recordings are the precise test.

Before BMZ resampled with "polyphase" (it used OpenSoundscape's default,
soxr_hq), detections on "bat_384k" differed by up to 2.9e-3 in detection
scores, 4.9e-3 in class scores and 0.024 in features.
"""

import os
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from conftest import (
    CORNER_CASES,
    assert_allclose_report,
    assert_same_top_k,
    record_score_diffs,
)

batdetect2 = pytest.importorskip(
    "batdetect2", reason="upstream `batdetect2` package not installed"
)
if not hasattr(batdetect2, "BatDetect2API"):
    pytest.skip("needs batdetect2 >= 2.0 (BatDetect2API)", allow_module_level=True)

EXAMPLE_AUDIO_URL = (
    "https://raw.githubusercontent.com/macaodha/batdetect2/"
    "0dba8a67849a8aed68ffff176c5efaf40e5b7465/example_data/audio/"
)
EXAMPLE_FILES = (
    "20170701_213954-MYOMYS-LR_0_0.5.wav",
    "20180530_213516-EPTSER-LR_0_0.5.wav",
    "20180627_215323-RHIFER-LR_0_0.5.wav",
)

DETECTION_THRESHOLD = 0.1  # for the detection comparison

# (spectrogram atol, detection/class score atol, feature atol, clip score atol,
# box rtol, max fraction of detections found by only one side) per test
# recording; see the module docstring for measured values
BAT = (2e-4, 1e-5, 1e-4, 1e-5, 1e-5, 0)
EXACT = (1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 0)
# nothing above 16 kHz: differences are amplified rounding noise
NO_SIGNAL = (0.1, 0.01, 0.05, 0.02, 0.01, 0.02)
TOLERANCES = {
    "bat_256k": BAT,
    "bat_384k": BAT,
    "bat_500k": BAT,
    "native_32k": NO_SIGNAL,
    "dc_offset": NO_SIGNAL,
    "resampled_48k": NO_SIGNAL,
    "resampled_44k1": (0.2, 0.015, 0.1, 0.1, 0.01, 0.02),
    "resampled_22k05": (0.15, 0.01, 0.1, 0.02, 0.01, 0.02),
    "short_0s2": (0.1, 1e-3, 0.01, 1e-3, 0.002, 0),
    "silence": EXACT,
    "stereo": NO_SIGNAL,
    "clipped": (0.1, 0.01, 0.05, 0.05, 0.01, 0.02),
    "nonstandard_37k": (0.25, 0.03, 0.2, 0.03, 0.01, 0.02),
}
assert set(CORNER_CASES) <= set(TOLERANCES)


@pytest.fixture(scope="module", autouse=True)
def upstream_on_cpu():
    """Keep Lightning (used by upstream's process_files) off MPS"""
    from lightning.fabric.accelerators.mps import MPSAccelerator

    old = os.environ.get("DISABLE_MPS")
    os.environ["DISABLE_MPS"] = "1"
    MPSAccelerator.is_available.cache_clear()
    yield
    if old is None:
        del os.environ["DISABLE_MPS"]
    else:
        os.environ["DISABLE_MPS"] = old
    MPSAccelerator.is_available.cache_clear()


@pytest.fixture(scope="module")
def all_audio(audio_files, tmp_path_factory):
    """conftest's recordings plus the bat recordings described in the docstring

    Returns {key: (bmz_path, upstream_path)}; the paths differ only for
    "stereo", where upstream gets the mono mix (see module docstring).
    """
    import librosa

    out = tmp_path_factory.mktemp("batdetect2_audio")
    for name in EXAMPLE_FILES:
        urllib.request.urlretrieve(EXAMPLE_AUDIO_URL + name, out / name)

    parts = []
    for name in EXAMPLE_FILES:
        y, sr = sf.read(out / name, dtype="float32")
        if sr != 384000:
            y = librosa.resample(y, orig_sr=sr, target_sr=384000, res_type="soxr_vhq")
        parts.append(y)
    bat = np.concatenate(parts)
    sf.write(out / "bat_384k.wav", bat, 384000, subtype="FLOAT")
    bat_256k = librosa.resample(
        bat, orig_sr=384000, target_sr=256000, res_type="soxr_vhq"
    )
    sf.write(out / "bat_256k.wav", bat_256k, 256000, subtype="FLOAT")

    files = {k: (p, p) for k, p in audio_files.items()}
    files["bat_500k"] = (str(out / EXAMPLE_FILES[0]),) * 2
    files["bat_384k"] = (str(out / "bat_384k.wav"),) * 2
    files["bat_256k"] = (str(out / "bat_256k.wav"),) * 2

    stereo, sr = sf.read(audio_files["stereo"], dtype="float32")
    sf.write(out / "stereo_mono_mix.wav", stereo.mean(axis=1), sr, subtype="FLOAT")
    files["stereo"] = (audio_files["stereo"], str(out / "stereo_mono_mix.wav"))
    return files


@pytest.fixture(scope="module")
def upstream_model():
    return batdetect2.BatDetect2API.from_checkpoint(None)


@pytest.fixture(scope="module")
def bmz_model(upstream_model):
    import torch

    from bioacoustics_model_zoo import BatDetect2

    model = BatDetect2()
    model.device = torch.device("cpu")
    return model


@pytest.fixture(scope="module")
def upstream_detections(upstream_model):
    """Upstream per-clip detections for (path, threshold), computed once"""
    cache = {}

    def get(path, threshold):
        if (path, threshold) not in cache:
            if upstream_clips(upstream_model, path):
                result = upstream_model.process_files(
                    [path], detection_threshold=threshold
                )
            else:  # too short for process_files
                result = process_whole_file(upstream_model, path, threshold)
            cache[path, threshold] = result
        return cache[path, threshold]

    return get


def upstream_clips(api, path):
    """The clips that upstream's process_files makes from a file"""
    from batdetect2.inference import get_clips_from_files

    cc = api.inference_config.clipping
    return get_clips_from_files(
        [path],
        duration=cc.duration,
        overlap=cc.overlap,
        max_empty=cc.max_empty,
        discard_empty=cc.discard_empty,
    )


def process_whole_file(api, path, threshold):
    """Upstream process_audio on a whole file as a single clip, in the layout of
    process_files"""
    dets = api.process_audio(api.load_audio(path), detection_threshold=threshold)
    clip = SimpleNamespace(start_time=0.0, end_time=sf.info(path).duration)
    return [SimpleNamespace(clip=clip, detections=dets)]


def upstream_detection_table(clip_detections):
    """Upstream detections as arrays in BMZ's layout, sorted by (start, low freq)

    Returns dict of arrays: "box" (n, 4: start_time, low_freq, end_time,
    high_freq; times relative to the file), "score" (n,), "class_scores"
    (n, n_classes), "features" (n, n_features).
    """
    dets = [d for clip in clip_detections for d in clip.detections]
    if not dets:
        return None
    box = np.array([d.geometry.coordinates for d in dets], dtype=np.float64)
    order = np.lexsort((box[:, 1], box[:, 0]))
    return {
        "box": box[order],
        "score": np.array([d.detection_score for d in dets])[order],
        "class_scores": np.stack([d.class_scores for d in dets])[order],
        "features": np.stack([d.features for d in dets])[order],
    }


def bmz_detection_table(model, path, threshold):
    """BMZ detections as arrays, in the same layout as upstream_detection_table"""
    dets = model.detect(path, detection_threshold=threshold)
    if len(dets) == 0:
        return None
    feats = model.features(path, detection_threshold=threshold)
    cols = ["start_time", "low_frequency", "end_time", "high_frequency"]
    dets = dets.sort_values(["start_time", "low_frequency"], kind="stable")
    feats = feats.sort_values(["start_time", "low_frequency"], kind="stable")
    np.testing.assert_array_equal(dets[cols].values, feats[cols].values)
    return {
        "box": dets[cols].to_numpy(dtype=np.float64),
        "score": dets["detection_score"].to_numpy(dtype=np.float64),
        "class_scores": dets[model.classes].to_numpy(dtype=np.float64),
        "features": feats[list(range(model.embedding_size))].to_numpy(dtype=np.float64),
    }


def match_detections(bmz, up, max_unmatched):
    """Pair BMZ and upstream detections at the same place

    Detections that share start time and low frequency are paired first. The rest
    are paired with the nearest one left within 3 frames (3 ms) and 1 frequency
    bin: rounding noise can move the peak of a flat-topped detection that far. At
    most the fraction max_unmatched of all detections may be left unpaired.

    Returns:
        (bmz index, upstream index, n_same): index arrays of the pairs. The first
        n_same pairs are at exactly the same place; the rest are shifted.
    """

    def keys(table):
        if table is None:
            return {}
        return {
            (round(t * 1e5), round(f)): i
            for i, (t, f) in enumerate(table["box"][:, :2])
        }

    kb, ku = keys(bmz), keys(up)
    same = sorted(set(kb) & set(ku))
    assert same, f"no shared detections: BMZ {len(kb)}, upstream {len(ku)}"
    pairs = [(kb[k], ku[k]) for k in same]
    only_bmz = [kb[k] for k in sorted(set(kb) - set(ku))]
    only_up = [ku[k] for k in sorted(set(ku) - set(kb))]

    # distance in frames (1 ms) or frequency bins ((120 - 10) kHz / 128)
    candidates = []
    for i in only_bmz:
        for j in only_up:
            dt, df = np.abs(bmz["box"][i, :2] - up["box"][j, :2]) / (1e-3, 859.375)
            if dt < 3.5 and df < 1.5:
                candidates.append((max(dt, df), i, j))
    for _, i, j in sorted(candidates):
        if i in only_bmz and j in only_up:
            pairs.append((i, j))
            only_bmz.remove(i)
            only_up.remove(j)

    n_unmatched = len(only_bmz) + len(only_up)
    fraction = n_unmatched / (len(pairs) + n_unmatched)
    assert fraction <= max_unmatched, (
        f"{len(only_bmz)} detections only in BMZ and {len(only_up)} only in "
        f"upstream, {len(pairs)} shared. Scores: BMZ "
        f"{bmz['score'][only_bmz][:5].tolist() if only_bmz else []}, upstream "
        f"{up['score'][only_up][:5].tolist() if only_up else []}"
    )
    ib, iu = np.array(pairs).T
    return ib, iu, len(same)


def test_same_checkpoint_and_configs(upstream_model, bmz_model):
    up_state = upstream_model.model.state_dict()
    bmz_state = bmz_model.bd.model.state_dict()
    assert set(up_state) == set(bmz_state)
    differing = [
        k
        for k in up_state
        if not np.array_equal(up_state[k].cpu().numpy(), bmz_state[k].cpu().numpy())
    ]
    assert not differing, f"weights differ in {differing[:5]}"
    assert list(bmz_model.classes) == list(upstream_model.targets.class_names)
    assert bmz_model.bd.model_config == upstream_model.model_config
    assert bmz_model.preprocessor.sample_rate == upstream_model.audio_config.samplerate
    # BMZ resamples as upstream does (scipy.signal.resample_poly)
    assert upstream_model.audio_config.resample.method == "poly"
    load_params = bmz_model.preprocessor.pipeline["load_audio"].params
    assert load_params["resample_type"] == "polyphase"


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_spectrograms_match(upstream_model, bmz_model, all_audio, audio_key):
    """The detector's input, per clip"""
    from batdetect2.inference.dataset import build_inference_dataset

    spec_atol = TOLERANCES[audio_key][0]
    bmz_path, up_path = all_audio[audio_key]
    clips = upstream_clips(upstream_model, up_path)
    dataset = build_inference_dataset(
        clips,
        audio_loader=upstream_model.audio_loader,
        preprocessor=upstream_model.preprocessor,
    )
    up = [dataset[i].spec.numpy() for i in range(len(dataset))]
    up_starts = [c.start_time for c in clips]
    if not clips:  # too short for process_files
        audio = upstream_model.load_audio(up_path)
        up = [upstream_model.generate_spectrogram(audio).numpy()]
        up_starts = [0.0]

    bmz_starts, bmz = [], []
    for batch in bmz_model.predict_dataloader([bmz_path]):
        for sample in batch:
            bmz_starts.append(sample.start_time)
            bmz.append(sample.data.numpy())

    # BMZ keeps the trailing partial clip; upstream drops it
    n = len(up)
    assert len(bmz) in (n, n + 1), f"BMZ has {len(bmz)} clips, upstream {n}"
    np.testing.assert_allclose(bmz_starts[:n], up_starts, atol=1e-9)
    assert_allclose_report(
        np.stack(bmz[:n]), np.stack(up), atol=spec_atol, name="spectrograms"
    )


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_detections_match(upstream_detections, bmz_model, all_audio, audio_key):
    _, score_atol, feature_atol, _, box_rtol, max_unmatched = TOLERANCES[audio_key]
    bmz_path, up_path = all_audio[audio_key]
    t = DETECTION_THRESHOLD
    up = upstream_detection_table(upstream_detections(up_path, t))
    bmz = bmz_detection_table(bmz_model, bmz_path, t)
    if bmz is not None:
        # BMZ's trailing partial clip has no upstream counterpart
        last_up_clip_end = upstream_detections(up_path, t)[-1].clip.end_time
        keep = bmz["box"][:, 0] < last_up_clip_end
        bmz = {k: v[keep] for k, v in bmz.items()}

    ib, iu, n_same = match_detections(bmz, up, max_unmatched)
    record_score_diffs(
        "BatDetect2",
        audio_key,
        bmz["score"][ib, None],
        up["score"][iu, None],
        "sigmoid",
        name="detection scores",
    )
    assert_allclose_report(
        bmz["score"][ib], up["score"][iu], atol=score_atol, name="detection scores"
    )
    # boxes, class scores and features: only for detections that did not shift
    ib, iu = ib[:n_same], iu[:n_same]
    np.testing.assert_allclose(bmz["box"][ib], up["box"][iu], rtol=box_rtol)
    record_score_diffs(
        "BatDetect2",
        audio_key,
        bmz["class_scores"][ib],
        up["class_scores"][iu],
        "sigmoid",
        name="class scores",
    )
    assert_allclose_report(
        bmz["class_scores"][ib],
        up["class_scores"][iu],
        atol=score_atol,
        name="class scores",
    )
    assert_allclose_report(
        bmz["features"][ib], up["features"][iu], atol=feature_atol, name="features"
    )


@pytest.mark.parametrize("audio_key", list(TOLERANCES))
def test_clip_scores_match(upstream_detections, bmz_model, all_audio, audio_key):
    clip_atol = TOLERANCES[audio_key][3]
    bmz_path, up_path = all_audio[audio_key]
    up_clips = upstream_detections(up_path, 0)
    up = np.array(
        [np.max([d.class_scores for d in c.detections], axis=0) for c in up_clips]
    )
    bmz = bmz_model.predict([bmz_path], agg="max")

    n = len(up)
    assert len(bmz) in (n, n + 1), f"BMZ has {len(bmz)} clips, upstream {n}"
    starts = bmz.index.get_level_values("start_time").to_numpy()[:n]
    np.testing.assert_allclose(starts, [c.clip.start_time for c in up_clips])
    record_score_diffs(
        "BatDetect2", audio_key, bmz.values[:n], up, "sigmoid", name="clip scores"
    )
    assert_allclose_report(bmz.values[:n], up, atol=clip_atol, name="clip scores")
    if audio_key.startswith("bat_"):
        assert_same_top_k(bmz.values[:n], up, k=3)


def test_default_clip_length(upstream_model, bmz_model):
    assert (
        bmz_model.preprocessor.sample_duration
        == upstream_model.inference_config.clipping.duration
    )


def test_long_clip_length(upstream_model, all_audio):
    """BMZ with 10 s clips vs upstream process_audio on a whole file"""
    import torch

    from bioacoustics_model_zoo import BatDetect2

    model = BatDetect2(sample_duration=10)
    model.device = torch.device("cpu")
    bmz_path, up_path = all_audio["bat_384k"]
    assert sf.info(up_path).duration <= model.preprocessor.sample_duration
    _, score_atol, feature_atol, _, box_rtol, max_unmatched = TOLERANCES["bat_384k"]
    t = DETECTION_THRESHOLD
    up = upstream_detection_table(process_whole_file(upstream_model, up_path, t))
    bmz = bmz_detection_table(model, bmz_path, t)
    ib, iu, n_same = match_detections(bmz, up, max_unmatched)
    np.testing.assert_allclose(bmz["box"][ib], up["box"][iu], rtol=box_rtol)
    for name, atol in [
        ("score", score_atol),
        ("class_scores", score_atol),
        ("features", feature_atol),
    ]:
        assert_allclose_report(bmz[name][ib], up[name][iu], atol=atol, name=name)

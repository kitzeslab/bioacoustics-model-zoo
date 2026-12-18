"""Tests of Perch2's `format` argument: auto-selection and the runtime backends (mocked)"""

import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from bioacoustics_model_zoo import perch_v2
from bioacoustics_model_zoo.perch_v2 import (
    Perch2,
    _CoreMLBackend,
    _ONNXBackend,
    _Perch2Backend,
    _resolve_perch2_format,
)

ALL = {"onnxruntime", "tensorflow", "ai_edge_litert", "coremltools"}


def _resolve(installed, cuda=False, mps=False, coreml_hosted=False, **kwargs):
    """run the auto resolver with fake hardware and installed packages"""
    real_find_spec = importlib.util.find_spec

    def find_spec(name, *a, **k):
        if name in ALL:
            return object() if name in installed else None
        return real_find_spec(name, *a, **k)

    handle = dict(perch_v2.PERCH2_COREML_HF_HANDLE)
    handle["revision"] = "a" * 40 if coreml_hosted else None
    with (
        patch("torch.cuda.is_available", return_value=cuda),
        patch("torch.backends.mps.is_available", return_value=mps),
        patch("importlib.util.find_spec", find_spec),
        patch.object(perch_v2, "PERCH2_COREML_HF_HANDLE", handle),
    ):
        return _resolve_perch2_format("auto", **kwargs)


class TestAutoFormat:
    def test_cpu_prefers_onnx(self):
        assert _resolve(ALL) == "onnx"

    def test_cpu_falls_back_to_tensorflow_then_litert(self):
        assert _resolve({"tensorflow", "ai_edge_litert"}) == "tensorflow"
        assert _resolve({"ai_edge_litert"}) == "litert"

    def test_cuda_uses_tensorflow(self):
        assert _resolve(ALL, cuda=True) == "tensorflow"
        assert _resolve({"onnxruntime"}, cuda=True) == "onnx"

    def test_device_cuda_uses_tensorflow(self):
        assert _resolve(ALL, device="cuda") == "tensorflow"

    def test_device_cpu_on_cuda_machine_uses_onnx(self):
        assert _resolve(ALL, cuda=True, device="cpu") == "onnx"

    def test_version_implies_tensorflow(self):
        assert _resolve(ALL, version=1) == "tensorflow"

    def test_mps_uses_coreml_only_once_hosted(self):
        assert _resolve(ALL, mps=True, coreml_hosted=True) == "coreml"
        assert _resolve(ALL, mps=True, coreml_hosted=False) == "onnx"
        assert _resolve(ALL - {"coremltools"}, mps=True, coreml_hosted=True) == "onnx"

    def test_headless_needs_onnx(self):
        assert _resolve(ALL, headless=True) == "onnx"
        with pytest.raises(ImportError, match="requires"):
            _resolve({"tensorflow"}, headless=True)

    def test_nothing_installed(self):
        with pytest.raises(ImportError, match="pip install onnxruntime"):
            _resolve(set())

    def test_explicit_format_is_kept(self):
        assert _resolve_perch2_format("litert") == "litert"

    def test_invalid_format(self):
        with pytest.raises(ValueError, match="format must be one of"):
            _resolve_perch2_format("keras")


class FakeBackend(_Perch2Backend):
    """returns fixed outputs and records the requested names"""

    def __init__(self, available=perch_v2.ALL_OUTPUTS):
        self.available = available
        self.requested = []

    def __call__(self, clips, names):
        self.check(names)
        self.requested.append(list(names))
        n = len(clips)
        full = {
            "label": np.ones((n, 3), np.float32),
            "embedding": np.full((n, 1536), 2, np.float32),
            "spatial_embedding": np.zeros((n, 5, 3, 1536), np.float32),
            "spectrogram": np.zeros((n, 4, 4), np.float32),
        }
        return {k: full[k] for k in names}


@pytest.fixture
def labels_csv(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("label\nsp1\nsp2\nsp3\n")
    return str(path)


def make_model(labels_csv, backend=None, **kwargs):
    kwargs.setdefault("format", "onnx")
    backend = backend or FakeBackend()
    with (
        patch.object(Perch2, "_load_other", return_value=backend),
        patch.object(perch_v2, "_perch2_labels_path", return_value=labels_csv),
    ):
        return Perch2(**kwargs)


def batch(n=2):
    return [SimpleNamespace(data=SimpleNamespace(samples=np.zeros(160000)))] * n


class TestPerch2Backends:
    def test_non_tf_format_attributes(self, labels_csv):
        model = make_model(labels_csv)
        assert model.format == "onnx"
        assert list(model.classes) == ["sp1", "sp2", "sp3"]
        assert model.sample_rate == 32000 and model.sample_duration == 5
        assert model.preprocessor.pipeline["load_audio"].params["resample_type"] == (
            "polyphase"
        )

    def test_only_requested_outputs_are_computed(self, labels_csv):
        backend = FakeBackend()
        model = make_model(labels_csv, backend)
        out = model.batch_forward(batch(), targets=("embedding",))
        assert list(out) == ["embedding"]
        assert backend.requested == [["embedding"]]

    def test_reserved_key_is_label(self, labels_csv):
        backend = FakeBackend()
        model = make_model(labels_csv, backend)
        out = model.batch_forward(batch(), targets=(-1,))
        assert out[-1].shape == (2, 3)
        assert backend.requested == [["label"]]

    def test_custom_classifier(self, labels_csv):
        backend = FakeBackend()
        model = make_model(labels_csv, backend)
        model.change_classes(["a", "b"])
        out = model.batch_forward(batch(), targets=(-1, "custom_classifier"))
        assert out[-1].shape == (2, 2)
        assert backend.requested == [["embedding"]]

    def test_headless(self, labels_csv):
        backend = FakeBackend(
            available=("embedding", "spatial_embedding", "spectrogram")
        )
        model = make_model(labels_csv, backend, headless=True)
        assert len(model.classes) == 0
        assert model.batch_forward(batch(), targets=("embedding",))[
            "embedding"
        ].shape == (
            2,
            1536,
        )
        with pytest.raises(ValueError, match="headless"):
            model.batch_forward(batch(), targets=("label",))

    def test_headless_requires_onnx(self, labels_csv):
        with pytest.raises(ValueError, match="headless"):
            make_model(labels_csv, format="litert", headless=True)

    def test_unavailable_output_raises(self):
        backend = FakeBackend(available=("label", "embedding"))
        with pytest.raises(ValueError, match="spectrogram"):
            backend(np.zeros((1, 160000), np.float32), ["spectrogram"])

    def test_coreml_without_hosted_model_needs_path(self, labels_csv):
        unhosted = {**perch_v2.PERCH2_COREML_HF_HANDLE, "revision": None}
        with (
            patch.object(perch_v2, "_perch2_labels_path", return_value=labels_csv),
            patch.object(perch_v2, "PERCH2_COREML_HF_HANDLE", unhosted),
            patch.dict(sys.modules, {"coremltools": MagicMock()}),
        ):
            with pytest.raises(ValueError, match="coreml_path"):
                Perch2(format="coreml")

    def test_version_ignored_warning(self, labels_csv):
        with pytest.warns(UserWarning, match="version is ignored"):
            make_model(labels_csv, version=1, format="litert")


def fake_ort(outputs):
    """a fake onnxruntime whose session returns arrays for the requested outputs"""
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name="inputs")]
    session.get_outputs.return_value = [SimpleNamespace(name=n) for n in outputs]
    session.run.side_effect = lambda names, feed: [
        np.full((len(feed["inputs"]), 2), i) for i, _ in enumerate(names)
    ]
    ort = types.ModuleType("onnxruntime")
    ort.InferenceSession = MagicMock(return_value=session)
    return ort, session


def test_onnx_backend_requests_only_needed_outputs():
    ort, session = fake_ort(perch_v2.ALL_OUTPUTS)
    with patch.dict(sys.modules, {"onnxruntime": ort}):
        backend = _ONNXBackend("model.onnx")
    out = backend(np.zeros((3, 160000), np.float32), ["label", "embedding"])
    assert session.run.call_args[0][0] == ["label", "embedding"]
    assert set(out) == {"label", "embedding"} and out["label"].shape == (3, 2)
    ort.InferenceSession.assert_called_once_with(
        "model.onnx", providers=["CPUExecutionProvider"]
    )


def test_coreml_backend_pads_the_last_batch():
    model = MagicMock()
    desc = SimpleNamespace(
        name="audio",
        type=SimpleNamespace(multiArrayType=SimpleNamespace(shape=[4, 160000])),
    )
    model.get_spec.return_value = SimpleNamespace(
        description=SimpleNamespace(input=[desc])
    )
    model.predict.side_effect = lambda feed: {
        "label": np.ones((4, 3)),
        "embedding": np.ones((4, 1536)),
    }
    ct = types.ModuleType("coremltools")
    ct.ComputeUnit = SimpleNamespace(CPU_AND_GPU="cpu_and_gpu")
    ct.models = SimpleNamespace(MLModel=MagicMock(return_value=model))
    with patch.dict(sys.modules, {"coremltools": ct}):
        backend = _CoreMLBackend("x.mlpackage")
    out = backend(np.zeros((6, 160000), np.float32), ["label", "embedding"])
    assert out["label"].shape == (6, 3) and out["embedding"].shape == (6, 1536)
    assert model.predict.call_count == 2
    assert all(
        c[0][0]["audio"].shape == (4, 160000) for c in model.predict.call_args_list
    )
    with pytest.raises(ValueError, match="spatial_embedding"):
        backend(np.zeros((1, 160000), np.float32), ["spatial_embedding"])


class TestDeprecatedClasses:
    def test_perch2onnx_warns_and_uses_onnx(self, labels_csv):
        from bioacoustics_model_zoo import Perch2ONNX

        with (
            patch.object(Perch2, "_load_other", return_value=FakeBackend()) as load,
            patch.object(perch_v2, "_perch2_labels_path", return_value=labels_csv),
            pytest.warns(DeprecationWarning, match="Perch2ONNX is deprecated"),
        ):
            model = Perch2ONNX(no_dft=False)
        assert isinstance(model, Perch2) and model.format == "onnx"
        assert load.call_args[0] == ("onnx", False, False, 1, None)

    def test_perch2litert_warns_and_uses_litert(self, labels_csv):
        from bioacoustics_model_zoo import Perch2LiteRT

        with (
            patch.object(Perch2, "_load_other", return_value=FakeBackend()) as load,
            patch.object(perch_v2, "_perch2_labels_path", return_value=labels_csv),
            pytest.warns(DeprecationWarning, match="Perch2LiteRT is deprecated"),
        ):
            model = Perch2LiteRT(num_tflite_threads=3)
        assert model.format == "litert"
        assert load.call_args[0] == ("litert", False, True, 3, None)

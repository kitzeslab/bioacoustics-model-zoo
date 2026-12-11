"""Tests for Perch2LiteRT labels and existing inference behavior."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

try:
    import opensoundscape  # noqa: F401
    from bioacoustics_model_zoo.perch_v2_litert import Perch2LiteRT

    HAS_TEST_DEPS = True
except ImportError:
    HAS_TEST_DEPS = False

LABEL_REVISION = "7ba46c747c8704e0f39db43a5ace44445a6a6def"
MODEL_REVISION = "da88bf8c37c0b3068fc706fe509f633b9fbd28c1"
CLASS_COUNT = 14795
MOCK_CLASSES = ["Zvenella yunnana", "Acoustic_guitar", "Abavorana luctuosa"] + [
    f"Species {i}" for i in range(CLASS_COUNT - 3)
]
AUDIO = "tests/data/birds_10s.wav"


@pytest.fixture
def fake_files(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("inat2024_fsd50k\n" + "\n".join(MOCK_CLASSES) + "\n")
    model = tmp_path / "model.tflite"
    model.write_bytes(b"mock checkpoint")
    return labels, model


@pytest.fixture
def fake_interpreter():
    runner = MagicMock(
        return_value={
            "label": np.arange(CLASS_COUNT, dtype=np.float32).reshape(1, -1),
            "embedding": np.arange(1536, dtype=np.float32).reshape(1, -1),
            "spatial_embedding": np.arange(16 * 4 * 1536, dtype=np.float32).reshape(
                1, 16, 4, 1536
            ),
            "spectrogram": np.arange(500 * 128, dtype=np.float32).reshape(1, 500, 128),
        }
    )
    instance = MagicMock()
    instance.get_input_details.return_value = [{"dtype": np.float32}]
    instance.get_signature_list.return_value = {
        "serving_default": {"inputs": ["inputs"]}
    }
    instance.get_signature_runner.return_value = runner
    interpreter_class = MagicMock(return_value=instance)
    module = types.ModuleType("ai_edge_litert")
    submodule = types.ModuleType("ai_edge_litert.interpreter")
    submodule.Interpreter = interpreter_class
    module.interpreter = submodule
    return {
        "ai_edge_litert": module,
        "ai_edge_litert.interpreter": submodule,
    }, interpreter_class


@pytest.fixture
def model_and_download(fake_files, fake_interpreter):
    labels, checkpoint = fake_files
    modules, interpreter_class = fake_interpreter
    with (
        patch.dict(sys.modules, modules),
        patch(
            "huggingface_hub.hf_hub_download",
            side_effect=[str(labels), str(checkpoint)],
        ) as download,
    ):
        model = Perch2LiteRT(num_tflite_threads=2)
    return model, download, interpreter_class


@pytest.mark.skipif(not HAS_TEST_DEPS, reason="LiteRT model dependencies unavailable")
class TestPerch2LiteRT:
    def test_initialization_and_pinned_downloads(self, model_and_download, fake_files):
        model, download, interpreter_class = model_and_download
        _, checkpoint = fake_files
        assert [call.kwargs for call in download.call_args_list] == [
            dict(
                repo_id="sammlapp/Perch_v2_headless",
                filename="labels.csv",
                revision=LABEL_REVISION,
            ),
            dict(
                repo_id="justinchuby/Perch-onnx",
                filename="perch_v2.tflite",
                revision=MODEL_REVISION,
            ),
        ]
        interpreter_class.assert_called_once_with(
            model_path=str(checkpoint), num_threads=2
        )
        assert model.classes == MOCK_CLASSES
        assert model._original_classes == MOCK_CLASSES
        assert model._custom_classes == ["undefined"]
        assert not model.use_custom_classifier

    @pytest.mark.parametrize(
        ("contents", "message"),
        [
            ("bad\n" + "\n".join(MOCK_CLASSES), "header"),
            ("inat2024_fsd50k\none\n", "14795"),
            ("inat2024_fsd50k\n" + "\n".join(["", *MOCK_CLASSES[1:]]), "missing"),
            ("inat2024_fsd50k\n" + "\n".join(["   ", *MOCK_CLASSES[1:]]), "missing"),
            (
                "inat2024_fsd50k\n" + "\n".join([MOCK_CLASSES[1], *MOCK_CLASSES[1:]]),
                "duplicate",
            ),
            (
                "inat2024_fsd50k\n" + "\n".join(["bad,extra", *MOCK_CLASSES[1:]]),
                "malformed",
            ),
            ('inat2024_fsd50k\n"unclosed\n', "Could not read"),
        ],
    )
    def test_invalid_labels_stop_before_model_download(
        self, contents, message, fake_files, fake_interpreter
    ):
        labels, _ = fake_files
        labels.write_text(contents)
        modules, interpreter_class = fake_interpreter
        with (
            patch.dict(sys.modules, modules),
            patch(
                "huggingface_hub.hf_hub_download", return_value=str(labels)
            ) as download,
        ):
            with pytest.raises(ValueError, match=message):
                Perch2LiteRT()
        assert download.call_count == 1
        interpreter_class.assert_not_called()

    def test_missing_label_file(self, fake_files, fake_interpreter):
        labels, _ = fake_files
        labels.unlink()
        modules, interpreter_class = fake_interpreter
        with (
            patch.dict(sys.modules, modules),
            patch(
                "huggingface_hub.hf_hub_download", return_value=str(labels)
            ) as download,
        ):
            with pytest.raises(ValueError, match="Could not read Perch v2 labels.csv"):
                Perch2LiteRT()
        assert download.call_count == 1
        interpreter_class.assert_not_called()

    def test_batch_forward_preserves_raw_outputs(self, model_and_download):
        model, _, _ = model_and_download
        batch = [SimpleNamespace(data=SimpleNamespace(samples=np.zeros(160000)))]
        outputs = model.batch_forward(batch, targets=("label", "embedding", -1))
        assert set(outputs) == {"label", "embedding", -1}
        np.testing.assert_array_equal(outputs["label"][0], np.arange(CLASS_COUNT))
        np.testing.assert_array_equal(outputs[-1], outputs["label"])
        np.testing.assert_array_equal(outputs["embedding"][0], np.arange(1536))

    def test_predict_forward_labels_and_raw_values(self, model_and_download):
        model, _, _ = model_and_download
        predictions = model.predict([AUDIO], progress_bar=False)
        assert predictions.columns.tolist() == MOCK_CLASSES
        np.testing.assert_array_equal(
            predictions.iloc[0].to_numpy(), np.arange(CLASS_COUNT)
        )

        labelled = model.forward(
            [AUDIO],
            targets=("label", "embedding", "spatial_embedding", "spectrogram"),
            progress_bar=False,
        )
        raw = model.forward(
            [AUDIO],
            targets=("label", "embedding"),
            return_dfs=False,
            progress_bar=False,
        )
        assert labelled["label"].columns.tolist() == MOCK_CLASSES
        np.testing.assert_array_equal(labelled["label"].to_numpy(), raw["label"])
        np.testing.assert_array_equal(
            labelled["embedding"].to_numpy(), raw["embedding"]
        )
        assert labelled["spatial_embedding"].shape[1:] == (16, 4, 1536)
        assert labelled["spectrogram"].shape[1:] == (500, 128)

    def test_custom_classifier_separates_original_labels(self, model_and_download):
        model, _, _ = model_and_download
        model.initialize_custom_classifier(classes=["custom b", "custom a"])
        assert model.classes == ["custom b", "custom a"]
        assert model._original_classes == MOCK_CLASSES
        assert model.predict([AUDIO], progress_bar=False).columns.tolist() == [
            "custom b",
            "custom a",
        ]
        outputs = model.forward(
            [AUDIO], targets=("label", "custom_classifier"), progress_bar=False
        )
        assert outputs["label"].columns.tolist() == MOCK_CLASSES
        assert outputs["custom_classifier"].columns.tolist() == ["custom b", "custom a"]


def test_litert_missing_dependency_error():
    from bioacoustics_model_zoo.perch_v2_litert import Perch2LiteRT

    with patch.dict(
        sys.modules, {"ai_edge_litert": None, "ai_edge_litert.interpreter": None}
    ):
        with pytest.raises(ModuleNotFoundError, match="ai-edge-litert"):
            Perch2LiteRT()

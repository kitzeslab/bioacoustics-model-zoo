"""Tests for handling of optional dependencies

Every model class is importable from the top-level package even when its optional
dependencies are missing: model modules import optional packages only when a model
is used, and raise an informative ImportError then. These tests hide the optional
packages in a subprocess (so the current interpreter's imports are unaffected) and
check that the real classes are still imported and registered.
"""

import subprocess
import sys
import textwrap

import pytest

from bioacoustics_model_zoo.utils import register_bmz_model, require

# optional packages that no model module may import at module level
OPTIONAL_PACKAGES = [
    "tensorflow",
    "kagglehub",
    "ai_edge_litert",
    "onnxruntime",
    "coremltools",
    "timm",
    "cv2",
    "transformers",
    "hawkears",
    "britekit",
    "sound_event_detection",
    "birdnames",
    "batdetect2",
    "safetensors",
    "resampy",
]

EXPECTED_MODELS = [
    "BirdNET_V2",
    "BirdNET_V3",
    "BirdNETOccurrenceModel",
    "BirdNETGeomodel",
    "Perch",
    "Perch2",
    "Perch2LiteRT",
    "YAMNet",
    "SeparationModel",
    "HumpbackWhale",
    "MultiSpeciesWhale",
    "HawkEars",
    "HawkEars_Embedding",
    "HawkEars_Low_Band",
    "HawkEars_v010",
    "HawkEars2",
    "BirdSetConvNeXT",
    "BirdSetEfficientNetB1",
    "BirdCODE",
    "BirdMixIT",
    "BatDetect2",
    "RanaSierraeCNN",
]

# models whose __init__ should raise ImportError before any download when the
# optional packages are hidden, mapped to positional args for __init__
MODELS_REQUIRING_OPTIONAL_PACKAGES = {
    "BirdNET_V2": (),
    "Perch": (),
    "Perch2": (),
    "Perch2LiteRT": (),
    "YAMNet": (),
    "SeparationModel": ("unused_checkpoint_path",),
    "HumpbackWhale": (),
    "MultiSpeciesWhale": (),
    "HawkEars": (),
    "HawkEars_v010": (),
    "HawkEars2": (),
    "BirdSetConvNeXT": (),
    "BirdSetEfficientNetB1": (),
    "BirdCODE": (),
    "BirdMixIT": (),
}


def run_without_optional_packages(code):
    """Run `code` in a fresh interpreter in which OPTIONAL_PACKAGES cannot be imported

    Returns the subprocess's stdout; fails the test if the subprocess fails.
    """
    prelude = textwrap.dedent(
        f"""
        import sys

        # opensoundscape is a required dependency, and may itself import some of
        # these packages (e.g. torchmetrics imports transformers when installed),
        # so load it before hiding them
        import opensoundscape

        BLOCKED = {OPTIONAL_PACKAGES!r}
        PRELOADED = {{
            m for m in sys.modules if m.split(".")[0] in BLOCKED
        }}

        # a None entry in sys.modules makes `import name` raise ModuleNotFoundError
        # and importlib.util.find_spec(name) return None, as if it were not installed.
        # Hide already-loaded submodules too: `import pkg.sub` returns a loaded
        # submodule without checking its parent package
        for name in BLOCKED + sorted(PRELOADED):
            sys.modules[name] = None
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert (
        result.returncode == 0
    ), f"subprocess failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    return result.stdout


class TestRequire:
    def test_returns_module(self):
        import json

        assert require("json", "n/a") is json

    def test_missing_module_raises_informative_import_error(self):
        with pytest.raises(ImportError) as exc_info:
            require("not_a_real_package_xyz", "pip install xyz", needed_by="MyModel")
        msg = str(exc_info.value)
        assert "MyModel requires" in msg
        assert "not_a_real_package_xyz" in msg
        assert "pip install xyz" in msg
        assert isinstance(exc_info.value.__cause__, ImportError)


@pytest.mark.slow
class TestMissingOptionalPackages:
    def test_package_imports_real_classes(self):
        out = run_without_optional_packages(
            f"""
            import bioacoustics_model_zoo as bmz

            # no model module tried to import an optional package at module level
            # (the attempt would fail, so check that nothing swallowed the error)
            loaded = [
                m for m, mod in sys.modules.items()
                if mod is not None and m.split(".")[0] in BLOCKED and m not in PRELOADED
            ]
            assert not loaded, loaded

            models = bmz.list_models()
            for name in {EXPECTED_MODELS!r}:
                assert name in models, f"{{name}} not registered"
                cls = getattr(bmz, name)
                assert models[name] is cls
                # the real class, defined in its own module, not a stand-in
                assert cls.__module__.startswith("bioacoustics_model_zoo."), cls.__module__
                assert cls.__module__ != "bioacoustics_model_zoo", name
            print("ok")
            """
        )
        assert "ok" in out

    def test_models_raise_informative_import_error(self):
        out = run_without_optional_packages(
            f"""
            import bioacoustics_model_zoo as bmz

            for name, args in {MODELS_REQUIRING_OPTIONAL_PACKAGES!r}.items():
                try:
                    getattr(bmz, name)(*args)
                except ImportError as e:
                    msg = str(e).lower()
                    assert "requires" in msg or "required" in msg, (name, str(e))
                    assert "install" in msg, (name, str(e))
                else:
                    raise AssertionError(f"{{name}}() did not raise ImportError")
            print("ok")
            """
        )
        assert "ok" in out

    def test_birdset_logits_classes_resolve_lazily(self):
        """the transformers-based helper classes are module attributes only on demand"""
        out = run_without_optional_packages(
            """
            from bioacoustics_model_zoo.bmz_birdset import bmz_birdset_convnext

            try:
                bmz_birdset_convnext.ConvNextForImageClassificationLogits
            except ImportError as e:
                assert "transformers" in str(e)
            else:
                raise AssertionError("expected ImportError")
            print("ok")
            """
        )
        assert "ok" in out


class TestRegistration:
    def test_model_registration(self):
        """classes decorated with @register_bmz_model appear in list_models()"""
        from bioacoustics_model_zoo import list_models
        from bioacoustics_model_zoo.utils import BMZ_MODEL_LIST

        @register_bmz_model
        class MockModel:
            """Mock model."""

        try:
            assert MockModel in BMZ_MODEL_LIST
            assert list_models()["MockModel"] is MockModel
        finally:
            BMZ_MODEL_LIST.remove(MockModel)

    def test_all_expected_models_registered(self):
        from bioacoustics_model_zoo import list_models

        models = list_models()
        for name in EXPECTED_MODELS:
            assert name in models, f"Model {name} not found in list_models()"


def test_birdset_logits_class_is_picklable():
    """the lazily created BirdSet helper classes pickle by module-level name"""
    pytest.importorskip("transformers")
    import pickle

    from bioacoustics_model_zoo.bmz_birdset import (
        bmz_birdset_convnext,
        bmz_birdset_efficientnetB1,
    )

    for module, name in [
        (bmz_birdset_convnext, "ConvNextForImageClassificationLogits"),
        (bmz_birdset_efficientnetB1, "EfficientNetLogits"),
    ]:
        cls = getattr(module, name)
        assert cls.__name__ == name
        assert pickle.loads(pickle.dumps(cls)) is cls

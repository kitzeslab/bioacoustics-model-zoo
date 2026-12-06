
# Development guide

## Set up a development environment

The project is managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`).

```bash
git clone https://github.com/kitzeslab/bioacoustics-model-zoo
cd bioacoustics-model-zoo

# core + dev dependencies (pytest, black, tensorflow, ...)
uv sync

# also install optional model dependencies
uv sync --extra all                    # everything
uv sync --extra birdnet --extra hawkears   # or pick specific extras
```

Run commands inside the environment with `uv run <cmd>`, or activate `.venv` directly.

Without uv, a plain pip editable install also works:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]" pytest black requests-mock
```

Notes:
- Supported Python versions are 3.10-3.13 (`requires-python` in `pyproject.toml`).
- `tensorflow-metal` in the dev group is for Apple silicon only; remove it locally if it fails to resolve on another platform.
- Optional dependencies are declared under `[project.optional-dependencies]`; dev-only tools live in `[dependency-groups]`. Add dependencies with `uv add <pkg>` (core), `uv add --optional <extra> <pkg>`, or `uv add --dev <pkg>`.

## Code style

Code is formatted with [Black](https://black.readthedocs.io/):

```bash
uv run black .            # format
uv run black --check .    # check only
```

## Run tests

```bash
uv run pytest                          # all tests
uv run pytest tests/test_birdnet.py    # one model
uv run pytest -m "not slow"            # skip slow full-model tests
uv run pytest parity_tests -v          # compare BMZ model outputs to originals
```

Tests for a model are skipped automatically when its optional dependencies are not installed, so install the relevant extras to actually exercise a model. Slow tests are marked with `@pytest.mark.slow`.

## Adding a model
When adding a model to the bioacoustics model zoo (BMZ), 

1. Check that the model has an open source license the permits distribution under MIT license. Note that the GPL license may not allow this: it prohibits distributionas part of a product that is not GPL. 
2. Add the model checkpoint to HuggingFace Hub for easy download and caching from the BMZ. Other download sources are permitted but must provide a stablility guarantee (e.g., don't download a google drive file).
2. Implement a class in the BMZ for the model. Adhere to API conventions from existing classes, e.g. the predict() and embed() apis for classifiers. For PyTorch classifiers, typically subclass opensoundscape.SpectrogramClassifier. For TensorFlow models, typically subclass bmz.tensorflow_wrapper.TensorFlowModelWithPytorchClassifier. For ONNX models, typically subclass opensoundscape.ONNXModel. Often, when subclassing one of these, you only need to write an `__init__` method, `batch_forward` method, and `_check_or_get_default_embedding_layer`. The init function should download a VERSIONED checkpoint and cache it, either using default HuggingFace caching or the BMZ's dedicated caching mechanism. See existing classes for guidance. Write a docstring that acknowledges the authors and citation of the model, and its license. All methods require docstrings with descriptions, per-argument definitions, and a descriptive list of returns. Wrap the class with @register_bmz_model so that it is listed in the registry. 
3. Write a test checking that the implementation reproduces results from the original source implementation to adequate numerical agreement (this may be a judgement call). These are a one-time test rather than part of the CI test suite that is run frequently. 
4. Write continuous integration tests for the pytest test suite that ensure the model is behaving correctly. 
4. Add a brief example model usage and short description to the README.md "Model List" section. 

## Verifying model behavior
A dedicated set of tests should verify that an ingested model matches the behavior of the original implementation. These tests are placed in parity_tests/ and run separately from the main test suite (see parity_tests/README.md for details). 


## Release procedure

1. **Update the version** in `pyproject.toml` (`version = "x.y.z"`) and commit it.

2. **Run the full test suite** with all extras installed, including slow tests:
   ```bash
   uv sync --extra all
   uv run black --check .
   uv run pytest
   ```

3. **Build** the sdist and wheel from a clean `dist/`:
   ```bash
   rm -rf dist/
   uv build
   ```
   This produces `dist/bioacoustics_model_zoo-x.y.z.tar.gz` and `dist/bioacoustics_model_zoo-x.y.z-py3-none-any.whl`.

4. **Check the artifacts**:
   ```bash
   uvx twine check dist/*
   ```
   Optionally, install the wheel in a fresh virtual environment and confirm `import bioacoustics_model_zoo` and `bmz.list_models()` work, and that the BirdSet config YAMLs are included (`unzip -l dist/*.whl | grep configs`).

5. **(Optional) Upload to TestPyPI first**:
   ```bash
   uvx twine upload --repository testpypi dist/*
   ```

6. **Publish to PyPI**:
   ```bash
   uvx twine upload dist/*
   ```
   Authenticate with a PyPI API token: username `__token__`, password the token (`pypi-...`). Provide it interactively, via `TWINE_USERNAME` / `TWINE_PASSWORD`, or in `~/.pypirc`. Never commit tokens.

7. **Tag the release** and push:
   ```bash
   git tag x.y.z
   git push origin main --tags
   ```
   Then create a GitHub release for the tag, if desired.

Uploaded versions cannot be overwritten or reused on PyPI, so if something is wrong, bump the version and release again.

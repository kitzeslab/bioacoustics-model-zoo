# What the model zoo needs from OpenSoundscape's `public_api` branch

- **OpenSoundscape (opso):** `origin/public_api` @ `6dcb6173` ("refactor to public advanced and private api")
- **Bioacoustics model zoo (BMZ):** `main` @ `751bc21`
- **Date:** 2026-12-04
- **Tier names used below:**
  - Tier 1, public: stable within a major version.
  - Tier 2, advanced: stable within a minor version.
  - Tier 3, private: no stability promise.

## Summary

- **The model zoo works unchanged on the branch.**
  - Importing every zoo module against the branch gives no import errors and no opso `DeprecationWarning`s.
  - All 20 models register.
- **The test suite was not run.** Every `pytest` process, even `tests/test_utils.py` alone, was killed with exit 137 in the environment used for this review. Run `PYTHONPATH=<opso public_api checkout> pytest -m "not slow"` locally to confirm.
- **Nothing the zoo imports was removed.** Every class and function it imports by name is tier 1 or tier 2.
- **The gaps are below the import level.** The zoo relies on:
  - private methods that its subclasses are expected to override,
  - one private object it reaches through on dataloaders,
  - attributes defined only in the now-private `ml/_base_model.py`.

  Today none of these is covered by a stability promise. Section 1 lists them, most urgent first.

---

## 1. Zoo dependencies that are private or not covered by any tier

| # | What the zoo uses | Status on the branch | Where the zoo uses it | Recommendation |
|---|---|---|---|---|
| G1 | `dataloader.dataset.dataset.label_df`: reaching through `SafeAudioDataloader`, then `SafeDataset`, then `AudioFileDataset` | The middle object, `SafeDataset`, is now in private `ml/_safe_dataset.py`. opso does the same reach-through itself (`ml/cnn.py:913, 1160, 1954, 1969, 1973`). | 16 sites: `perch_v2.py:316,322,328`; `perch_v2_litert.py:247,253,259`; `humpback_whale.py:295,301,307`; `multispecies_whale.py:330,336,342`; `perch.py:293,344,352`; `bmz_bat_detect2.py:290` | **Highest priority.** Add a public `SafeAudioDataloader.label_df` property (or `.clip_index`), and use it in opso's own `cnn.py` too. This chain is the most likely to break without anyone noticing. |
| G2 | `_init_torch_metrics()` | Private method on `SpectrogramModule`. Yet the docstring at `ml/cnn.py:680` tells subclass authors to override it. | Called in `tensorflow_wrapper.py:77,119` and `bmz_hawkears/bmz_hawkears.py:456,746` | Add a public `reset_metrics()` and keep `_init_torch_metrics` as an alias. Better still, have `change_classes()` and the `classifier` setter call it, so subclasses never need to. |
| G3 | `_check_or_get_default_embedding_layer()` | Private hook. opso's `embed()` and the hoplite code call it (`cnn.py:2011, 2628`), and `ONNXModel` overrides it. | Overridden in 7 zoo classes: `birdnet.py:106,312`; `birdcode.py:196`; `perch_v2.py:334`; `perch_v2_litert.py:265`; `humpback_whale.py:313`; `multispecies_whale.py:348` | Make it a public extension point. Simplest form: a class attribute `default_embedding_layer`, plus an optional `embedding_layers` tuple that the base class validates against (see C1). |
| G4 | Attributes defined only in private `ml/_base_model.BaseModule` | These are inherited by tier-1 `SpectrogramClassifier`, but the plan doesn't say which tier they belong to. | Set or used throughout the zoo: `train_dataloader_cls` and `inference_dataloader_cls` (14 assignments), `optimizer_params` (5), `classifier_params` (HawkEars overrides it) | State in `api_stability.md` that public members inherited by a tier-1 or tier-2 class share that class's tier, whichever module defines them. Include them in the `griffe` snapshot. |
| G5 | The contract for subclasses: method signatures, not just names | The plan's tier-2 snapshot check only warns, and it covers names. | Overridden in the zoo: `batch_forward` (10×), `embed`, `generate_cams`, `change_classes`, `freeze_feature_extractor`, the `classes` and `classifier` properties, `class_outputs_key`, `load`, `save`, `train` | Add an "Extending opso models" docs page listing the methods meant to be overridden and their signatures. Have the snapshot cover signatures, and make it fail on changes to these methods. |
| G6 | Preprocessor pipeline step names: `load_audio`, `to_tensor`, `bandpass`, `add_noise`, `time_mask`, `frequency_mask`, `overlay` | Not mentioned in the plan. Renaming any of them breaks the zoo and saved preprocessor configs. | `rana_sierrae_cnn.py`, `perch.py`, `perch_v2.py`, `perch_v2_litert.py`, `bmz_birdset/birdset_preprocessing.py`; plus `insert_action`/`remove_action` in `bmz_bat_detect2.py` and `bmz_hawkears.py` | Document each tier-1 and tier-2 preprocessor's default step names as tier-2 API. |
| G7 | Private `_version_mismatch_warn` | The zoo writes its own copy instead of calling it. | `tensorflow_wrapper.py:271`, `bmz_hawkears.py:385,685` | Make it public (opso.utils?), or remove the need for it with a load hook (M5). |
| G8 | Private `opensoundscape.ml.cnn._gpu_if_available()` | | `yamnet.py:110` | Add a public `opensoundscape.ml.utils.default_device()`, or inline the logic in the zoo. Low priority. |
| G9 | `opensoundscape.utils.identity`, used as `opso.utils.<attr>` | `opso.utils` is on the deprecated-module list. It works without a warning only because `utils` is already imported elsewhere (the "known limitation" in the progress doc). Plan section 4 also lists `identity` as a candidate for a `_` prefix. | `yamnet.py:39` | **Fix in the zoo now:** `from opensoundscape.utils import identity`. If opso privatizes it, define a module-level `identity` in the zoo (a lambda won't pickle when `num_workers>0`). M3 removes this use entirely. |
| G10 | Serialization alias table (plan Phase 3, PR E) | Not started; it is planned to be internal. | The zoo's registered classes save under `bioacoustics_model_zoo.*` paths. | Expose a public `register_alias(old_path, new_path)`, so the zoo can move its own classes later (for example after M1) without breaking saved models. |

**Covered by the branch, no action needed:**
- **Tier 1:** `Audio` (including `Audio.normalize`), `CNN`, `SpectrogramClassifier`, `ONNXModel`, `Action`, `AudioPreprocessor`, `birds`, `birds_path`, `__version__`.
- **Tier 2:**
  - `ml.cnn.{SpectrogramClassifier, CNN, register_model_cls}`
  - `ml.cnn_architectures.resnet18`
  - `ml.dataloaders.SafeAudioDataloader`
  - `ml.shallow_classifier.{MLPClassifier, fit_classifier_on_embeddings}`
  - `preprocess.actions.{Action, BaseAction, AudioClipLoader, AudioTrim, register_action_cls}`
  - `preprocess.action_functions` (and `register_action_fn`)
  - `preprocess.preprocessors.{AudioPreprocessor, AudioAugmentationPreprocessor, BasePreprocessor, preprocessor_from_dict, register_preprocessor_cls}`
  - `preprocess.overlay.Overlay`
  - `SpectrogramClassifier.similarity_search_hoplite_db`

**A zoo bug found while reviewing:** `rana_sierrae_cnn.py:49` compares versions as strings (`opensoundscape.__version__ >= "0.13.0"`). That comparison is wrong: for example, `"0.9.0" >= "0.13.0"` is `True`. Use `packaging.version.Version` instead.

---

## 2. What should move from the zoo into opso

### M1. Base class for a frozen backend with a trainable PyTorch head

- **Source:** `tensorflow_wrapper.py`, `TensorFlowModelWithPytorchClassifier` (319 lines).
- **Why it belongs in opso:**
  - Despite its name, it isn't TensorFlow-specific. Its subclasses run TensorFlow, LiteRT and TF Hub backends.
  - opso's `ONNXModel` solves the same problem separately.
- **Proposed location:** a tier-2 class in `opensoundscape.ml`, named something like `EmbeddingModelWithHead` or `FrozenBackboneClassifier`. `ONNXModel` could then subclass it too. Response: I like FrozenBackboneClassifier, subclassed by ONNXModel and BMZ classes. 
- **What moves:**
  - switching between the original and the custom `classes`
  - the `classifier` setter and `initialize_custom_classifier`/`change_classes`
  - switching `class_outputs_key`
  - `train()` using `fit_classifier_on_embeddings`
  - `save()` that drops the backend handle, which can't be pickled, plus a public `load_backend()` hook that restores it after `load()`
- **Zoo touchpoints:**
  - `tensorflow_wrapper.py` becomes a one-line alias kept for one release.
  - Subclasses: `birdnet.py:137` (`BirdNET_V2`), `perch.py:26`, `perch_v2.py:24`, `perch_v2_litert.py:17`, `humpback_whale.py:22`, `multispecies_whale.py:23`, `yamnet.py:44`.
- **Saved models are safe:** subclasses keep their `bioacoustics_model_zoo.*` registry paths, so moving the base class doesn't change saved-model keys.

### M2. Inference that returns several outputs at once (the duplicated `forward(samples, targets, return_dfs, **dataloader_kwargs)`)

- **Where it is duplicated:**
  - Four near-copies of about 70 lines each. Their similarity to `perch_v2.py` is 1.00, 0.96, 0.77 and 0.77.
  - Plus a 26-line variant in `perch.py`.
- **What it does:** wraps `predict_dataloader()` and `__call__()`, then wraps the 1-D outputs in DataFrames indexed by `(file, start_time, end_time)`.
- **Proposed location:** a public `SpectrogramClassifier` method. Don't name it `forward`, which clashes with PyTorch's meaning; for example, `inference(samples, targets=..., return_dfs=True, **dataloader_kwargs)`.
- **Zoo touchpoints:**
  - `perch_v2.py:251`, `perch_v2_litert.py:182`, `humpback_whale.py:226`, `multispecies_whale.py:261`, `perch.py:261`.
  - Keep `forward` in the zoo as a one-release alias, because users call it.
- **Side effect:** this removes 15 of the 16 G1 reach-throughs.

### M3. Dataloader that collates audio into arrays

- **Source:** `utils.collate_to_np_array` and `AudioSampleArrayDataloader` (`utils.py:170–219`).
- **Proposed location:** `opensoundscape.ml.utils.collate_audio_samples_to_array`, next to the existing public `collate_audio_samples_to_tensors`.
- **Also add:** default dataloader kwargs on the model (for example `self.inference_dataloader_kwargs`), so models set `collate_fn` and similar options without subclassing the dataloader.
- **Zoo touchpoints:**
  - 6 models set it: `birdnet.py:256`, `perch.py:148`, `perch_v2.py:181`, `perch_v2_litert.py:119`, `humpback_whale.py:148`, `multispecies_whale.py:183`.
  - `perch.py:16` imports the collate function.
  - `YAMNetDataloader` (`yamnet.py:31`) only sets `collate_fn=identity`, `batch_size=1` and `final_clip="remainder"`, so it becomes three kwargs. That also removes G9.

### M4. Version-checked loading of model from disk (depends on M1)

- **The duplication:** three `load()` overrides re-implement opso's load mainly to warn about version mismatches and rebuild the object: `tensorflow_wrapper.py:~262`, `bmz_hawkears.py:360`, `bmz_hawkears.py:660`.
- **After M1:** with the `load_backend()` hook in place, these call `super().load()`. G7 goes away.

### M5. `Ensemble` (optional)

- **Source:** `utils.py:221`, which averages the logits of several models.
- **Used by:** HawkEars (`bmz_hawkears.py:302, 623`).
- **Proposed location:** `opensoundscape.ml.cnn_architectures`.
- **Priority:** low. It's generic and opso users would use it, but it's equally fine to leave it in the zoo. Response: I like it, opso users will likely want to use ensembles. 

---

## 3. Consolidations within the zoo

| # | Consolidation | Touchpoints | Depends on |
|---|---|---|---|
| C1 | Replace the embedding-layer overrides with a class attribute. Five of the seven only return a constant. Proposed values: BirdNET V3 `"embeddings"`; BirdNET V2 `"embedding"`; both whale models `"feature"`; Perch2 and Perch2LiteRT default `"embedding"` with `("embedding", "spatial_embedding")` allowed. BirdCODE keeps its override because it accepts arbitrary layers. | the 7 sites in G3 | G3 |
| C2 | Replace the "CAMs not supported" stubs with a `supports_cams = False` flag that raises a standard error in the base class. | `birdnet.py:109`, `birdcode.py:203` | M1, or a zoo-side base class |
| C3 | Share code between `Perch2` and `Perch2LiteRT`: their `forward` is 96% identical, and their `batch_forward` is 34 vs 33 lines. A shared mixin works even before M2. | `perch_v2.py`, `perch_v2_litert.py` | none |
| C4 | Share a base between `HumpbackWhale` and `MultiSpeciesWhale` (both Google TF Hub whale models). They have the same `forward` structure and `batch_forward` of 47 lines each. Diff the two first. | `humpback_whale.py`, `multispecies_whale.py` | none (smaller after M2) |
| C5 | Stop borrowing the method `SpectrogramClassifier.similarity_search_hoplite_db` onto `Perch2LiteRT`. Inherit it from the M1 base, or call the free function `opensoundscape.vector_database.similarity_search_hoplite_db`. | `perch_v2_litert.py:72` | M1 (or none, using the free function) |
| C6 | Fix the version comparison done as a string (see the end of section 1). | `rana_sierrae_cnn.py:49` | none |

**Estimated effect:**
- About 650 lines of shared logic move out of the zoo: about 300 from the `forward` copies and 319 from `tensorflow_wrapper.py`.
- Every zoo model becomes "weights + preprocessing + `batch_forward` + a few class attributes".

---

## 4. Suggested order

1. **opso, on `public_api` before it merges into develop.** These are all small changes that remove the zoo's dependence on private opso code:
   - G1: the `label_df` property
   - G2: `reset_metrics()`
   - G3: the embedding-layer hook
   - G4 and G6: statements in `api_stability.md`
   - G5: the "Extending opso models" page
2. **opso CI.** Record the zoo in the Phase 0.4 downstream search. Add a CI job that installs the zoo without extras and runs `pytest -m "not slow"` against the branch.
3. **Zoo quick fixes** (no opso changes needed): G9, C6, C3, C4.
4. **opso 0.14/0.15:** M3, then M2, then M1, then M4.
   - Each step is smaller than the next.
   - M1's base class should inherit M2's method rather than define its own.
5. **Zoo cleanup:** delete the duplicated code and depend on `opensoundscape>=<release with M1>`. Keep the aliases (`TensorFlowModelWithPytorchClassifier`, `forward`) for one release.

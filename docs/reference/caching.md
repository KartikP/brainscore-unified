# Activation caching

Brain-Score stores the activations that a wrapper extracts, and can use them again for the same model and the same inputs. A model name and an input path are not enough to say that two runs are the same: the same model name can have new weights, and the same path can contain a new image. So the key of each stored activation holds the contents.

## Turn it off, or move it

For an experiment that changes the model in a way that its configuration cannot fully state, turn result caching off:

```sh
export RESULTCACHING_DISABLE=1
```

This also skips the content hashing of these wrapper disk-cache lookups. Other providers and in-memory transformations can have their own validation. To change the storage location, use a new process:

```sh
export RESULTCACHING_HOME=/path/to/writable/cache
python -m brainscore.doctor     # checks that the folder is writable
```

## What the key holds

| Part | What the key holds |
|---|---|
| Inputs | each image, audio or video file: its path as given and the sha256 of its contents; each text |
| Weights | each parameter and buffer by its name, in the order the model registers it: its values (sha256), shape, dtype and device |
| Model | module names, class names and `extra_repr`, `model.config`, the model's `cache_config()`, forward hooks |
| Model code | each class of the model's modules: a class with `_VERSION` in its own body by that number, else a library class by its package and version, else the syntax of its files; each function or method stored on a module, by its code |
| Numbers | device, dtypes, matmul precision, the autocast dtype, the versions of torch, numpy, pillow, torchvision, scikit-learn and opencv |
| Settings | batch size, `CACHE_FIELDS`, forward arguments, microsaccade settings |
| Wrapper code | a class with `_VERSION` in its own body: its name and that number (`TextWrapper`, `AudioWrapper`, `VideoWrapper`, `VLMVisionWrapper`); any other class: the syntax of its files (vision's `ActivationsExtractorHelper`, `PytorchWrapper` and `LayerPCA`, `OneLayerPCA`, a subclass in a plugin) |
| Functions | preprocessing, the provider and hooks: their loaded code, defaults, closure values and the names they read |
| Declared files | the contents of each `file_inputs([...])` in a `cache_config()` |

The syntax of a file is the sha256 of its syntax tree, without comments, docstrings and format, with the Python minor version. A class in a model plugin folder (`brainscore.models.<name>`) is keyed by every `.py` file of that folder except `test.py`; any other class by the file that defines it. The key holds the name of each file with its syntax, so a renamed file is a new key.

The key does not hold the source of a class with `_VERSION`, comments, docstrings, format, line numbers, the folder where the code is installed, commit ids or the time. A change of any part in the table is a cache miss. An input path is part of the key: the same file under another path (`docs/a.png` and `./docs/a.png`) gets a new entry. Identical contents can use the same entries, also across model instances.

The wrappers of this package do not key by the identifier, so two registrations with the same weights and settings share one entry. Vision's `PytorchWrapper` names its stored entry by its model or backbone identifier; it keeps its `backbone_id` argument, because that argument names the path of its stored activations.

The wrappers of this package use the cache only when the input has a stimulus identifier (a `StimulusSet` with an `identifier`, or `stimuli_identifier=`); with no identifier they extract each time. The version is read only from the body of the wrapper's own class, never inherited: a subclass without `_VERSION` in its own class body extracts every time and warns once; with it, it is cached under its own key.

## A class with `_VERSION`

A version is a promise that the values stay the same until the number goes up. So each class that states `_VERSION` has reference cases in `tests/test_model_helpers/test_wrapper_cache_guard.py`, which pin the values it extracts from tiny networks; a scan in that file fails for a class with no cases. The reference also holds the syntax of the class's file. After an edit of that code, the test fails until the cases run again: run the file with `BRAINSCORE_WRAPPER_GUARD_UPDATE=1`. That run records the new syntax, and it refuses values that moved under the same `_VERSION`. Raise `_VERSION` when a change can move values, also for a change in code that the class calls in another file.

Before the merge of such an edit, a kept store gives the old values under the old version. Run an extraction edit with `RESULTCACHING_DISABLE=1` or a new `RESULTCACHING_HOME`.

The same file has cases for vision's helper, its `LayerPCA` and `OneLayerPCA`, which state no version. Their key follows their files, but existing scores must not move, so a change of their values also fails.

## When nothing is stored

When the key cannot hold the code, nothing is stored: one warning, and the extraction runs each time. The key never holds less code than this page says. This occurs for:

- a value or a callable whose code the key cannot tell;
- a function stored on a model module that holds the model itself. Store a method bound to the module instead (`types.MethodType(function, module)`);
- a file of the code that changed after the process started, so the loaded code can differ from the file;
- a machine with no process start time (other than Linux and macOS).

## Who wrote an entry

Each write adds one line to `<entry>.writes.jsonl` beside the stored entry: the time, the software versions and code commits, the layers, the dtype and the shape. No lookup reads it; it is a record. When the record cannot be written, a warning names the entry, and the entry stays with no record. An S3 store and the stored PCA fits get no record.

## Limits

The key is exact for ordinary models. An unusual construction is refused (above) or is not guaranteed:

- a class with `_VERSION` whose values move with no raise of the number, where no reference case and no score regression runs the changed code;
- plugin code that `get_model` uses only through a plain value (no class and no function of the plugin is in the model);
- a setting held only in the closure of a method: make it a field of the class;
- a data file, an environment variable, a seed, the thread count, a GPU kernel, or a library edited in place at one version: declare it with `cache_config()` and `file_inputs()`;
- vision's `activations.temporal` extractor, which keys by name only, and removes its hooks only on success. Turn result caching off when you use it with weights or inputs that change.

An edit of a plugin folder, also one that keeps values, gives that plugin new keys. A new Python minor version gives new keys to all code keyed by syntax.

## Cost and limits

Each `score()` call starts a new scope of weight hashes. The first lookup reads the weights; later lookups use their hashes again while tensor identity, storage, version counter, shape, stride, dtype and device stay the same. Normal in-place edits and a replaced storage make the affected hashes invalid. A scope is discarded on success, failure or cancellation. An extraction outside a scoring scope reads the weights at each lookup.

Edits through `.data` aliases or NumPy arrays bypass PyTorch's version counter. Make these edits **between scoring runs**, not during a run. A new run reads all weights again. Tensors without version counters are always hashed again. File contents are also read at each lookup, so a large set of inputs can stay expensive.

Content transfers and noncontiguous copies are bounded to small slices; the whole weight is not flattened first. A large GPU model still needs one first transfer from the device to the host. A configuration that cannot be read, a file that cannot be read, and tensor storage that is not supported skip the extraction cache with a warning.

Do not change weights or input files while an extraction runs. A custom provider must expose its meaningful state through `cache_config()`; remote state cannot be inferred. These checks cover activation extraction, not every dataset, score or provider cache.

## Early failures

Scoring checks that the result storage is writable before it builds the benchmark or the model. The unified entry point also checks the local assets that the benchmark declares. So a data error that the benchmark raises when it is built comes before the model loads.

Not every failure is known before the run. Data that loads late or is not declared, remote availability, and model compatibility without lightweight model metadata can still need later checks. Preflight does not download data to prove access. The checks do not test the scientific validity of the experiment.

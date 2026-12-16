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

- The model parameters and buffers: their values, shapes and dtypes.
- The wrapper configuration, the preprocessing, and the supported hook configuration.
- The text contents, or the file bytes of an image, audio or video input.
- The stimulus identifier, and the channel where one is declared.

A change of any of these is a cache miss. Identical contents can use the same entries, also across model instances.

Vision's `PytorchWrapper` also keys by its model or backbone identifier and the source of its classes. It keeps its `backbone_id` argument, because that argument names the path of its stored activations; registrations that pass it keep their paths.

The text, VLM, audio and video wrappers of this package use an explicit key: the wrapper class, the `_VERSION` in its class body, its settings (`CACHE_FIELDS`, batch size included), the model state above, the input device, and the inputs. The identifier and the source text are not part of it, so two registrations with the same weights and settings share one entry, and an edit that keeps values keeps the key. These wrappers use the cache only when the input has a stimulus identifier (a `StimulusSet` with an `identifier`, or `stimuli_identifier=`); with no identifier they extract each time. A change that moves the values a wrapper extracts must raise `_VERSION` in its class body; `tests/test_model_helpers/test_wrapper_cache_guard.py` fails when values move under an unchanged `_VERSION`. The version is read only from the body of the wrapper's own class, never inherited and never from its module: a subclass without `_VERSION` in its own class body extracts every time and warns once, wherever it is defined; with it, it is cached under its own key, and it needs its own guard test.

These keys apply to vision's standard `PytorchWrapper` and to the text, VLM, audio and `VideoWrapper` extraction of this package. Vision's separate `activations.temporal` extractor keys by name only, and it removes its hooks only on success. Turn result caching off when you use that extractor with weights or inputs that change.

## Cost and limits

Each `score()` call starts a new scope of weight hashes. The first lookup reads the weights; later lookups use their hashes again while tensor identity, storage, version counter, shape, stride, dtype and device stay the same. Normal in-place edits and a replaced storage make the affected hashes invalid. A scope is discarded on success, failure or cancellation. An extraction outside a scoring scope reads the weights at each lookup.

Edits through `.data` aliases or NumPy arrays bypass PyTorch's version counter. Make these edits **between scoring runs**, not during a run. A new run reads all weights again. Tensors without version counters are always hashed again. File contents are also read at each lookup, so a large set of inputs can stay expensive.

Content transfers and noncontiguous copies are bounded to small slices; the whole weight is not flattened first. A large GPU model still needs one first transfer from the device to the host. A configuration that cannot be read, a file that cannot be read, and tensor storage that is not supported skip the extraction cache with a warning.

Do not change weights or input files while an extraction runs. A custom provider must expose its meaningful state through `cache_config()`; remote state cannot be inferred. These checks cover activation extraction, not every dataset, score or provider cache.

## Early failures

Scoring checks that the result storage is writable before it builds the benchmark or the model. The unified entry point also checks the local assets that the benchmark declares. So a data error that the benchmark raises when it is built comes before the model loads.

Not every failure is known before the run. Data that loads late or is not declared, remote availability, and model compatibility without lightweight model metadata can still need later checks. Preflight does not download data to prove access. The checks do not test the scientific validity of the experiment.

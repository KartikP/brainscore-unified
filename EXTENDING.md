# Extending the Unified Model Interface

[Build tools and integrations](docs/guides/extend.md) | [Your own package](docs/guides/your_own_package.md) | [Support matrix](docs/reference/features.md)

Extend the unified interface through seven registries and Capability.

For a model registration, instantiate `BrainScoreModel`, the concrete `Subject`
subclass that composes wrappers, recording, and capability callables. For benchmark
type annotations or a custom implementation, use the abstract `Subject` contract.
Import `BrainScoreModel` from `brainscore` and `Subject` from `brainscore_core`. A native `Subject`
declares identity and input/output channels and implements `participate(session)`;
it does not need `process()` or a layer map. `BrainScoreModel` and the vision and
language adapters inherit `Subject` too; there is no other base class. See [Concepts](docs/02_core_concepts.md#1-subject).

> Companion: the interactive contract map at
> [brain-score.github.io/public/UMI/architecture.html](https://brain-score.github.io/public/UMI/architecture.html).

## Registries

Everything is a factory registered under a string identifier (a model identifier, benchmark
identifier, metric identifier, data identifier or tool identifier). All seven registries live
in `brainscore/__init__.py`, and each refuses a second registration of a key from another source:

```text
data_registry:         Dict[str, Callable[[], DataAssembly]]
stimulus_set_registry: Dict[str, Callable[[], StimulusSet]]
metric_registry:       Dict[str, Callable[[], Metric]]
benchmark_registry:    Dict[str, Callable[[], Benchmark]]
model_registry:        Dict[str, Callable[[], Subject]]
data_builder_registry: Dict[str, Callable[[], DataBuilder]]   # how each data plugin is packaged (package_data)
tool_registry:         Dict[str, Callable[..., Tool]]          # called with the tool's configuration
```

Each `load_*` checks this package first, then falls back to the legacy domain
registries (the order is below), so legacy domain plugins remain loadable by id. Note
that those domain registries populate lazily — see
[Finding models and benchmarks](docs/guides/score_a_model.md#find-models-and-benchmarks) before concluding something is
missing because it is not in a registry dict.

A plugin is a subpackage whose `__init__.py` adds a factory to the
matching registry. A subpackage of `brainscore/{models,benchmarks,data,metrics,tools}/` whose
name does not start with `_` is imported when an identifier on a registry line of its
`__init__.py` is asked for (as in brainscore_vision), so a new folder registers by its presence;
no other file changes. `import brainscore` imports no plugin folder. A registration loads no heavy
package (the generic plugin check refuses one): `model.py` imports torch inside its functions, or
`__init__.py` imports `model.py` inside the factory. Write each identifier as a
literal, in every kind of plugin folder (data too): `model_registry['my-model'] = ...`; the
loader finds the folder by that line, and a key made in a loop or from a constant is not found. A plugin in another package (another repository) is found in the same way when that package names itself, by a top-level package name (no dot), in the entry point group `brainscore.plugins` of its `pyproject.toml` (`[project.entry-points."brainscore.plugins"]`, `my_lab = "my_lab"`): its folders `models/`, `benchmarks/`, `metrics/`, `data/` and `tools/` are searched for registry lines after those of `brainscore`, and a folder is imported only when one of its identifiers is asked for. `import brainscore` imports no such package. An identifier on a line of two packages is an error that names both. A package that is named but not installed, or a folder that fails to import, is an error only when one of its identifiers, or a whole list, is asked for. Without the entry point, a package registers when you import it before you load. Load by id.
The test of a plugin of each kind is `test.py` in the plugin's folder (`brainscore/models/<name>/test.py`, `brainscore/metrics/<name>/test.py`, and so on), also in your own package ([Your own package](docs/guides/your_own_package.md)).
The folders in `templates/` are such plugins; started from the `templates/` folder, this
runs as written:

```python
import brainscore
import new_data, new_metric, new_benchmark, new_model, new_tool   # importing a template registers it

# Load each template by its identifier: model identifier, data identifier, and so on
stimuli   = brainscore.load_stimulus_set('your-stimuli')
data      = brainscore.load_dataset('your-measurements')
metric    = brainscore.load_metric('your-metric')
model     = brainscore.load_model('your-model')
benchmark = brainscore.load_benchmark('your-benchmark')
tool      = brainscore.load_tool('your-tool')
score     = brainscore.score('your-model', 'your-benchmark')
print(len(stimuli), data.shape)   # 32 (32, 16)
```

The score is a number near zero: the template model has random weights.

`load_model`, `load_benchmark` and `load_dataset` check the unified registry first, then
the `brainscore_vision` and `brainscore_language` registries; `load_metric` and
`load_stimulus_set` fall back to `brainscore_vision` only; `load_tool` has no fallback.
The first argument of each load function names its kind: `load_model(model_identifier)`,
`load_benchmark(benchmark_identifier)`, `load_metric(metric_identifier)`,
`load_dataset(data_identifier)`, `load_stimulus_set(data_identifier)`, `load_tool(tool_identifier)`.
`list_models()`, `list_benchmarks()`, `list_metrics()`, `list_data()` and `list_tools()` list the
identifiers and import no plugin.

---

## Extension seams

The model template builds a `BrainScoreModel`; the benchmark template scores any `Subject` through typed helpers such as `neural_response`, which call `participate(session)`. For a session-native integration, implement `Subject.participate(session)` and use a benchmark or protocol that consumes that contract. A bare `Subject` is not required to implement `process()` or region mapping.

| Seam | Lives in | Implements | Contract | Load with | Template |
|------|----------|---------------|----------|-----------|----------|
| **Model** | `brainscore/models/<name>/` | `get_model() -> BrainScoreModel` | `Subject.participate(session)`; `BrainScoreModel.process(row)` answers one step of a loop that a simulator owns, not the contract | `load_model('id')` | [`templates/new_model/`](templates/new_model/README.md) |
| **Benchmark** | `brainscore/benchmarks/<name>/` | a `BenchmarkBase` subclass | `__call__(subject) -> Score` | `load_benchmark('id')` | [`templates/new_benchmark/`](templates/new_benchmark/README.md) |
| **Metric** | `brainscore/metrics/<name>/` | a `Metric` subclass | `__call__(assembly1, assembly2) -> Score` | `load_metric('id')` | [`templates/new_metric/`](templates/new_metric/README.md) |
| **Data / Stimulus set** | `brainscore/data/<name>/` | loaders registered in `data_registry` / `stimulus_set_registry` | return a `StimulusSet` and a `DataAssembly` | `load_stimulus_set('id')` / `load_dataset('id')` | [`templates/new_data/`](templates/new_data/README.md) |
| **Tool** | `brainscore/tools/<name>/` | a `Tool` subclass | `on_event(event)`; see [Extend UMI](docs/guides/extend.md#a-new-tool) | `load_tool('id')` | [`templates/new_tool/`](templates/new_tool/README.md) |
| **Capability** | constructor slots on `BrainScoreModel`, or your own package | a function (`answer` / `policy`), a mapping of channel to function (`intervention`), or a registered `Capability` | see below | `capabilities=[...]` on a model | [`templates/new_capability/`](templates/new_capability/README.md) |

Each template folder is a runnable skeleton with `TODO` markers, a `README.md` that lists its
steps, and tests that define the contract. To start:

1. Make the folder: `python -m brainscore.new <kind> <identifier>` (kind `model`, `benchmark`, `metric`,
   `data`, `tool` or `capability`) copies the template to `brainscore/<kind folder>/<name>/`, writes the
   identifier on the registry line and in the class names, and prints the test command and the `TODO`
   places. `--package <folder>` writes into your own package. It refuses a folder that exists, an
   identifier that is taken, and an identifier with a character other than letters, digits and
   `. _ - + :` or with no letter first. `<name>` is the identifier with each other character as `_`. A capability calls its `register()` once from your package.
2. Fill the `TODO`s.
3. Register it in `__init__.py` (see [Registries](#registries)); no other file changes.
4. Run the template's test: `test.py`, which stays in the plugin's own folder for each kind.

Reference registered data from a benchmark with `load_dataset` /
`load_stimulus_set`.

### Seam 1 — a new model

A model is one `BrainScoreModel` construction. Start from `templates/new_model/` (its README lists the
steps); [Wrap your model](docs/guides/wrap_your_model.md) explains the wrappers, the layer map and the
optional capability slots. Run `auto_register` to infer the wrapper, layers, and a provisional
`region_layer_map`, then refine with the layer-mapping explorer.

A registration can state the channels of its model with `brainscore.declares(factory, inputs=..., outputs=...)`, so
that `score()` gives the N/A answer of a pair that does not fit before the weights load (see
[Wrap your model](docs/guides/wrap_your_model.md)). The loaded model must have those channels and the identifier
of its registration; `load_model` raises `LoadError` when it does not.

Factories that fetch multi-gigabyte checkpoints should use the local pre-download
guard of `brainscore.model_helpers.downloads` before any loader call; see [model downloads](docs/reference/model_downloads.md) and
`brainscore/models/blip2_opt_2_7b/model.py` for the pattern.

A plugin that fetches one file itself (weights or a data file) uses `download` of the same module: it
continues a cut download, retries, runs your check, and gives the file its final name only when it is complete and
of one version of the server's file. One caller at a time writes a target; a recorded size that the server
contradicts publishes nothing.

```python
import hashlib
from brainscore.model_helpers.downloads import download

SHA256 = '<the recorded sha256>'


def fetch_weights(folder):
    def check(part):
        if hashlib.sha256(part.read_bytes()).hexdigest() != SHA256:
            raise OSError(f'{part}: the sha256 is not the recorded one')
    return download('https://example.org/my-weights.bin', folder / 'my-weights.bin', check=check, resume=True)
```

A custom extractor should expose output-affecting state through `cache_config()`.
Disable result caching if that state cannot be represented. Make `.data` alias or
NumPy weight edits only between scoring runs, because they bypass within-run change
tracking. See [activation caching](docs/reference/caching.md) for supported paths and limits.

Give a custom extractor `record(layers, stimuli)` as well (see `brainscore/extractor.py`):
a region is then recorded during any task, from the forward pass that produces the
answer or the action. Build it on `LiveRecording` and on the functions your `__call__`
uses to reduce and package. The task recording then uses the same reduction and
packaging as the passive recording, and the two are equal when the network receives
the same input. A model whose answering part prepares the stimulus in its own way (a
chat processor) records what the network received during the task. Without it, the
region is recorded during a task only through hooks on the network passed as `model=`,
and otherwise the session is refused before any compute (`ExecutionNotFeasibleError`, an error of `score`).

A policy that keeps earlier steps itself is in [Closed loop](docs/guides/closed_loop.md#a-policy-that-keeps-history).

### Seam 2 — a new benchmark

A benchmark drives the subject model and scores it: a `BenchmarkBase` subclass with
`__call__(subject)`. Start from `templates/new_benchmark/` (its README lists the steps); it scores
the template model as shipped.

`benchmark_score` writes the attributes every unified score carries (`raw`, `ceiling`,
`normalized`, `metric`, `benchmark_version`). The score is `raw` divided by a measured
ceiling; with `not_estimated(reference)` it is `raw`, and the score states `reference`, and `normalized` says which.

For naturalistic /
temporal data, reuse `brainscore/temporal.py` (`temporal_bin`, `hrf_convolve`,
`contiguous_block_cv`, `window_plan`) — see `benchmarks/lahner2024` and `benchmarks/algonauts2025`
as worked examples. For a clip longer than a video model's native temporal window, set
`VideoWrapper(..., context_window_ms=...)` to tile it into windows and stitch the per-window
time-resolved features into one clip-time sequence. Set `max_clip_ms` for a fail-fast.
Before sharing a new benchmark, go through the
[checklist of Write a benchmark](docs/guides/write_a_benchmark.md#checklist): the null floor,
separate fitting and test stimuli, and a score that says whether it is raw or ceiled.

### Regions per pass: `BRAINSCORE_REGIONS_PER_PASS`

A session that requests several regions records them with as few model passes as
possible. The environment variable `BRAINSCORE_REGIONS_PER_PASS` selects the plan. It is
read once, when a session of any kind starts, and a value other than `all` or `one` stops
the session before any compute.

- **Default, `all`.** One pass records every requested region of an extractor that
  declares `independent_layers` (every wrapper in `brainscore.model_helpers`). The
  outputs of all those regions are in memory at the same time.
- **`one`.** Each region gets its own pass. Use it when the memory check refuses a run,
  or when a run with many regions or large layers runs out of memory. Peak memory is
  lower and the model runs once per region. Scores are the same under both values.
- **A task.** A task answered by a readout honors the value: under `one` the readout
  layer and each region get their own call. A task answered by `answer`, `reply` or
  `likelihood`, and a policy step, records every requested region during the one pass
  that answers; that pass cannot be split, so the value does not change it.
- **Layers of different dtypes.** One call cannot keep each layer's dtype, so an
  extractor of `brainscore.model_helpers` refuses such a call; a session then records
  each region in its own call under both values. A task that answers in one pass keeps
  one assembly per layer, so each layer keeps its dtype in that pass.
- **A benchmark that sets it restores the earlier value.** Set it only for your own
  run, so that the next run in the same process gets the value it expects:

```python
import os

# One pass per region for this run; restore the old value
previous = os.environ.get('BRAINSCORE_REGIONS_PER_PASS')
os.environ['BRAINSCORE_REGIONS_PER_PASS'] = 'one'
try:
    score = brainscore.score(model, benchmark)   # the template model and benchmark loaded above
finally:
    if previous is None:
        del os.environ['BRAINSCORE_REGIONS_PER_PASS']
    else:
        os.environ['BRAINSCORE_REGIONS_PER_PASS'] = previous
```

### Seam 3 — a new metric

A metric compares two assemblies and returns a `Score`: a `Metric` subclass.

Put it in its own folder, `brainscore/metrics/<name>/`, with the registry line in the folder's
`__init__.py` and its test in `tests/`. A reference lives at
`brainscore/metrics/topographic/` — `load_metric('topographic-alignment')` — which scores a model's
spatial unit layout against cortical topography (the correlation-vs-distance profile). Copy
`templates/new_metric/` to start. Keep predictivity, RSA, topographic, and SCA-style metrics
separate.

### Seam 4 — configure or extend a capability

There are two related extension levels:

1. **Configure an existing capability for a model.** Pass a function into a
   `BrainScoreModel` constructor slot; the built-in capability reaches it.
   The `intervention` slot takes a mapping of channel to function, for example
   `intervention={'lesion': build_pytorch_intervention(net)}`.
2. **Add a new capability.** In your own package, define typed payloads,
   register their channels with `register_channel`, subclass
   `brainscore.capabilities.Capability` and give an instance to each model
   that uses it: `BrainScoreModel(..., capabilities=[...])`. A capability runs
   sessions: `supports_session` claims the outputs a session requests and
   `participate` runs it. Every method takes the model first, named
   `subject`. No core edit is needed.

The slots, their signatures and the ready-made builders are in
`templates/new_capability/README.md`; how a capability claims and runs a session is in
[Extend UMI](docs/guides/extend.md#a-new-capability). An `answer` function receives its
arguments by keyword, so use these names:

```python
def answer(*, stimulus_row, instruction, label_set):
    reply = generate(stimulus_row, instruction)   # your model
    return reply  # a reply outside label_set is recorded as invalid, not as label_set[0]
```

Naming: a function that builds a part is called `build_<part>` and returns it, for example
`build_policy()` returns the function passed as `policy=`.

The interface evaluates checkpoints; it does not train. Register the checkpoint.
For a discovery or analysis pipeline that produces no `Score`, run an
[experiment](docs/guides/experiments.md): it records the requested regions and answers
and saves them for analysis. [Lesson 10](notebooks/lessons/10_run_an_experiment.ipynb)
runs one end to end.

## Before a pull request

First read the source of your plugin folder with the linter. It loads no model, reads no data and takes
seconds. It gives one line for each finding (file, line, rule, what is wrong, what to do) and exits with 1
when it finds something:

```bash
python -m brainscore.lint brainscore/models/<name>       # or brainscore/benchmarks/<name>, data, metrics, tools, ...
python -m brainscore.lint                                # every plugin folder
```

It finds what a read of the source can find: an ability found by `hasattr`, a private read or a class check,
a named method on a subject, a private name imported from the library or from another plugin, a heavy import
that the registration loads, a registration line the plugin runner cannot read, a missing `test.py`, the bare
channel `vision`, and the rules of a benchmark (no `reset()` on the subject, no `region_layer_map`, answers
and answer policy, no square root of a ceiling, no `available_modalities`, no `Score(` of its own). It cannot
see what needs a run: that a declaration is true, or a score.

Then run the check for each plugin kind you changed, from the root of the checkout, with `RESULTCACHING_DISABLE=1`.
These checks need the `test` extra (it adds `pytest-check`), which the new-machine install does not give.
Before you run them, install the four checkouts with `"./unified[notebooks,test]"` as in
[With the four repositories already side by side](docs/guides/install.md#with-the-four-repositories-already-side-by-side).

```bash
# A model: its own test, then the generic suite (it runs once for each identifier the folder registers)
pytest brainscore/models/<name>/test.py
pytest brainscore/model_helpers/generic_plugin_tests.py --plugin_directory brainscore/models/<name>

# A benchmark: the test.py files in its folder (add -m "not slow" to skip the tests that need real data)
pytest brainscore/benchmarks/<name>

# A data plugin, a metric or a tool: the test.py in its folder
pytest brainscore/data/<name>/test.py
pytest brainscore/metrics/<name>/test.py
pytest brainscore/tools/<name>/test.py

# Every plugin: the checks that import all plugins (registration lines, data packaging)
pytest tests/test_package/test_plugin_registrations.py tests/test_data/test_data_packaging.py
```

A finding of the linter names the rule and what to do (for R15: build a ceiling inside `ceiling=` and return the
score with `benchmark_score`). The repository's tests run the same finders on the whole library.

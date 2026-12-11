# Extending the Unified Model Interface

[Build tools and integrations](docs/guides/extend.md) | [Your own package](docs/guides/your_own_package.md) | [Support matrix](docs/reference/features.md)

Extend the unified interface through six registries and Capability.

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

Everything is a factory registered under a string identifier. All six registries live
in `brainscore/__init__.py`, and each refuses a second registration of a key from another source:

```text
data_registry:         Dict[str, Callable[[], DataAssembly]]
stimulus_set_registry: Dict[str, Callable[[], StimulusSet]]
metric_registry:       Dict[str, Callable[[], Metric]]
benchmark_registry:    Dict[str, Callable[[], Benchmark]]
model_registry:        Dict[str, Callable[[], Subject]]
data_builder_registry: Dict[str, Callable[[], DataBuilder]]   # how each data plugin is packaged (package_data)
```

Each `load_*` checks this package first, then falls back to the legacy domain
registries (the order is below), so legacy domain plugins remain loadable by id. Note
that those domain registries populate lazily — see
[Finding models and benchmarks](docs/guides/score_a_model.md#find-models-and-benchmarks) before concluding something is
missing because it is not in a registry dict.

A plugin is a subpackage whose `__init__.py` adds a factory to the
matching registry. A subpackage of `brainscore/{models,benchmarks,data,metrics}/` whose
name does not start with `_` is imported when an identifier on a registry line of its
`__init__.py` is asked for (as in brainscore_vision), so a new folder registers by its presence;
no other file changes. `import brainscore` imports no plugin folder. A registration loads no heavy
package (the generic plugin check refuses one): `model.py` imports torch inside its functions, or
`__init__.py` imports `model.py` inside the factory. Write each identifier as a
literal, in every kind of plugin folder (data too): `model_registry['my-model'] = ...`; the
loader finds the folder by that line, and a key made in a loop or from a constant is not found. A plugin in another package (another repository) registers when you import that package before you load it; there is no entry point. Load by id.
A model or benchmark plugin's test is `test.py` in the plugin's folder (`brainscore/models/<name>/test.py`, `brainscore/benchmarks/<name>/test.py`). Another plugin's test goes in `tests/test_<part>/test_<name>.py`, where `<part>` is the part of `brainscore` the plugin belongs to (for example `test_metrics`) of the Brain-Score repository, or in the tests of your own package ([Your own package](docs/guides/your_own_package.md)).
The folders in `templates/` are such plugins; started from the `templates/` folder, this
runs as written:

```python
import brainscore
import new_data, new_metric, new_benchmark, new_model   # importing a template registers it

# Load each template by its identifier
stimuli   = brainscore.load_stimulus_set('your-stimuli')
data      = brainscore.load_dataset('your-measurements')
metric    = brainscore.load_metric('your-metric')
model     = brainscore.load_model('your-model')
benchmark = brainscore.load_benchmark('your-benchmark')
score     = brainscore.score('your-model', 'your-benchmark')
print(len(stimuli), data.shape)   # 32 (32, 16)
```

The score is a number near zero: the template model has random weights.

`load_model`, `load_benchmark` and `load_dataset` check the unified registry first, then
the `brainscore_vision` and `brainscore_language` registries; `load_metric` and
`load_stimulus_set` fall back to `brainscore_vision` only.

---

## Extension seams

The model template builds a `BrainScoreModel`; the benchmark template scores any `Subject` through typed helpers such as `neural_response`, which call `participate(session)`. For a session-native integration, implement `Subject.participate(session)` and use a benchmark or protocol that consumes that contract. A bare `Subject` is not required to implement `process()` or region mapping.

| Seam | Lives in | Implements | Contract | Template |
|------|----------|---------------|----------|----------|
| **Model** | `brainscore/models/<name>/` | `get_model() -> BrainScoreModel` | `Subject.participate(session)`; `BrainScoreModel.process(row)` answers one step of a loop that a simulator owns, not the contract | `templates/new_model/` |
| **Benchmark** | `brainscore/benchmarks/<name>/` | a `BenchmarkBase` subclass | `__call__(subject) -> Score` | `templates/new_benchmark/` |
| **Metric** | `brainscore/metrics/<name>/` | a `Metric` subclass | `__call__(assembly1, assembly2) -> Score` | `templates/new_metric/` |
| **Data / Stimulus set** | `brainscore/data/<name>/` | loaders registered in `data_registry` / `stimulus_set_registry` | return a `StimulusSet` and a `DataAssembly` | `templates/new_data/` |
| **Tool** | in the repository: `brainscore/tools/<name>.py` and one line in `_TOOLS` (`brainscore/tools/_registry.py`); in your own package: `register_tool(identifier, factory)` | a `Tool` subclass | `on_event(event)`; see [Extend UMI](docs/guides/extend.md#a-new-tool) | `templates/new_tool/` |
| **Capability** | constructor slots on `BrainScoreModel`, or your own package | a function (`answer` / `policy` / `intervention`) or a registered `Capability` | see below | `templates/new_capability/` |

Reference registered data from a benchmark with `load_dataset` /
`load_stimulus_set`.

### Seam 1 — a new model

A model is one `BrainScoreModel` construction. The optional slots decide which dispatch branches it
can take (see the architecture map at https://brain-score.github.io/public/UMI/architecture.html for the full router):

```python
from brainscore import BrainScoreModel
from brainscore import model_registry

def get_model():
    return BrainScoreModel(
        identifier='my-model',
        model=backbone,                       # nn.Module, or None for output-only
        region_layer_map={'IT': 'blocks.16'}, # brain region -> layer path
        extractor={'vision': wrapper},        # wrapper owns input preparation and recording
        # optional capability slots:
        # answer=..., policy=..., intervention=...,
        # behavioral_readout_layer=..., memory=...,
    )

model_registry['my-model'] = get_model
```

The folder registers by its presence. Run `auto_register` to
infer the wrapper, layers, and a provisional `region_layer_map`, then refine with the
layer-mapping explorer.

Factories that fetch multi-gigabyte checkpoints should use the local pre-download
guard of `brainscore.model_helpers.downloads` before any loader call; see [model downloads](docs/reference/model_downloads.md) and
`brainscore/models/blip2_opt_2_7b/model.py` for the pattern.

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

#### A policy that keeps history

A policy has one form: `policy(row) -> {output channel: payload}`. The session sends
one row per step and keeps no history for the policy. A policy that needs earlier steps
keeps them itself and empties them in `reset()`:

```python
from collections import deque

import numpy as np

import brainscore
from brainscore import BrainScoreModel


def same(a, b):
    """Whether two observations are equal; an observation can be a dict of arrays."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
    return np.array_equal(a, b)


class TurnWhenBlocked:
    """Moves on; turns when the last move left the observation unchanged."""

    def __init__(self, max_history=8):
        self.history = deque(maxlen=max_history)   # (observation, action) pairs, oldest first

    def reset(self):
        self.history.clear()

    def __call__(self, row):
        observation = row['observation']
        blocked = bool(self.history) and same(self.history[-1][0], observation)
        action = (self.history[-1][1] + 1) % 4 if blocked else 0   # 4 directions; 0 is the first
        self.history.append((observation, action))
        return {'motor': action}


# Subject with the history-keeping policy
subject = BrainScoreModel(identifier='turn-when-blocked', policy=TurnWhenBlocked(),
                          policy_in_channels=('observation', 'vision:image'))   # the rows of the picture board
score = brainscore.score(subject, 'GridGame-reach-5x5')   # 15 episodes, so 15 resets
```

The grid game's observation is a dict of arrays, so the policy compares observations
with `same`; `==` on two arrays is an array, not one truth value.

The model calls `reset()` of the object given as `policy=` when an episode begins (every
`begin` signal: at the start of each closed-loop session, and of each trial when the
task's `trial_memory` is `'none'`) and when `model.reset()` runs. The same holds for every
part (`policy=`, `answer=`, `reply=`, `likelihood=`, an extractor): `reset()` is called on
a part that has it, and on the object of a part that is a bound method (`policy=agent.act`
resets `agent`), once per object. Declare in `policy_in_channels` every row key
the policy reads (default `('observation',)`); the session sends only those. Declare in
`policy_out_channels` the outputs the policy answers on (default `('motor',)`).

### Seam 2 — a new benchmark

A benchmark drives the subject model and scores it. Subclass `BenchmarkBase`, implement
`__call__(subject)`:

```python
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.metrics import Score
from brainscore_core.streaming_helpers import neural_response
from brainscore import benchmark_registry, load_dataset, load_metric, load_stimulus_set
from brainscore.benchmarks import benchmark_score, not_estimated

BIBTEX = ''   # the citation of the data


class YourBenchmark(BenchmarkBase):
    # Checked before any compute, so a mismatched model is N/A instead of failing mid-run.
    # The inputs are read from stimulus_set: each stimulus column feeds one channel.
    requested_output_channels = {'neural:IT'}

    def __init__(self):
        super().__init__(identifier='my-benchmark', ceiling=not_estimated('the recorded responses'),  # or Score(your estimate)
                         version=1, parent='neural', bibtex=BIBTEX)
        self._assembly = load_dataset('your-measurements')      # target measurements
        self.stimulus_set = load_stimulus_set('your-stimuli')
        self._metric = load_metric('your-metric')

    def __call__(self, subject):
        # Runs a session through subject.participate; works for any Subject.
        predictions = neural_response(
            subject=subject,
            stimuli=self.stimulus_set,
            outputs=['neural:IT'],
            time_bins=[(70, 170)],
        )                                                    # -> NeuroidAssembly
        raw = self._metric(predictions, self._assembly)
        return benchmark_score(self, raw=raw, metric='your-metric')


benchmark_registry['my-benchmark'] = lambda: YourBenchmark()
```

`benchmark_score` writes the attributes every unified score carries (`raw`, `ceiling`,
`normalized`, `metric`, `benchmark_version`). The score is `raw` divided by a measured
ceiling; with `not_estimated(reference)` it is `raw`, and the score states `reference`, and `normalized` says which. `templates/new_benchmark/benchmark.py` is a
complete version of this class that scores the template model as shipped.

The folder registers by its presence. For naturalistic /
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

A metric compares two assemblies and returns a `Score`. Subclass `Metric`:

```python
from brainscore_core.metrics import Metric, Score
from brainscore import metric_registry

class YourMetric(Metric):
    def __call__(self, assembly1, assembly2) -> Score:
        value = compare(assembly1, assembly2)   # the alignment computation
        score = Score(value)
        score.attrs['raw'] = ...                 # optional: per-unit / per-fold detail
        return score

metric_registry['my-metric'] = lambda: YourMetric()
```

Put it in its own folder, `brainscore/metrics/<name>/`, with the registry line in the folder's
`__init__.py` and its test in `tests/`; the folder registers by its presence. A reference lives at
`brainscore/metrics/topographic/` — `load_metric('topographic-alignment')` — which scores a model's
spatial unit layout against cortical topography (the correlation-vs-distance profile). Copy
`templates/new_metric/` to start. Keep predictivity, RSA, topographic, and SCA-style metrics
separate.

### Seam 4 — configure or extend a capability

There are two related extension levels:

1. **Configure an existing capability for a model.** Pass a function into a
   `BrainScoreModel` constructor slot; the built-in capability reaches it.
2. **Add a new capability.** In your own package, define typed payloads,
   register their channels with `register_channel`, subclass
   `brainscore.capabilities.Capability` and give an instance to each model
   that uses it: `BrainScoreModel(..., capabilities=[...])`. A capability runs
   sessions: `supports_session` claims the outputs a session requests and
   `participate` runs it. Every method takes the model first, named
   `subject`. No core edit is needed.

The constructor slots available to model authors are:

| Slot | Fires on | Signature |
|------|----------|-----------|
| `answer` | a plain `Choice` task | `(*, stimulus_row, instruction, label_set) -> str`, called with keywords |
| `policy` | a closed-loop row | `(row) -> {output channel: payload}` |
| `intervention` | `StateChange` | `(state_change) -> (PerturbationApplied, cleanup)` |

An `answer` function receives its arguments by keyword, so use these names:

```python
def answer(*, stimulus_row, instruction, label_set):
    reply = generate(stimulus_row, instruction)   # your model
    return reply  # a reply outside label_set is recorded as invalid, not as label_set[0]
```

`templates/new_capability/` shows both levels, with a runnable registered
capability that runs through `subject.participate(session)`.

Builders: a function that builds a part is called `build_<part>` and returns
it, for example `build_policy()` returns the function passed as `policy=`. The
ready-made builders follow the rule: `build_api_answer(...)` returns an `answer`,
`build_api_policy(...)` a `policy`, and `build_pytorch_intervention(model)` an
`intervention`.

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

```bash
# A model: its own test, then the generic suite (it runs once for each identifier the folder registers)
pytest brainscore/models/<name>/test.py
pytest brainscore/model_helpers/generic_plugin_tests.py --plugin_directory brainscore/models/<name>

# A benchmark: the test.py files in its folder (add -m "not slow" to skip the tests that need real data)
pytest brainscore/benchmarks/<name>

# A data plugin or a metric: its test in tests/test_<part>/
pytest tests/test_data/test_<name>.py
pytest tests/test_metrics/test_<name>.py

# Every plugin: the checks that import all plugins (registration lines, data packaging)
pytest tests/test_package/test_plugin_registrations.py tests/test_data/test_data_packaging.py
```

A finding of the linter names the rule and what to do (for R15: build a ceiling inside `ceiling=` and return the
score with `benchmark_score`). The repository's tests run the same finders on the whole library.

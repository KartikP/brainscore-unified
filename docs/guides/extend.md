# Extend UMI

You can add channels, tools and capabilities from your own package, without editing Brain-Score. Import your registration module before building models. [Your own package](your_own_package.md) shows the whole path, with a table of what goes where. Parts of this are still evolving; see [Feature status](../reference/features.md). The [interactive contract map](https://brain-score.github.io/public/UMI/architecture.html) shows how the parts connect.

## How Brain-Score finds a plugin

- **By its registry line.** A folder of `brainscore/{models,benchmarks,data,metrics,tools}/` whose name does not start with `_` is imported when an identifier on a registry line of its `__init__.py` is asked for. Write each identifier as a literal (`model_registry['my-model'] = ...`): a key made in a loop or from a constant is not found. `import brainscore` imports no plugin folder, and a registration imports no heavy package.
- **The order of the search.** `load_model`, `load_benchmark` and `load_dataset` look in `brainscore` first, then in `brainscore_vision` and `brainscore_language`; `load_metric` and `load_stimulus_set` fall back to `brainscore_vision` only; `load_tool` has no fallback. `list_models()`, `list_benchmarks()`, `list_metrics()`, `list_data()` and `list_tools()` list the identifiers and import no plugin.
- **Another package.** A package that names itself in the entry point group `brainscore.plugins` is searched after `brainscore`, in the same way ([Your own package](your_own_package.md)). An identifier on a line of two packages is an error that names both. A package that is named but not installed is an error when one of its identifiers is asked for, and in each listing (`list_models()` and the others). A folder that fails to import is an error only when one of its identifiers is asked for.
- **The registries.** All seven are in `brainscore/__init__.py`, and each refuses a second registration of a key from another source: `model_registry`, `benchmark_registry`, `metric_registry`, `data_registry`, `stimulus_set_registry`, `data_builder_registry` (how each data plugin is packaged) and `tool_registry` (called with the tool's configuration).

## Kinds of plugin

Each kind of plugin is one folder with one registry line in its `__init__.py`. `python -m brainscore.new <kind> <identifier>` makes the folder from its template, writes the identifier on the registry line and in the class names, and prints the test command and the `TODO` places. `--package <folder>` writes into your own package. Nothing else registers a plugin. Each template is in [`templates/`](../../templates/README.md), with one script that loads the five plugin templates (a capability has no registry).

| Kind | Folder | You write | Load with | Page |
|------|--------|-----------|-----------|------|
| **Model** | `brainscore/models/<name>/` | `get_model() -> BrainScoreModel`, or a `Subject` subclass with `participate(session)` | `load_model('id')` | [Wrap your model](wrap_your_model.md) |
| **Benchmark** | `brainscore/benchmarks/<name>/` | a `BenchmarkBase` subclass, `__call__(subject) -> Score` | `load_benchmark('id')` | [Write a benchmark](write_a_benchmark.md) |
| **Metric** | `brainscore/metrics/<name>/` | a `Metric` subclass, `__call__(assembly1, assembly2) -> Score` | `load_metric('id')` | [`templates/new_metric/`](../../templates/new_metric/README.md) |
| **Data / Stimulus set** | `brainscore/data/<name>/` | loaders that return a `StimulusSet` and a `DataAssembly` | `load_stimulus_set('id')` / `load_dataset('id')` | [Add a data plugin](add_data.md), [`templates/new_data/`](../../templates/new_data/README.md) |
| **Tool** | `brainscore/tools/<name>/` | a `Tool` subclass with `on_event(event)` | `load_tool('id')` | [Extend UMI](#a-new-tool), [`templates/new_tool/`](../../templates/new_tool/README.md) |
| **Capability** | your own package (not a plugin folder; no registry) | a `Capability` subclass, the code that runs one kind of session by calling the model's parts; you give it to one model. Most models need only parts (`answer`, `reply`, `policy`, `intervention`) | `capabilities=[...]` on a model | [Extend UMI](#a-new-capability), [`templates/new_capability/`](../../templates/new_capability/README.md) |

A benchmark reads registered data with `load_dataset` and `load_stimulus_set`.

The interface evaluates checkpoints; it does not train. For an analysis that produces no `Score`, run an [experiment](experiments.md) ([Lesson 10](../../notebooks/lessons/10_run_an_experiment.ipynb)).

## A new channel

Register a channel with `register_channel(CatalogEntry(...))` from `brainscore_core.io_catalog`. [Your own package](your_own_package.md#the-package) registers the output channel `eye_position` in a complete example (`mylab_ext`).

Experiments and benchmark scoring both refuse a channel that is not registered.

An input channel can also claim stimulus-table columns. Each column then feeds the channel: a table session sends it on that channel, pre-flight accepts the channel, and a subject that does not declare the channel does not get the column.

```python
from brainscore_core.io_catalog import CatalogEntry, register_channel

register_channel(CatalogEntry(name='odor', direction='input', carried_by='StimulusSet column',
                              payload_contract='an odorant name', handled_by='my_package'),
                 columns=('odor_name',))
```

One table says which channel each column feeds: `brainscore_core.io_catalog.stimulus_columns()`. Core's columns are there too, for example `image_path` feeds `vision:image`, `video_path` feeds `vision:video`, `sentence` feeds `text` and `audio_path` feeds `audio`. A column that already feeds a channel needs `replace=True`.

## A new tool

A tool observes or changes an experiment. Subclass `Tool` and override what you need. `templates/new_tool/` is a complete tool with its test.

```python
from brainscore.experiments import Tool

class CountOutputs(Tool):
    identifier = 'count-outputs'    # the tool identifier: it identifies the tool
    name = 'output_count'           # the label of this instance in a run record

    def __init__(self):
        self.count = 0

    def on_event(self, event):
        if event['kind'] == 'output':
            self.count += 1
```

The experiment calls `on_event` with one dict per event. A tool keeps its result on itself, as `count` here. Copy payloads before keeping them; never modify them.

| Key | Value |
| --- | --- |
| `kind` | what happened: `repetition_start`, `session_context`, `input`, `output`, `error`, `repetition_end`; tools add `intervention`, `intervention_start`, `intervention_end`, `activity`, `patch_reference` |
| `payload` | for `input` and `output` of a session, the `StreamEvent` (`channel`, `payload`, `t_ms`, `meta`); for the other kinds, a dict. The `payload` of a `StreamEvent` on `behavior:<format>` is an assembly with a `choice` axis for a readout model, or one checked row (a dict) for a one-trial answer ([Answers](../reference/answers.md#how-an-answer-was-given)) |
| `source` | who published it: `'protocol'`, or the `name` of a tool |
| `tool_identifier` | the tool identifier of the tool that published it; `None` for the protocol |
| `condition`, `repetition_id` | the condition and the repetition the event belongs to |
| `event_id` | one identifier per input; its outputs carry the same one |
| `sequence`, `elapsed_s` | the order of the event in the repetition, and seconds since the run started |

A tool that needs outputs from the subject names them in `requested_output_channels` (for example `frozenset({'neural:IT'})`); `TaskProtocol` requests them. For resources or saved files, override `attach(context)` as a context manager; add `validate` and `describe` for requirements and configuration.

**Register it.** A tool registers as a model does: one line `tool_registry['<tool identifier>'] = <loader>` in the `__init__.py` of a plugin folder `brainscore/tools/<name>/` (start from [`templates/new_tool/`](../../templates/new_tool/README.md)). The folder is imported only when `load_tool` asks for one of its tool identifiers, and `list_tools()` reads the lines without an import. `load_tool(tool_identifier, **configuration)` calls the loader with the configuration. The tools that ship are in `brainscore/tools/builtin/__init__.py`: each loader imports its module at load time and, for a fitted tool, loads the saved tool of `artifact=`. A tool's `.identifier` is its tool identifier and identifies the tool; its `.name` is the label of this instance in a run record. A run refuses a tool whose class states no `identifier`.

A tool in your own package or script is the same line, run before `load_tool`:

```python
from brainscore import load_tool, tool_registry
tool_registry['count-outputs'] = CountOutputs         # a class or any function that returns a tool
print(load_tool('count-outputs').count)               # 0
```

A complete external package is in [examples/partner_tool](../../examples/partner_tool/README.md).

## A new instrumentation backend

To let `RecordActivity` and `Ablate` reach a framework other than PyTorch, implement an object with `describe`, `validate`, `record` and `ablate`. The last two return context managers that clean up even after a partial failure.

## A new capability

A `Capability` is the code in a model that runs one kind of session; it calls the parts that you gave. Most models need only parts; write a capability only for a kind of session that no built-in one runs. Subclass `Capability` (from `brainscore.capabilities`) and give an instance to the model: `BrainScoreModel(..., capabilities=[MyCapability()])`. Use this only when the behavior belongs inside the subject; for observing or changing runs, write a tool. A new output often needs no capability: see [A new kind of output](new_output.md#a-channel-or-a-capability).

A capability runs sessions. It claims the outputs a session requests (`supports_session(subject, channels)`) and runs it (`participate(subject, session)`); `subject.participate(session)` selects it.

Every method takes the model first, named `subject`. Settings go to the capability's constructor. A capability keeps its state on itself, so give each model its own instance; `reset(subject)` runs when the model resets.

For each session the model selects one claimant: an added capability runs a session that a built-in one also claims; two added claimants, or two built-in ones, are an error. See `templates/new_capability/`.

## Your own wrapper

A wrapper (an extractor) runs the network and returns the activity of the layers it is asked for: `extractor(stimuli, layers)` returns a `NeuroidAssembly` with one row per stimulus, in the order of `stimuli`, and the `stimulus_id` of each row. Give each axis at least two coordinates (`stimulus_id` and `stimulus_index`; `neuroid_id` and `layer`): with one alone, the assembly keeps the values and loses the name, and a metric then stops with `KeyError: 'stimulus_id'`. [A model with its own environment](wrap_your_model.md#a-model-with-its-own-environment) has a complete one. The wrappers of `brainscore.model_helpers` do all of the following; a wrapper of your own does what it needs.

- **Activation cache.** State every setting that changes the output in `cache_config()`. Turn result caching off when a setting cannot be stated. Change weights in place (`.data`, NumPy edits) only between runs. See [Activation caching](../reference/caching.md).
- **Recording during a task.** Give the wrapper `record(layers, stimuli)` (see `brainscore/extractor.py`): a region is then recorded from the forward pass that another part (`reply`, `likelihood`, `answer`, `policy`) runs on `stimuli` (None for a policy step). Build it on `LiveRecording` and on the functions that your `__call__` uses to reduce and package, so the task recording equals the passive recording when the network gets the same input. A model whose answering part prepares the input in its own way (a chat processor) records what the network got. Without `record`, a region is recorded during a task only through hooks on the network passed as `model=`; otherwise `score` raises `ExecutionNotFeasibleError` before any compute.
- **What a task recording refuses before any pass**: `AudioWrapper` clips of different lengths or longer than `max_duration_sec`; `VideoWrapper` clips that `context_window_ms` tiles into several windows, clips over `max_clip_ms`, clips of different clocks or numbers of frames; `VLMVideoWrapper` clips of different numbers of time steps; a video recording during a policy step. In its forward pre-hook it refuses a pass with several prompts or clips, and a later pass of the same presentation with other input. A generating model is recorded at its first pass, the prompt.
- **Several regions in one pass.** A wrapper that declares `independent_layers = True` runs once for all regions of a session, and each region gets its own layers. Declare it only if its output for some layers, cut to one layer, is exactly its output for that layer alone (values, coordinates, attributes): for example, number the units of each layer from zero (`neuroid_num`). Any other wrapper runs once for each region.

### Regions per pass: `BRAINSCORE_REGIONS_PER_PASS`

This environment variable selects how a session that requests several regions records them. It is read when a session starts; a value other than `all` or `one` stops the session before any compute.

- **`all`** (the default): one pass records every requested region of a wrapper that declares `independent_layers`. The outputs of all those regions are in memory at the same time.
- **`one`**: each region gets its own pass. Use it when the memory check refuses a run, or when a run with many regions or large layers runs out of memory. Scores are the same under both values.
- A task answered by a readout honors the value. A task answered by `answer`, `reply` or `likelihood`, and a policy step, records every region during the one pass that answers, under both values.
- Layers of different dtypes cannot share one call: a wrapper of `brainscore.model_helpers` refuses such a call, and a session records each region in its own call.

Set it for one run only, for example `BRAINSCORE_REGIONS_PER_PASS=one python my_run.py`. A benchmark that sets it restores the earlier value.

## A file to download

A plugin that fetches one file itself (weights or a data file) uses `download` of `brainscore.model_helpers.downloads`: it continues a cut download, retries, runs your check, and gives the file its final name only when it is complete. One caller at a time writes a target. A factory that fetches a checkpoint of several gigabytes first calls the local check of the same module; see [Large model downloads](../reference/model_downloads.md) and `brainscore/models/blip2_opt_2_7b/model.py`.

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

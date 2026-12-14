# Extend UMI

You can add channels, tools and capabilities from your own package, without editing Brain-Score. Import your registration module before building models. [Your own package](your_own_package.md) shows the whole path, with a table of what goes where. Parts of this are still evolving; see [Feature status](../reference/features.md).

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

A tool observes or changes an experiment. Subclass `Tool` and override what you need.
`templates/new_tool/` is a complete tool with its test.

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

The experiment calls `on_event` with one dict per event. A tool keeps its result on
itself, as `count` here. Copy payloads before keeping them; never modify them.

| Key | Value |
| --- | --- |
| `kind` | what happened: `repetition_start`, `session_context`, `input`, `output`, `error`, `repetition_end`; tools add `intervention`, `intervention_start`, `intervention_end`, `activity`, `patch_reference` |
| `payload` | for `input` and `output` of a session, the `StreamEvent` (`channel`, `payload`, `t_ms`, `meta`); for the other kinds, a dict. The `payload` of a `StreamEvent` on `behavior:<format>` is an assembly with a `choice` axis for a readout model, or one checked row (a dict) for a one-trial answer ([Behavior](behavior.md#how-an-answer-was-given)) |
| `source` | who published it: `'protocol'`, or the `name` of a tool |
| `tool_identifier` | the tool identifier of the tool that published it; `None` for the protocol |
| `condition`, `repetition_id` | the condition and the repetition the event belongs to |
| `event_id` | one identifier per input; its outputs carry the same one |
| `sequence`, `elapsed_s` | the order of the event in the repetition, and seconds since the run started |

A tool that needs outputs from the subject names them in `requested_output_channels`
(for example `frozenset({'neural:IT'})`); `TaskProtocol` requests them. For resources or
saved files, override `attach(context)` as a context manager; add `validate` and
`describe` for requirements and configuration.

**Register it.** A tool registers as a model does: one line
`tool_registry['<tool identifier>'] = <loader>` in the `__init__.py` of a plugin folder
`brainscore/tools/<name>/` (start from [`templates/new_tool/`](../../templates/new_tool/README.md)).
The folder is imported only when `load_tool` asks for one of its tool identifiers, and
`list_tools()` reads the lines without an import. `load_tool(tool_identifier, **configuration)`
calls the loader with the configuration. The tools that ship are in
`brainscore/tools/builtin/__init__.py`: each loader imports its module at load time and, for a
fitted tool, loads the saved tool of `artifact=`. A tool's `.identifier` is its tool
identifier and identifies the tool; its `.name` is the label of this instance in a run record.
A run refuses a tool whose class states no `identifier`.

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

A `Capability` adds a new kind of input handling to `BrainScoreModel` itself, with its own channels. Subclass `Capability` (from `brainscore.capabilities`) and give an instance to the model: `BrainScoreModel(..., capabilities=[MyCapability()])`. Use this only when the behavior belongs inside the subject; for observing or changing runs, write a tool. A new output often needs no capability: see [A new kind of output](new_output.md#a-channel-or-a-capability).

A capability runs sessions. It claims the outputs a session requests (`supports_session(subject, channels)`) and runs it (`participate(subject, session)`); `subject.participate(session)` selects it.

Every method takes the model first, named `subject`. Settings go to the capability's constructor. A capability keeps its state on itself, so give each model its own instance; `reset(subject)` runs when the model resets.

For each session the model selects one claimant: an added capability runs a session that a built-in one also claims; two added claimants, or two built-in ones, are an error. See `templates/new_capability/`.

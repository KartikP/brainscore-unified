# Your own package

You can extend Brain-Score from a package of your own, outside its repositories, with no edit to Brain-Score. This page shows the whole path once: register a channel, a subject and a tool, then run an experiment.

## What you need, and where it goes

| What you need | Where it goes |
| --- | --- |
| Another experiment platform (a game engine, a task library) | An adapter or a harness: [Experiments](experiments.md#connect-an-external-experiment-library-an-adapter), [External libraries](external_libraries.md) |
| A new data type that a subject reads or sends | A catalog entry with its payload and a validator: [Extend UMI](extend.md#a-new-channel), [A new kind of output](new_output.md) |
| A model family | Model parts on `BrainScoreModel`, or a subject adapter that implements `participate`: [Wrap your model](wrap_your_model.md) |
| A new way for `BrainScoreModel` to run a session | A capability: [Extend UMI](extend.md#a-new-capability) |
| Measure or change an experiment | A tool: [Extend UMI](extend.md#a-new-tool) |
| A scientific comparison with brain or behavior data | A benchmark and a metric: [Write a benchmark](write_a_benchmark.md), [the metric template](../../templates/new_metric/README.md) |

## The package

You write your own package, `mylab_ext`, outside the Brain-Score repositories: one file, `mylab_ext/__init__.py`. The example is made up and has no human data.

```python
# mylab_ext/__init__.py
import numpy as np
import brainscore
from brainscore_core import Subject
from brainscore_core.io_catalog import CatalogEntry, register_channel
from brainscore_core.streaming import StreamEvent
from brainscore.experiments import Tool

# New output channel: gaze position, shape (2,)
register_channel(CatalogEntry(
    name='eye_position',
    direction='output',
    carried_by='StreamEvent',
    payload_contract='gaze in degrees of visual angle, shape (2,)',
    handled_by='mylab_ext',
    owner='my-lab',
    shape_validator=lambda x: getattr(x, 'shape', None) == (2,)))  # checked on each payload


# Subject: answers each word with a gaze position
class Reader(Subject):
    identifier = 'mylab-reader'
    in_channels = {'text'}
    out_channels = {'eye_position'}

    def participate(self, session):
        while (event := session.next_input()) is not None:
            gaze = np.array([0.5 * len(event.payload), 0.0])  # x grows with word length
            session.respond(StreamEvent('eye_position', gaze, event.t_ms, dict(event.meta)))


# Tool: counts the subject's outputs
class CountOutputs(Tool):
    identifier = 'count-outputs'    # the tool identifier: it identifies the tool
    name = 'output_count'           # the label of this instance in a run record

    def __init__(self):
        self.count = 0

    def on_event(self, event):
        if event['kind'] == 'output':
            self.count += 1


# Register both by name
brainscore.model_registry['mylab-reader'] = Reader
brainscore.tool_registry['mylab-count-outputs'] = CountOutputs
```

The file registers everything at module level, so the registrations run once, when Python imports the package. `register_channel` refuses a second registration of a new entry with the same name, so a function that builds the entry and registers it fails when it is called a second time. A registry of `brainscore` refuses a name that another source registered, and a name of a plugin of `brainscore_vision` or `brainscore_language`, which yours would hide; the error names both.

## Use it by name

This package registers at module level, so Brain-Score finds its names after you import it. Your script imports the package first (`import mylab_ext`), then loads by name. On this page, the block above stands for that import.

A package with plugin folders needs no import. Put each plugin in a folder of its kind, as in `brainscore` (`mylab_ext/models/<name>/__init__.py` with the line `model_registry['mylab-reader'] = ...`), and name the package, by a top-level package name (no dot), in the entry point group `brainscore.plugins` of its `pyproject.toml`:

```toml
[project.entry-points."brainscore.plugins"]
mylab_ext = "mylab_ext"
```

After `pip install -e .` of your package, `load_model('mylab-reader')` finds the line, imports only that folder and loads the model; `list_models()` lists it with `mylab_ext` as its source. The folders `models/`, `benchmarks/`, `metrics/`, `data/` and `tools/` are searched, after those of `brainscore`. An identifier that is also on a line of `brainscore`, of another package, or of `brainscore_vision` or `brainscore_language` (whose plugin it would hide) is an error that names both. `python -m brainscore.new model mylab-reader --package mylab_ext` makes such a folder from the template and prints these lines when `pyproject.toml` lacks them. `python -m brainscore.lint <folder>` checks a plugin folder of your package.

```python
from contextlib import contextmanager
import json
import pandas as pd
from brainscore.experiments import Experiment, SessionProtocol
from brainscore import load_model, load_tool
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

# Stimuli: two words, sent on 'text'
words = StimulusSet(pd.DataFrame({'stimulus_id': ['w0', 'w1'], 'sentence': ['cat', 'elephant']}))
words.identifier = 'two-words'


# One session per repetition: the words, gaze requested
@contextmanager
def make_session(repetition):
    yield stimulus_session(words, ['eye_position'])


protocol = SessionProtocol(identifier='gaze-on-words', session_factory=make_session,
                           required_input_channels=['text'],
                           requested_output_channels=['eye_position'])
# Load the subject and the tool by name, then run
counter = load_tool('mylab-count-outputs')
experiment = Experiment(subject=load_model('mylab-reader'), protocol=protocol,
                        tools=[counter])
experiment.validate()          # checks channels and tools; runs nothing
result = experiment.run()
status = json.loads((result.directory / 'experiment.json').read_text())['status']
print(status, counter.count)   # complete 2
```

The session checks each answer against the catalog entry: a gaze of the wrong shape is refused (`payload failed shape_validator`). The experiment keeps the outputs only when a recorder saves them, for example `RecordInputsOutputs` ([Tools](../reference/tools.md#tools-of-an-experiment)).

## Test it

Keep the tests in your package. A test imports the package and checks a fact a user depends on through the public names, as the block above does. [examples/partner_tool](../../examples/partner_tool/README.md) is a complete package with its own `pyproject.toml` and tests.

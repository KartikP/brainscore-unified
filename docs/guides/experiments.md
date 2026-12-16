# Experiments

An **experiment** runs one subject through a protocol under named conditions and
repetitions, with recorders that say what to save. A **benchmark** is the same protocol
plus reference data and a score.

```
benchmark  = protocol + reference data + score
protocol   : for each condition, for each repetition:
                 reset -> one session -> reset
session    : trial, trial, trial, ...        (or one continuous stream)
```

[Lesson 10](../../notebooks/lessons/10_run_an_experiment.ipynb) builds one study three
ways (a session run by hand, an experiment, a benchmark), and
[Lesson 11](../../notebooks/lessons/11_interventions_in_an_experiment.ipynb) adds
interventions. This page is the reference for what they use.

## The pieces

The code on this page runs as written. A small network with an `answer` part and an
`intervention` part stands in for your subject, eight random images with a `brightness`
column for your stimuli, and a lesion of `layer3` for your intervention:

```python
import os
import tempfile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from brainscore import BrainScoreModel
from brainscore.model_helpers.intervention import build_pytorch_intervention
from brainscore_core import Perturbation, Selection, StateChange, TaskContext
from brainscore_core.responses import Choice
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper


# Stand-in network as a subject, eight images, a task, a lesion
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer3 = torch.nn.Conv2d(3, 12, 3)
        self.layer4 = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
                                          torch.nn.Flatten(), torch.nn.Linear(12, 6))

    def forward(self, x):
        return self.layer4(self.layer3(x))


def preprocess(paths):
    images = [np.asarray(Image.open(path).convert('RGB'), np.float32) / 255 for path in paths]
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)


torch.manual_seed(0)
net = Net().eval()

workspace = tempfile.TemporaryDirectory()      # removed when the script ends
folder = workspace.name
rows = []
for index in range(8):
    pixels = np.random.RandomState(index).randint(0, 256, (8, 8, 3), dtype=np.uint8)
    path = os.path.join(folder, f'{index}.png')
    Image.fromarray(pixels).save(path)
    rows.append({'stimulus_id': f'image{index}', 'image_path': path,
                 'brightness': 'bright' if pixels.mean() > 128 else 'dark'})   # a stimulus factor
stimuli = StimulusSet(pd.DataFrame(rows))
stimuli.identifier = 'my-images'


def answer(*, stimulus_row, instruction, label_set):
    """Reads the network's first output unit as the choice."""
    images = preprocess([stimulus_row['image_path']]).to(next(net.parameters()).device)
    with torch.no_grad():
        return label_set[int(net(images)[0, 0] > 0)]


subject = BrainScoreModel(identifier='my-cnn', model=net, region_layer_map={'V4': 'layer3', 'IT': 'layer4'},
                          extractor={'vision': PytorchWrapper(identifier='my-cnn', model=net,
                                                              preprocessing=preprocess)},
                          answer=answer, intervention={'lesion': build_pytorch_intervention(net)})
task = TaskContext(instruction='Animal or vehicle?', response=Choice(['animal', 'vehicle']))
lesion = StateChange(kind='ablation', target=Selection(layer='layer3'),   # all of layer3
                     perturbation=Perturbation(kind='zero'))
```

```python
from brainscore.experiments import Experiment, Intervene, RecordBehavior, RecordNeural, TaskProtocol

# Two conditions; record IT and choices; lesion in one
protocol = TaskProtocol(stimuli=stimuli, task=task, identifier='animal-or-vehicle',
                        conditions=['intact', 'lesioned'], repetitions=[0])
experiment = Experiment(subject=subject, protocol=protocol,
                        tools=[RecordNeural(['IT']), RecordBehavior(),
                               Intervene(lesion, conditions=['lesioned'])],
                        output_dir='runs/my-study')
experiment.validate()          # checks subject, protocol and tools against each other; runs nothing
result = experiment.run()
# Read back the saved results
choices = result.behavior(condition='lesioned', repetition=0, measure='choice')
it = result.neural('IT', condition='lesioned', repetition=0)
```

- `TaskProtocol` builds each session from the stimuli and the task, and resets the subject
  before and after every repetition.
- `validate()` raises before any compute when a recorder asks for a region the subject does
  not declare, a passive task is asked for answers, a required trait is missing, or the
  stimuli carry no input the subject takes.
- A run lives in a temporary folder until the result is no longer used. Pass
  `output_dir='runs/my-study'`, or call `result.save('runs/my-study')`, to keep it. A named
  folder must be new, so a run never overwrites another. A process that is killed leaves its
  temporary folder in the system's temporary folder; give `output_dir` for a run you want to
  keep or control.

## Conditions and stimulus factors

Conditions name states of the subject: intact, lesioned, a scaled layer. A factor of the
stimulus (image noise, contrast, word length) belongs in the stimulus table as a column.
Every trial then carries its level, and the analysis groups by that column. A design that
crosses both, such as a psychometric curve under a lesion, has the stimulus factor in the
table and the lesion in the conditions.

## Writing it as a benchmark

A small `Benchmark` subclass runs the same experiment in `__call__` and compares the saved
assembly with reference data; the end of Lesson 10 has a complete one, and
[Write a benchmark](write_a_benchmark.md) covers benchmark authoring.

## When to use manual sessions

`TaskProtocol` is the standard path for a fixed stimulus table. Use `SessionProtocol`
with a session factory only for custom event ordering, continuous streams or environments
that need their own session construction. The factory receives
`Repetition(condition, identifier)`, and the protocol still owns resets.
`CallableProtocol` instead wraps an existing evaluator that owns its loop and resets.

For interventions, attach `Intervene(change, conditions=[...])` after the recorders.
It sends the intervention with `apply_state_change` at the start of each matching
repetition and undoes it by its handle at the end. This is the way to change a
subject through its intervention part ([Perturb and select units](perturb_and_select_units.md) compares it with the network tools). A readout is fitted on the network as it is during the run (`readout_fit='current'`,
the default). `TaskContext(..., readout_fit='intact')` fits it with every change switched
off and tests the changed network, as an animal trained before a lesion is tested after it.
Each change stays in place during the fit, so the order of the hooks on the network does
not change. Only a change made by `build_pytorch_intervention` can be switched off; with
another intervention part active, the fit stops with an error. A change made by a network
tool (`Ablate`, `ScaleActivity`, `PatchActivity`) is not the subject's and cannot be switched
off: the experiment refuses a network tool with `readout_fit='intact'` before any compute
(`ExecutionNotFeasibleError`). Send the change with `Intervene`, or use `readout_fit='current'`.

For models that generate answers, `RecordNeural(..., during='prompt')` keeps the prompt
forward pass. The extractor must support recording during answers. Declared channels
and traits are pre-flight checks; they do not guarantee every task setting, data file
or extractor implementation is valid. Such errors may be raised when a session starts.

`RecordInputsOutputs` can additionally save input events and lifecycle events for
`result.record` and replay. Neural and behavioral recorders save their own folders;
they do not by themselves create a complete input replay log.

See [Lesson 10](../../notebooks/lessons/10_run_an_experiment.ipynb) for the executable
version and [Write a benchmark](write_a_benchmark.md) for benchmark authoring details.
The bundled [asset notes](../../notebooks/assets/lessons/README.md) record data and weight sources.

# Reference

## Lower-level tools

When the recorders do not cover what you need, build sessions yourself and attach tools that reach into the network. A subject is changed with `Intervene`, as here. `Ablate`, `ScaleActivity` and `PatchActivity` hook the network outside the subject: for a model that is not a subject (an OpenPI policy server, a bare network), or for a change that no `StateChange` says, such as patching activity. [Perturb and select units](perturb_and_select_units.md#interventions) lists who undoes the change, refits the readout and keeps the record in each case.

```python
from contextlib import contextmanager
from brainscore_core.streaming_helpers import stimulus_session
from brainscore.experiments import (Experiment, SessionProtocol, RecordInputsOutputs,
                                    RecordActivity, Intervene, TorchInstrumentation)

@contextmanager
def make_session(repetition):                # repetition.condition, repetition.identifier
    yield stimulus_session(stimuli, ['behavior:choice'], task)   # a behavior session needs its task

protocol = SessionProtocol(identifier='silence-layer3', session_factory=make_session,
                           conditions=['baseline', 'silenced'], repetitions=[0, 1, 2],
                           required_input_channels=['vision:image'], requested_output_channels=['behavior:choice'])

# Tools that save events, lesion, and record layer3
experiment = Experiment(
    subject=subject,
    protocol=protocol,
    tools=[RecordInputsOutputs(),                          # save inputs, outputs, events
           Intervene(lesion, conditions=['silenced']),     # zero layer3 in one condition
           RecordActivity(['layer3'])],                    # every forward pass, unaggregated
    instrumentation=TorchInstrumentation(net),
    output_dir='runs/silence-layer3',
    metadata={'checkpoint': 'v1.2', 'seed': 7},            # your own notes, saved with the run
)
experiment.validate()          # checks channels and tools without running the model
result = experiment.run()
```

List tools in this order: recorders, activity recorded *before* an intervention, interventions, activity recorded *after*.

## Tools

| Tool | Does |
| --- | --- |
| `RecordNeural(regions)` | Requests `neural:<region>` from the subject and saves it. Read with `result.neural(region, condition=...)`. |
| `RecordBehavior(formats=None)` | Requests the answer in the task's first format (the choice of a `Choice`) and saves it; `RecordBehavior(['choice', 'probabilities'])` names more. A format the task's response does not name is refused before the run. Read with `result.behavior(condition=..., measure=...)`. |
| `Intervene(change, conditions=...)` | Sends an intervention (a `StateChange`) to the subject with `apply_state_change`, undone after each repetition. |
| `RecordInputsOutputs` | Saves every input, output and lifecycle event with its condition and repetition. Needs no access to model internals. |
| `RecordActivity(targets)` | Records layer outputs through instrumentation. |
| `Ablate(targets, conditions=...)` | Zeros layer outputs or a `Selection` of units of a network that is not a subject, in chosen conditions. |
| `ScaleActivity(targets, factor=0.5)` | Multiplies outputs of a network that is not a subject by a factor. |
| `PatchActivity` | Replaces activity with activity recorded on another input. |

Each tool also loads by its tool identifier, in the order of the table: `load_tool('record-neural', regions=[...])`, `'record-behavior'`, `'intervene'`, `'record-io'`, `'record-activity'`, `'ablate'`, `'scale-activity'`, `'patch-activity'`. [Which tool changes the model](../reference/interpretability_tools.md#which-tool-changes-the-model) says which tools change the subject and which change layers outside it.

A tool watches a run in two places only: the session (`on_event`, `RecordInputsOutputs`,
and `observed(session, sink)` from `brainscore.instrumentation` outside an experiment) for
inputs and outputs, and `TorchInstrumentation` (`RecordActivity`) for layers. No experiment
tool wraps a method of the subject. `Witness` (`brainscore.witness`), an observer used
outside experiments, is the exception: inside its `with` block it replaces the subject's
`participate` with one that watches the session, and it restores the method at the end.

Targets are layer paths or `Selection` objects, the same ones used in [Perturb and select units](perturb_and_select_units.md).

## See what the network took in

The tool `record-percept` captures the tensor that enters a network, after resizing,
cropping, normalizing or tokenizing, and turns it back into a picture, a text or a sound.
Like `ActivationWindow`, it is a context manager on the network (not on the subject): its
hooks are on only inside the `with` block, and it adds no forward pass.

```python
import torch
from brainscore import load_tool

network = torch.nn.Conv2d(3, 4, kernel_size=3)
with load_tool('record-percept', target=network, denorm=([0.5] * 3, [0.25] * 3)) as window:
    network(torch.zeros(1, 3, 8, 8))          # each forward pass inside the block is captured
print(window.summary()['by_modality'])
# {'vision': 1}
window.save('percept')                        # PNG files and manifest.json
```

`denorm` takes `(mean, std)` or the image processor that normalized the input; give
`tokenizer=` to `save` to write the text a language model read.

## Reopen a saved run

A run kept with `output_dir` or `result.save(path)` can be read again later, in a new session:

```python
from brainscore.experiments import ExperimentResult

result = ExperimentResult.open('runs/my-study')
trials = result.trials()           # one row per trial
it = result.neural('IT', condition='lesioned')
```

`trials()` has one row for each trial answer: `condition`, `repetition` and
`stimulus_id`, then the stimulus set's own columns (a brightness, a word length), then
each saved answer: `choice`, `p(<label>)`, `rt`, `rating`, `text`. For each answer,
`<answer>_state` and `<answer>_reason` are the state Brain-Score stored for the trial
(`valid`, `invalid` or `missing`) and why; `<answer>_raw`, `<answer>_valid` and
`<answer>_error` are the reply, whether the model side could read it, and why not. The
column `rows_from` says where the rows come from. For a session with finalized answers
(`'finalized answers'`) there is one row for each presented trial (a repeated stimulus
has one row for each time it was shown), and a trial the model did not answer has a row
with state `missing`. A session with no finalized answer (`'observed events'`) has one
row for each trial with an answer seen in the session, and a trial with no seen answer
has no row. A session has no finalized answer when it ended with an error, when a
history limit dropped responses, or when the session (or the replay of its record) made
no output request. An analysis can count or drop invalid and missing trials by their
state:

```python
valid = trials[trials['choice_state'] == 'valid']
# Share of 'animal' answers per condition and brightness
print(valid.groupby(['condition', 'brightness'])['choice'].apply(lambda c: (c == 'animal').mean()))
```

## Read and replay

```python
from brainscore.experiments import replay_sessions, compare_outputs

result = ExperimentResult.open('runs/silence-layer3')   # the run saved with RecordInputsOutputs
for event in list(result.record.events())[:3]:          # or RunRecord(...), from brainscore.run_record
    print(event['condition'], event['repetition_id'], event['kind'])
outputs = list(result.record.outputs())

# Replay the saved inputs; compare the outputs
replay = Experiment(subject=subject, protocol=replay_sessions(result.directory),
                    tools=[RecordInputsOutputs()], output_dir='runs/replay').run()
print(compare_outputs(result.directory, replay.directory)['equal'])   # True
```

Replay sends the saved inputs again. It does not re-run a simulator; in closed-loop tasks the new actions do not change the saved observations. Reattach intervention tools explicitly when replaying.

The output folder holds `experiment.json` (setup, status, provenance), `result.json`, and `inputs_outputs/` (events and arrays). A tool's `.identifier` is the tool identifier and identifies the tool; its `.name` is the label of this instance in the record: the setup lists each tool with both (`tool_identifier` and `name`), and each event that a tool publishes states both (`tool_identifier` and `source`). Without `output_dir`, that folder is temporary and is deleted with the result; replay and inspection need a kept run, so pass `output_dir` or call `result.save(path)` first. A failed run stays readable for diagnosis in a folder you named; `RunRecord.inspect(path)` reports what survived an interrupted run.

## Wrap an existing evaluator

```python
from brainscore.experiments import CallableProtocol
from brainscore.harnesses.adapter import run_request

def evaluate(subject, context):
    answers = []
    for trial in range(3):
        # One request is one session, recorded as record repetition `trial`.
        # Arguments: subject, context, repetition, stimuli, outputs, task
        session = run_request(subject, context, trial, stimuli, ['behavior:choice'], task)
        answers.append(session.collect('behavior:choice'))
    return my_score(answers)


def my_score(answers):                       # the evaluator's own scoring
    return len(answers)


protocol = CallableProtocol(identifier='classic-benchmark', evaluate=evaluate,
                            repetitions=[0, 1, 2])
print(Experiment(subject=subject, protocol=protocol).run().value)   # 3
```

The evaluator keeps its own loop, resets and scoring; the tools still attach.
`run_request` records each session between its own repetition boundaries, so
`replay_sessions` rebuilds it. For a system that is not a subject (a policy server,
an external library object), name the methods to record instead, for example
`CallableProtocol(..., methods=['infer'])`. There is no default method.

### Connect an external experiment library (an adapter)

An adapter maps an external library (CogGym, EWoK) onto the common channels.
`brainscore.harnesses.adapter` holds what every adapter
shares, so a new adapter writes only what is specific to its library:

1. How the library states a trial: one stimulus row (its parts in the library's
   order) and a `TaskContext` (the system text as the instruction, the generation
   settings on the response).
2. One `run_request(subject, context, repetition, stimuli, outputs, task)` per
   library request, and how the library parses the answer.
3. How the library scores the answers, as one number.
4. The benchmark: `required_input_channels`, `requested_output_channels`,
   `trial_memory`, `ceiling=not_estimated(reference)`, a `protocol()` that returns a
   `CallableProtocol`, a `__call__` that returns
   `run_recorded(subject, self.protocol(), output_dir)`, and the score from
   `adapter_score(self, value, metric=..., input_adaptation=..., context=context)`,
   where `input_adaptation` says why the number can differ from the library's own.

The adapter checks no compatibility itself: `score()` checks the pair once before
any compute.

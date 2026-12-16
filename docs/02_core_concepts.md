# Core concepts

This page defines the words that every other page uses. The first section has no code: for each concept, what it is, what it is responsible for, and how it connects to the others. The numbered sections after it give the details and a few lines of code; the [lessons](../notebooks/README.md#lessons) run the same code end to end. The [glossary](04_glossary.md) has the other terms.

## The concepts

**Subject (model).** The participant of an experiment: a model, or anything else that takes inputs and gives outputs. It is responsible for saying what it can take and give (its channels) and for answering the inputs of a session. A benchmark runs a subject through sessions; it never calls anything else on it. `BrainScoreModel` is a subject built from parts; a class of your own is a subject when it subclasses `Subject`.

**Stimulus.** One thing that is shown or played to a subject: a picture, a clip, a sentence, a sound. A stimulus set is a table with one row for each stimulus. Its `stimulus_id` names the stimulus everywhere: in the model's response and in the measured data. The name of the column that holds the stimulus (`image_path`, `sentence`, `audio_path`) says what kind of input it is.

**Region.** A brain area that a benchmark names, such as `IT` or `V4`. A benchmark asks for the activity of a region as the output channel `neural:<region>`. A model says which of its layers stands for each region (its `region_layer_map`). That map is a hypothesis; a benchmark tests it.

**Data (assembly, unit).** What people or animals gave in the experiment: recorded activity or answers. An assembly is a labeled array: one axis for the stimuli shown (`presentation`, labeled by `stimulus_id`) and, for activity, one axis for the units (`neuroid`). A unit is one recorded thing: a neuron, an electrode site, a voxel, a parcel. A model's response is an assembly of the same form, with its own units. A data plugin loads the data; a benchmark compares with it.

**Metric.** The calculation that compares the model's response with the data and gives one number. For example, a regression metric predicts each measured unit from the model's units on some stimuli and correlates the prediction with the data on other stimuli. A benchmark chooses its metric.

**Ceiling.** How well the data can be predicted at all, estimated from the data (for example from the agreement of two halves of the trials). A benchmark measures it, or states that it has none (`not_estimated`). The score is made from the raw value and the ceiling; the formula depends on the benchmark. For a correlation r and a ceiling that is a reliability, the score is `sign(r) * r ** 2 / reliability`, because r squared and a reliability are both shares of variance; for an accuracy against people, it is `raw / ceiling` ([the formulas](reference/scores.md#how-the-number-is-made-from-raw-and-ceiling)).

**Score.** The result of one model on one benchmark. It holds the raw metric value, the ceiling, and, on a benchmark of this package, whether the number is made from the ceiling (`normalized`). [Score a model](guides/score_a_model.md#what-the-number-means) says how to read it.

**Benchmark.** A fixed test: stimuli, the outputs that it asks for, data and a metric. It is responsible for running the subject through sessions, for the comparison and for the score. It names what it shows and what it asks for, so that a pair that does not fit is known before any compute.

**Session.** One run of an experiment with one subject. There is one kind of session. Its inputs arrive in one of three ways: a whole table at once, one row at a time, or from an environment in which each action of the subject changes the next input. The benchmark builds the session; the subject reads the inputs and sends its responses back; then the benchmark collects the responses. A session gives a subject only the channels that the subject declares.

**Channel.** The name of one kind of input or output, such as `vision:image`, `text`, `neural:IT` or `behavior:choice`. A subject declares the channels it can take and give; a benchmark names the channels it shows and asks for. Names match exactly.

**Part and capability.** A part is what you give `BrainScoreModel`: a wrapper, a `reply`, a `policy`, an `intervention`; each part adds its channels. A capability is the code in a model that runs one kind of session (record a region, answer a task, act in a loop, take an intervention). It calls the parts that you gave. `BrainScoreModel` has one built-in capability for each of these four kinds, so an author gives parts and rarely writes a capability. A capability is not a check and not a kind of plugin: it has no registry and no identifier. You give one of your own to one model with `BrainScoreModel(..., capabilities=[...])`.

**N/A (not applicable).** The answer for a pair that does not fit: the benchmark asks for an output that the subject does not declare, or shows no input that the subject takes. It is decided from the declarations, before any compute. It is not a zero score: the number is NaN, and the reason says what is missing.

## 1. Subject

A subject subclasses `Subject` and provides:

| Member | Meaning |
| --- | --- |
| `identifier` | A unique name. |
| `in_channels` | The input channels it can read. |
| `out_channels` | The output channels it can produce. |
| `participate(session)` | The one evaluation method: read inputs, send responses, return when inputs run out. |
| `reset()` | Optional. Clears run state (history, active interventions) between independent runs. |
| `traits` | Optional. Properties a benchmark may require, such as `memory:trial_history`, `choice:any_labels` or `choice:imagenet_labels`. |

```python
from brainscore_core import Subject
from brainscore_core.streaming import StreamEvent

class WordLengthReader(Subject):
    identifier = 'word-length-reader'
    in_channels = {'text'}
    out_channels = {'behavior:rt'}

    def participate(self, session):
        while (event := session.next_input()) is not None:
            # Reading time: 200 ms plus 30 ms per letter
            session.respond(StreamEvent(
                'behavior:rt', 200 + 30 * len(event.payload),
                t_ms=event.t_ms, meta={**event.meta, 'units': 'ms'}))
```

## 2. Channel

Channel names are written `family` or `family:address`. The intervention channels `lesion`, `stimulation` and `pharmacological` take no address: the target (a layer, units) is in the `StateChange` payload, so a benchmark can choose it while it runs.

| Inputs | Outputs |
| --- | --- |
| `vision:image` (pictures), `vision:video` (clips), `text`, `audio`, `observation` (environment state), `instruction`, `lesion`, `stimulation`, `pharmacological` | `behavior` (choices, ratings), `neural:<region>` (activity standing in for a brain region, such as `neural:IT`), `motor` (actions), `perturbation` |

Channel names come from a shared catalog: `vision:image` does not stand for `vision` or for `vision:video`. You can register new families (see [Extend UMI](guides/extend.md)).

## 3. Event

A **`StreamEvent`** is one item on a channel: `channel`, `payload` (the data), `t_ms` (the physical time in milliseconds, or `None` when the event has no single time, such as one answer for a whole table or a response in a session with no input event) and optional `meta`.

```python
StreamEvent(channel='text', payload='elephant', t_ms=0)
```

## 4. Session

There is one session class, `Session`. You build it from a **source** of inputs, the outputs you request and the task. A source is a list or generator of events, or an environment. A session has two methods: `next_input()` returns the next input event or `None` when there are no more, and `respond(event)` accepts a response. `collect()` returns the responses afterwards. A subject gets only the channels it declares: the `Subject` base class narrows the session to `in_channels` before the `participate` body runs, and it refuses a second session on the same subject while one runs. A hand-written subject does neither itself.

`participate` must run the whole session before it returns (no `yield`, no `async def`). Call it as `subject.participate(session)`: `type(subject).participate(subject, session)` skips both duties of the base.

```python
from brainscore_core.streaming import Session

# Two words on 'text', 500 ms apart
session = Session([StreamEvent('text', w, t_ms=i * 500)
                   for i, w in enumerate(['cat', 'elephant'])])
WordLengthReader().participate(session)
session.collect()
```

**Sessions do not have to stream.** One event can carry a whole batch, and `stimulus_session(stimuli, outputs, task)` (from `brainscore_core.streaming_helpers`) delivers a full stimulus table. Pass `streaming=True` to deliver one row at a time. Streaming one input at a time, time windows and real-time pacing are options. Windows and pacing are generators that you give to `Session` as its source.

| Source | Use it when |
| --- | --- |
| A list or generator of events | Inputs are fixed in advance (most benchmarks). |
| `EnvironmentSource` | Each action changes the next input (games, simulators, robots). `run_environment` builds it for you. |

Two builders make a session: `stimulus_session(stimuli, outputs, task)` and `environment_session(environment, outputs, task)`. A behavior session is `stimulus_session(stimuli, ['behavior'], task)`: it sends the stimulus rows as events, and the instruction and the fitting stimuli stay on the task. `Session(source, outputs, task)` takes any other input. The four functions `neural_response`, `behavioral_response`, `apply_state_change` and `run_environment` build a session, run it and return the result.

**Row.** A step of a closed-loop task is a row: a mapping of channel to payload, such as `{'observation': ..., 'reward': 0.0}`. A policy receives a row and returns a mapping of output channel to payload, such as `{'motor': action}`.

**Control events.** A session also sends three events on the `control` channel. `begin` opens an episode. `respond` asks the subject to answer now. `end` closes the episode and says why: `terminal`, `truncated` or `failure`. A subject receives them only if it lists `control` among the channels it declares. A subject that does not declare `control` never sees them. A subject with the trait `memory:trial_history` must declare it, or the check before the run refuses it. A benchmark does not list `control` among its inputs.

**Trial memory.** A task says how long a subject keeps its trials, with `TaskContext(trial_memory=...)`. With `none` (the default), each trial is its own episode, so the subject keeps nothing from earlier trials. With `history`, all trials are one episode, so the subject keeps what it took in and answered on earlier trials (a conversation is one example). A subject that keeps this history declares the trait `memory:trial_history` (for `BrainScoreModel`, `memory='trial_history'`), and `history` needs it. `begin` clears the history; it keeps lesions and the task setup.

## 5. Benchmark, metric and score

A benchmark is called with the subject and returns a `Score`.

```python
import numpy as np
from brainscore_core import Benchmark, Score
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


class ToyReadingTimes(Benchmark):
    identifier = 'toy-reading-times'
    version = 1
    requested_output_channels = {'behavior:rt'}
    words = ['cat', 'elephant', 'dog', 'hippopotamus']
    # the inputs: `sentence` goes on `text`
    stimulus_set = StimulusSet({'stimulus_id': words, 'sentence': words})
    stimulus_set.identifier = 'toy-reading-words'
    measured_ms = [310, 390, 330, 520]   # made-up reading times, one per word

    def __call__(self, subject):
        # show the words, request reading times
        session = stimulus_session(self.stimulus_set, ['behavior:rt'])
        subject.participate(session)
        # one stored row per word
        predicted = session.collect('behavior:rt').values.ravel()
        # the metric
        return Score(np.corrcoef(predicted, self.measured_ms)[0, 1])
```

## 6. Compatibility

Before a benchmark runs, Brain-Score compares declarations only:

- every requested output channel must be in the subject's `out_channels`;
- at least one provided input channel must be in the subject's `in_channels`;
- every input the subject requires must be provided;
- for every requested output listed in the subject's `output_inputs`, the subject must take in at least one of its listed inputs.

`output_inputs` maps an output channel to the input channels it can be answered from. A vision-language model lists `vision:image` for its vision regions and `text` for its language region (and `vision:image` there too when its pictures reach that region, as in Qwen-VL), so a benchmark that sends only text and asks for a vision region is N/A. An output that is not listed can be answered from any input the subject takes; nothing is listed by default. Every listed output must be in `out_channels`, and every listed input in `in_channels`.

`BrainScoreModel` fills `output_inputs` for each `neural:<region>` from the extractors that can record it ([Wrap your model](guides/wrap_your_model.md) says when a region must name its extractor).

A pair that fails is N/A: `brainscore.score` returns a score with the value NaN, `attrs['status'] == 'N/A'`, the `reason` and the `missing_channels`. A pair that passes this check and is then refused when a session or the benchmark run starts raises `ExecutionNotFeasibleError`, an error with no result ([Score a model](guides/score_a_model.md) lists the cases). A subject that reads only some of the provided inputs still runs; the other inputs never reach it.

A subject declares what it can take and give; a benchmark, a protocol and a tool declare what they need. A session requests its `outputs`:

| Role | Inputs | Outputs |
| --- | --- | --- |
| Subject (model) | `in_channels` (plus `required_channels`) | `out_channels` (plus `output_inputs`) |
| Benchmark | `required_input_channels`, or read from its `stimulus_set` and `task` | `requested_output_channels` |
| `SessionProtocol`, `Tool` | `required_input_channels` | `requested_output_channels` |

**Traits.** A benchmark can list traits that a subject must declare (`required_traits`), such as the choice traits `choice:any_labels` and `choice:imagenet_labels`. A subject without them is N/A there before any compute. A behavior benchmark can have an `_answer` variant (the subject answers the task itself) and a `_readout` variant (the benchmark fits its own readout on the region it names); [Answers](reference/answers.md#which-part-answers) explains both.

**Pictures and clips.** A subject says which visual forms it takes natively: `vision:image` (pictures) and `vision:video` (video). A benchmark shows each subject the stimulus in the form people saw it when the subject has that form, and adapts it only when it doesn't (for example, frames from each clip for a picture-only model), recording the adaptation on the score as `attrs['input_adaptation']`.

```python
import brainscore

# checks compatibility, then runs
score = brainscore.score(WordLengthReader(), ToyReadingTimes())
print(round(float(score), 2))   # 0.97
```

## 7. BrainScoreModel and its parts

Writing `participate` by hand works for anything. For neural networks, `BrainScoreModel` is a ready-made subject assembled from parts. Each part you supply adds channels.

| Part | What it does | Adds |
| --- | --- | --- |
| `extractor={'vision': ..., 'text': ...}` | Prepares inputs, runs the network, returns the activity of requested layers. One per input type. | input channels |
| `region_layer_map={'IT': 'layer4'}` | Says which layer stands in for which brain region. | `neural:<region>` outputs |
| `behavioral_readout_layer` | Fits a classifier on one layer. It gives probabilities; its choice is the most probable option, a conversion the registration names with `behavior_map={'behavior:choice': ('readout', 'argmax')}`. | `behavior`, `behavior:probabilities`, `behavior:rating`, `behavior:rt`, and `behavior:choice` when the registration names it |
| `answer` | Your function that words a prompt for one stimulus and returns the generated text; `BrainScoreModel` parses it. Answers a plain choice. | `behavior`, `behavior:choice` |
| `reply` | Your function that returns the model's raw reply to one trial's prompt; the task parses it. | `behavior:choice`, `behavior:rating`, `behavior:text` |
| `likelihood` | Your function that scores each option as the reply, without generating. It gives each option's log probability; the probabilities and the choice are conversions the registration names, for example `behavior_map={'behavior:probabilities': ('likelihood', 'softmax')}`. | `behavior:log_probabilities`; `behavior:probabilities` (with `behavior:rt`) and `behavior:choice` when the registration names them |
| `policy` | Your function that maps an environment observation to an action. | `observation` in, `motor` out |
| `intervention` | A mapping of channel to your function, for example `{'lesion': part}`; the function applies an intervention and returns how to undo it. Send changes with `apply_state_change` or the `Intervene` tool. | `lesion`, `stimulation`, `pharmacological` in; `perturbation` out |

**`behavior_map`.** It states which part owns an answer format that a part only derives, or that two parts give. A statement names a part and a conversion, such as `('readout', 'argmax')` or `('likelihood', 'softmax_argmax')`, or a method that an `answer` part states in place of generation: `similarity` (the answer is the option most similar to the input, as zero-shot CLIP does) or `classifier` (the answer is read from the network's own ImageNet classes, as `build_imagenet_answer` gives). The owner of `behavior:choice` decides the choice traits (section 6). A registration with `build_imagenet_answer` states `behavior_map={'behavior:choice': 'classifier'}`.

`net` is your network and `preprocess` turns image files into its input batch. Here a
two-layer network stands in, and no image is loaded:

```python
from collections import OrderedDict

import torch
from brainscore import BrainScoreModel
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

# Two named layers (channels in, channels out, kernel size)
net = torch.nn.Sequential(OrderedDict(layer3=torch.nn.Conv2d(3, 8, 3),
                                      layer4=torch.nn.Conv2d(8, 8, 3)))


def preprocess(paths):
    raise NotImplementedError('load the images as the batch net expects')


model = BrainScoreModel(
    identifier='my-cnn',
    model=net,
    extractor={'vision': PytorchWrapper(identifier='my-cnn', model=net,
                                        preprocessing=preprocess)},
    region_layer_map={'V4': 'layer3', 'IT': 'layer4'},
)
print(sorted(model.out_channels))   # ['neural:IT', 'neural:V4']
```

## 8. Session, protocol, experiment, benchmark

| Term | Scope | Produces |
| --- | --- | --- |
| **Session** | One exchange of inputs and responses with one subject. | Responses. |
| **Protocol** | The procedure: which sessions to run, under which **conditions** (such as baseline and silenced) and how many **repetitions** (independent sessions, each between two resets). A session holds the **trials**: stimuli and responses. | A set of sessions. |
| **Experiment** | A protocol plus a subject plus **tools** (recorders, interventions) plus an output folder. | A saved record. |
| **Benchmark** | A fixed experiment with a metric and measured data. | A score. |

See [Experiments](guides/experiments.md) and [Lesson 10](../notebooks/lessons/10_run_an_experiment.ipynb). The [class map](03_class_map.md) shows which class to use for each concept and which method to call.


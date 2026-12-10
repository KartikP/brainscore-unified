# Core concepts

These are the eight ideas the rest of UMI is built from, in the order they depend on each other. Each section gives a definition, the reason it exists, and a few lines of code. The [lessons](../notebooks/README.md#lessons) run the same code end to end.

## 1. Subject

A **subject** is the participant in an experiment. It is any Python object that subclasses `Subject` and provides:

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
            session.respond(StreamEvent('behavior:rt', 200 + 30 * len(event.payload),
                                        t_ms=event.t_ms, meta={**event.meta, 'units': 'ms'}))
```

The experiment only sees this interface, so a CNN, a language model, a robot policy and a remote API are all handled the same way.

## 2. Channel

A **channel** names one kind of information flowing into or out of a subject. Names are written `family` or `family:address`. The intervention channels `lesion`, `stimulation` and `pharmacological` take no address: the target (a layer, units) is in the `StateChange` payload, so a benchmark can choose it while it runs.

| Inputs | Outputs |
| --- | --- |
| `vision:image` (pictures), `vision:video` (clips), `text`, `audio`, `observation` (environment state), `instruction`, `lesion`, `stimulation`, `pharmacological` | `behavior` (choices, ratings), `neural:<region>` (activity standing in for a brain region, such as `neural:IT`), `motor` (actions), `perturbation` |

Channel names come from a shared catalog, and they match by exact name: `vision:image` does not stand for `vision` or for `vision:video`. You can register new families (see [Extend UMI](guides/extend.md)).

## 3. Event

A **`StreamEvent`** is one item on a channel: `channel`, `payload` (the data), `t_ms` (the physical time in milliseconds, or `None` when the event has no single time, such as one answer for a whole table or a response in a session with no input event) and optional `meta`.

```python
StreamEvent(channel='text', payload='elephant', t_ms=0)
```

## 4. Session

A **session** is one run of an experiment with one subject. There is one session class, `Session`. You build it from a **source** of inputs, the outputs you request and the task. A source is a list or generator of events, or an environment. A session has two methods: `next_input()` returns the next input event or `None` when there are no more, and `respond(event)` accepts a response. `collect()` returns the responses afterwards. A subject gets only the channels it declares: the `Subject` base class narrows the session to `in_channels` before the `participate` body runs, and it refuses a second session on the same subject while one runs. A hand-written subject does neither itself.

The base adds both duties when `subject.participate` is read, around whatever method Python's normal lookup finds: the class body, a parent, a mixin, or a method assigned later. The method must run the whole session before it returns (no `yield`, no `async def`), and a `participate` that cannot be called is refused at the compatibility check. Limit: `type(subject).participate(subject, session)` and a subclass that overrides `__getattribute__` without calling the base skip both duties; do not call a subject that way. A subject written for an earlier version that imports `one_session_at_a_time` from `brainscore_core.streaming_helpers` fails at the import: delete the import and its `with` block; the base does that work now.

```python
from brainscore_core.streaming import Session

# Two words on 'text', 500 ms apart
session = Session([StreamEvent('text', w, t_ms=i * 500) for i, w in enumerate(['cat', 'elephant'])])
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

**Control events.** A session also sends three events on the `control` channel. `begin` opens an episode. `respond` asks the subject to answer now. `end` closes the episode and says why: `terminal`, `truncated` or `failure`. A subject receives them only if it lists `control` among the channels it declares. A subject that does not declare `control` never sees them. A subject with the trait `memory:trial_history` must declare it, or pre-flight rejects it. A benchmark does not list `control` among its inputs.

**Trial memory.** A task says how long a subject keeps its trials, with `TaskContext(trial_memory=...)`. With `none` (the default), each trial is its own episode, so the subject keeps nothing from earlier trials. With `history`, all trials are one episode, so the subject keeps what it took in and answered on earlier trials (a conversation is one example). A subject that keeps this history declares the trait `memory:trial_history` (for `BrainScoreModel`, `memory='trial_history'`), and `history` needs it. `begin` clears the history; it keeps lesions and the task setup.

## 5. Benchmark, metric and score

A **benchmark** is a fixed test: it presents stimuli, requests outputs, and compares them with measured data using a **metric**, returning a **`Score`**. A benchmark is called with the subject.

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
    stimulus_set = StimulusSet({'stimulus_id': words, 'sentence': words})   # the inputs: `sentence` goes on `text`
    stimulus_set.identifier = 'toy-reading-words'
    measured_ms = [310, 390, 330, 520]       # made-up reading times, one per word

    def __call__(self, subject):
        session = stimulus_session(self.stimulus_set, ['behavior:rt'])   # show the words, request reading times
        subject.participate(session)
        predicted = session.collect('behavior:rt').values.ravel()   # one stored row per word
        return Score(np.corrcoef(predicted, self.measured_ms)[0, 1])   # the metric
```

The benchmark keeps its stimuli as a table (`stimulus_set`, and a behavioral task as `task`); pre-flight reads its input channels from the table's columns.

A **raw** score is the metric value itself. A **ceiled** score divides by the benchmark's estimate of how well the data can be predicted at all, and can exceed 1. Report which one you use.

## 6. Compatibility

Before a benchmark runs, Brain-Score compares declarations only:

- every requested output channel must be in the subject's `out_channels`;
- at least one provided input channel must be in the subject's `in_channels`;
- every input the subject requires must be provided;
- for every requested output listed in the subject's `output_inputs`, the subject must take in at least one of its listed inputs.

`output_inputs` maps an output channel to the input channels it can be answered from. A vision-language model lists `vision:image` for its vision regions and `text` for its language region (and `vision:image` there too when its pictures reach that region, as in Qwen-VL), so a benchmark that sends only text and asks for a vision region is N/A. An output that is not listed can be answered from any input the subject takes; nothing is listed by default. Every listed output must be in `out_channels`, and every listed input in `in_channels`.

`BrainScoreModel` fills `output_inputs` for each `neural:<region>` from the extractors that can record it. With several extractor objects, a region that names none is recorded from the input family whose extractors have its layer (pictures and clips are one family). A region names its extractor (`LayerSelector(name=..., modality=...)`) only when its layer name is found in extractors of two input families (CLIP's image and text parts both have `encoder.layers.10`); an extractor that cannot list its layers counts as having every layer, so it can cause that. The constructor refuses such a region without a name. A tuple names the recording extractor first and then the other inputs that reach the layer during an answer (`modality=('text', 'vision')`); `output_inputs` lists them all. Two extractors of one family with the same layers (Qwen3.6's image and video wrappers) need no name, and neither does a model with one extractor object.

A pair that fails is **not applicable** (N/A). It is not run and never scored as zero: `brainscore.score` returns a score with the value NaN, `attrs['status'] == 'N/A'`, the `reason` and the `missing_channels`. N/A is decided from the declarations, before any compute. A pair that passes this check and is then refused when a session or the benchmark run starts (for example a `BrainScoreModel` with no one part that answers the requested outputs together, or with no part for the benchmark's task) raises `ExecutionNotFeasibleError`, an error with no result: the declarations do not yet express that limit. On an old benchmark, a refusal before any input reached the subject is N/A, with the refusal as the reason; a refusal after an input is an error. It is a separate class from `CompatibilityError`, which only the declaration check raises. A malformed declaration (`ValueError`) is an error too. A subject that reads only some of the provided inputs still runs; the other inputs never reach it.

A subject declares what it can take and give; a benchmark, a protocol and a tool declare what they need. A session requests its `outputs`:

| Role | Inputs | Outputs |
| --- | --- | --- |
| Subject (model) | `in_channels` (plus `required_channels`) | `out_channels` (plus `output_inputs`) |
| Benchmark | `required_input_channels`, or read from its `stimulus_set` and `task` | `requested_output_channels` |
| `SessionProtocol`, `Tool` | `required_input_channels` | `requested_output_channels` |

**Choice traits.** A benchmark can list traits that a subject must declare (`required_traits`). Two traits are about a choice. `choice:any_labels`: the subject answers a choice among labels that the task names, with no fitting stimuli. `choice:imagenet_labels`: it answers a choice among ImageNet labels. A `BrainScoreModel` declares them from the owner of its `behavior:choice` (section 7): `answer` or `reply` (generation), a stated `likelihood` and `similarity` give both; `classifier` gives `choice:imagenet_labels` only; a readout gives neither, because it needs fitting stimuli. A benchmark whose labels are its own choice lists `choice:any_labels`, so an ImageNet classifier or a readout-only model is N/A there before any compute.

**The `_answer` and `_readout` variants.** A behavior benchmark can be registered in two variants. In the `_answer` variant the subject answers the task itself: the benchmark requests `behavior:choice` and lists `choice:any_labels`. In the `_readout` variant the benchmark requests the region it names (for example `neural:IT`), fits its own readout on the recorded layer and scores the readout's choices; every subject that names a layer for that region takes part, and no trait is needed. `Yeatman2021-lexical_decision_answer-image` and `Yeatman2021-lexical_decision_readout-image` are one pair.

**Pictures and clips.** A subject says which visual forms it takes natively: `vision:image` (pictures) and `vision:video` (video). A benchmark shows each subject the stimulus in the form people saw it when the subject has that form, and adapts it only when it doesn't (for example, frames from each clip for a picture-only model), recording the adaptation on the score as `attrs['input_adaptation']`.

```python
import brainscore

score = brainscore.score(WordLengthReader(), ToyReadingTimes())   # checks compatibility, then runs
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
| `intervention` | Your function that applies an intervention and returns how to undo it. Send changes with `apply_state_change` or the `Intervene` tool. | `lesion`, `stimulation`, `pharmacological` in; `perturbation` out |

**`behavior_map`.** It states which part owns an answer format that a part only derives, or that two parts give. A statement names a part and a conversion, such as `('readout', 'argmax')` or `('likelihood', 'softmax_argmax')`, or a method that an `answer` part states in place of generation: `similarity` (the answer is the option most similar to the input, as zero-shot CLIP does) or `classifier` (the answer is read from the network's own ImageNet classes, as `build_imagenet_answer` gives). The owner of `behavior:choice` decides the choice traits (section 6). A registration with `build_imagenet_answer` states `behavior_map={'behavior:choice': 'classifier'}`.

`net` is your network and `preprocess` turns image files into its input batch. Here a
two-layer network stands in, and no image is loaded:

```python
from collections import OrderedDict

import torch
from brainscore import BrainScoreModel
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper

# Two named layers (channels in, channels out, kernel size)
net = torch.nn.Sequential(OrderedDict(layer3=torch.nn.Conv2d(3, 8, 3), layer4=torch.nn.Conv2d(8, 8, 3)))


def preprocess(paths):
    raise NotImplementedError('load the images at paths as the batch net expects')


model = BrainScoreModel(
    identifier='my-cnn',
    model=net,
    extractor={'vision': PytorchWrapper(identifier='my-cnn', model=net, preprocessing=preprocess)},
    region_layer_map={'V4': 'layer3', 'IT': 'layer4'},
)
print(sorted(model.out_channels))   # ['neural:IT', 'neural:V4']
```

A `region_layer_map` is a hypothesis about correspondence. Only a benchmark's comparison with measured data can support it.

## 8. Session, protocol, experiment, benchmark

These four are easy to confuse:

| Term | Scope | Produces |
| --- | --- | --- |
| **Session** | One exchange of inputs and responses with one subject. | Responses. |
| **Protocol** | The procedure: which sessions to run, under which **conditions** (such as baseline and silenced) and how many **repetitions** (independent sessions, each between two resets). A session holds the **trials**: stimuli and responses. | A set of sessions. |
| **Experiment** | A protocol plus a subject plus **tools** (recorders, interventions) plus an output folder. | A saved record. |
| **Benchmark** | A fixed experiment with a metric and measured data. | A score. |

See [Experiments](guides/experiments.md) and [Lesson 10](../notebooks/lessons/10_run_an_experiment.ipynb).

## Next

The [class map](03_class_map.md) shows how these concepts correspond to classes and which method to call.

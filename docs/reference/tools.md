# Tools

A tool observes or changes an experiment. This page lists the tools of an experiment, says which ones change the model, and shows the four interpretability tools. [Extend UMI](../guides/extend.md#a-new-tool) shows how to write one.

## Tools of an experiment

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

Each tool also loads by its tool identifier, in the order of the table: `load_tool('record-neural', regions=[...])`, `'record-behavior'`, `'intervene'`, `'record-io'`, `'record-activity'`, `'ablate'`, `'scale-activity'`, `'patch-activity'`. [Which tool changes the model](#which-tool-changes-the-model) says which tools change the subject and which change layers outside it.

A tool watches a run in two places only: the session (`on_event`, `RecordInputsOutputs`,
and `observed(session, sink)` from `brainscore.instrumentation` outside an experiment) for
inputs and outputs, and `TorchInstrumentation` (`RecordActivity`) for layers. No experiment
tool wraps a method of the subject. `Witness` (`brainscore.witness`), an observer used
outside experiments, is the exception: inside its `with` block it replaces the subject's
`participate` with one that watches the session, and it restores the method at the end.

Targets are layer paths or `Selection` objects, the same ones used in [Perturb and select units](../guides/perturb_and_select_units.md).

The functions that help to build a model are no tools of an experiment: `inspect_model`, `auto_register`, `sweep_model` and `build_causal_lm_subject` are in [Wrap your model](../guides/wrap_your_model.md#let-a-tool-propose-the-wrapper-and-the-layers).

## Which tool changes the model

| Tool identifier | How it changes the model |
| --- | --- |
| `ablate`, `scale-activity`, `patch-activity` (also `leace`, `contrastive-steering`) | Put hooks on layer outputs through the experiment's `TorchInstrumentation`, outside the subject. They work on each network that the instrumentation reaches: the layers of a subject, or a network that is not a subject. |
| `intervene` | Sends one `StateChange` (lesion, stimulation or pharmacological) with `apply_state_change` to the subject's own `intervention` part, and undoes it at the end of each matching repetition. The subject must declare that channel (`BrainScoreModel(intervention={'lesion': part})`); other subjects are refused before the run. |
| `record-io`, `record-activity`, `record-neural`, `record-behavior`, `record-reasoning`, `record-percept`, `linear-probe` | Change nothing; they record. |

Load each with `load_tool('<tool identifier>', **configuration)`; `list_tools()` lists them all, in a table of `identifier` and `source`. [Two ways to change activity](#two-ways-to-change-activity) compares the two ways in more detail.

### Two ways to change activity

`Intervene` sends a `StateChange` to the subject's `intervention` part. The `Ablate`, `ScaleActivity` and `PatchActivity` tools put hooks on a network through `TorchInstrumentation`, outside the subject: on a model that is not a subject (an OpenPI policy server), or on the network inside a subject when no `StateChange` says the change (patching activity from another input has no `StateChange` form). Use `Intervene` for a subject whenever a `StateChange` says the change. The two ways differ in who owns each consequence:

| | `Intervene` on a subject | A network tool on a network inside a subject |
| --- | --- | --- |
| Undo | the subject, by the handle, at the end of the repetition; `reset()` of the subject also undoes it | the tool, when its repetition ends, also after an error; `reset()` of the subject does not undo it |
| Readout | fits again after each apply and undo; `readout_fit='intact'` fits with the change switched off | not told; the experiment resets the subject at each repetition, so the readout fits on the changed network; `readout_fit='intact'` with a network tool is refused before any compute |
| Stored activations | not read or stored while the change is active | the key holds the network's forward hooks, so a hooked pass gets its own entry; `PatchActivity` refuses a pass served from storage |
| Record of the change | the subject answers on `perturbation`; `Intervene` adds an `intervention` event with the handle | the tool adds `intervention_start` and `intervention_end` events with its description; `PatchActivity` also saves its reference |

### The readout during a change

A readout is fitted on the network as it is during the run (`readout_fit='current'`,
the default). `TaskContext(..., readout_fit='intact')` fits it with every change switched
off and tests the changed network, as an animal trained before a lesion is tested after it.
Each change stays in place during the fit, so the order of the hooks on the network does
not change. Only a change made by `build_pytorch_intervention` can be switched off; with
another intervention part active, the fit stops with `ExecutionNotFeasibleError`. A change made by a network
tool (`Ablate`, `ScaleActivity`, `PatchActivity`) is not the subject's and cannot be switched
off: the experiment refuses a network tool with `readout_fit='intact'` before any compute
(`ExecutionNotFeasibleError`). Send the change with `Intervene`, or use `readout_fit='current'`.
Only `intervene` can be switched off for that fit: the experiment refuses a tool of the first row of [Which tool changes the model](#which-tool-changes-the-model) with that fit before any compute.

## Interpretability tools

Four tools read or change the activity of a model during a run. Each works inside an `Experiment` or around
sessions that you run yourself (`attach_tools`). None changes the `Subject` contract or the code and formula of a
benchmark; a tool that changes activity can change the score.
In a run record, `.identifier` is the tool identifier (the first argument of `load_tool`) and identifies the tool;
`.name` (the `name=` argument) is the label of this instance, so one tool can run two times with two labels.

| Tool | What it does | Load with |
| --- | --- | --- |
| [Linear probe](#fit-and-attach-a-linear-probe) | Measures which labels can be decoded from activity | `load_tool("linear-probe", ...)` |
| [LEACE](#fit-and-apply-leace-concept-erasure) | Removes linearly accessible information about labels | `load_tool("leace", ...)` |
| [Contrastive steering](#fit-and-apply-contrastive-steering) | Adds a scaled mean-difference direction to activity | `load_tool("contrastive-steering", ...)` |
| [Attribution and activation patching](#find-and-verify-influential-units) | Estimates which units affect an answer, then patches them to measure the effect | `TorchInstrumentation.attribute`, `PatchActivity` |

## Fit and attach a linear probe

A linear probe measures which labels can be decoded from activity. It does not
change the model, and high accuracy alone does not establish that the model uses
the decoded information. Select discovery and evaluation examples separately.

It uses the existing experiment instrumentation,
layer selections, assemblies, records, and cleanup. It adds no subject methods
or channels and does not change the existing behavioral readout.

[Lesson 12](../../notebooks/lessons/12_read_and_change_information.ipynb) fits a probe on SqueezeNet activity, tests it on held-out
images against a probe fitted on shuffled labels, and uses it as a fixed reader
for LEACE and steering. It runs on a CPU with the bundled weights and images.

### Stand-ins for the examples

The examples on this page run in order, with these stand-ins: a network whose layer `language` has 8 units, a subject
that answers from it, eight images and a protocol, and the activity of the 8 units with a label for each example.
With a real model, record the activity (`RecordActivity`, or a session that requests a region) and use your own labels.

```python
import os
import tempfile
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from PIL import Image
from brainscore import BrainScoreModel
from brainscore.experiments import SessionProtocol
from brainscore_core import TaskContext
from brainscore_core.responses import Choice
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 8))
        self.head = torch.nn.Linear(8, 2)

    def forward(self, x):
        return self.head(self.language(x))


def preprocess(paths):
    images = [np.asarray(Image.open(path).convert('RGB'), np.float32) / 255 for path in paths]
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)


torch.manual_seed(0)
net = Net().eval()
language_module = net.language
folder = tempfile.mkdtemp()      # 8 small images; remove it with shutil.rmtree(folder) when done
rows = []
for index in range(8):
    path = os.path.join(folder, f'{index}.png')
    Image.fromarray(np.random.RandomState(index).randint(0, 256, (8, 8, 3), dtype=np.uint8)).save(path)
    rows.append({'stimulus_id': f'image{index}', 'image_path': path})
stimuli = StimulusSet(pd.DataFrame(rows))
stimuli.identifier = 'stand-in-images'


def answer(*, stimulus_row, instruction, label_set):
    images = preprocess([stimulus_row['image_path']]).to(next(net.parameters()).device)
    with torch.no_grad():
        return label_set[int(net(images)[0].argmax())]


subject = BrainScoreModel(identifier='stand-in', model=net, region_layer_map={'IT': 'language'},
                          extractor={'vision': PytorchWrapper(identifier='stand-in', model=net,
                                                              preprocessing=preprocess)},
                          answer=answer)
task = TaskContext(instruction='Which one?', response=Choice(['first', 'second']))


@contextmanager
def make_session(repetition):
    yield stimulus_session(stimuli, ['behavior:choice'], task)


protocol = SessionProtocol(identifier='stand-in-protocol', session_factory=make_session,
                           conditions=['intact', 'lesioned'], repetitions=[0],
                           required_input_channels=['vision:image'], requested_output_channels=['behavior:choice'])


def activity(n, seed):
    """n examples of the 8 units of `language`, with the coordinates that the tools need."""
    values = np.random.RandomState(seed).randn(n, 8)
    return NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords={
        'stimulus_id': ('presentation', [f'example{seed}-{i}' for i in range(n)]),
        'unit_index': ('neuroid', np.arange(8)), 'layer': ('neuroid', ['language'] * 8)})


discovery_activity, evaluation_activity = activity(40, 0), activity(20, 1)
discovery_labels = ['truthful', 'untruthful'] * 20
```

### Fit, save, and reload

```python
from brainscore import load_tool

probe = load_tool("linear-probe", target="language", name="truthful")   # a layer name
probe = probe.fit(
    discovery_activity,
    labels=discovery_labels,
    provenance={"checkpoint": "exact model revision", "dataset": "discovery-v1"},
)
probe.save("truthful-probe.json")

loaded = load_tool("linear-probe", artifact="truthful-probe.json", name="truthful")
probabilities = loaded.predict(evaluation_activity)
```

`fit` returns a new fitted tool; the original learner is unchanged. The target is
the name of the layer whose activity the probe reads, not a region. Activity must
have dimensions `(presentation, neuroid)`, a `layer` coordinate equal to the
target, and original integer unit addresses in `unit_index`,
`neuron_number_in_layer`, or `neuroid_num`. MultiIndex coordinates are supported.
An explicit subset `Selection` must match these addresses in order.

The method standardizes discovery features and fits scikit-learn logistic
regression. `classifier_c` is its inverse regularization parameter (default 1).
Evaluation uses the saved scaler, coefficients, intercepts and class order;
it never refits. Labels are nonempty strings and must include at least two classes.
Prediction returns a `BehavioralAssembly` and retains presentation coordinates.

Artifacts are versioned JSON with a checksum, not pickle. They contain the
target and unit coordinates, fitting settings, parameters, scikit-learn version,
fitting-example count and a fingerprint of discovery features, labels and unit
addresses. Supply checkpoint and dataset provenance explicitly. Unit/layout
checks do not establish checkpoint identity; connect the same model revision
when reusing the artifact. Existing files are never overwritten.

### Get the network of a loaded model

```python
import brainscore
from brainscore.experiments import TorchInstrumentation
loaded_subject = brainscore.load_model("<model identifier>")
loaded_net = loaded_subject.model  # the network its author gave as model=
loaded_instrumentation = TorchInstrumentation(loaded_net)
```

Without `model=`, a `BrainScoreModel`'s `AttributeError` says so; another `Subject`'s does not. For one layer of a Brain-Score 2.0 vision model (`brainscore.load_model("legacy/<name>")`), use `loaded_subject.legacy_model.activations_model.get_layer(name)`. This example needs a registered model and its weights; the other examples on this page go on with the stand-ins.

### Use several tools in a protocol

Bind instrumentation to the actual network once, using its named modules or an
explicit mapping from logical population names to modules. This avoids private
model inspection. Reuse that provider for subsequent experiments.

```python
from brainscore.experiments import (
    Ablate, Experiment, RecordInputsOutputs, TorchInstrumentation,
)
from brainscore_core.events import Selection

instrumentation = TorchInstrumentation({"language": language_module})
before = load_tool("linear-probe", artifact="truthful-probe.json",
                   name="truthful_before", when="before")
after = load_tool("linear-probe", artifact="truthful-probe.json",
                  name="truthful_after", when="after")

result = Experiment(
    subject=subject,
    protocol=protocol,
    tools=[
        RecordInputsOutputs(),
        before,
        Ablate([Selection("language", [0])], conditions=["lesioned"]),
        after,
    ],
    instrumentation=instrumentation,
    output_dir="runs/probe-comparison",
).run()

for event in result.record.events():
    if event["kind"] == "probe":
        print(event["source"], event["condition"], event["payload"])
```

The supplied protocol defines its conditions and trial boundaries. List observers
first, then before-intervention tools, interventions, and after-intervention tools.
Within each phase, list order is attachment order. Names must be unique, including
when attaching two instances of the same method. Tools detach in reverse order.
All tools validate before the run creates files or attaches hooks.

Each probe publishes `probe_artifact` and `probe` events. `RecordInputsOutputs`
saves the actual fitted parameters and predictions, not only their hash. The
existing condition, trial, source and event identifiers provide the context for
these measurements. Probes do not accumulate a second in-memory history.

### Attach around an existing procedure

```python
from brainscore.tools import attach_tools
from brainscore_core.streaming_helpers import behavioral_response

with attach_tools(
    subject,
    tools=[RecordInputsOutputs(), after],
    instrumentation=instrumentation,
    output_dir="runs/direct-probe",
):
    responses = behavioral_response(subject, stimuli, task)
```

Here `stimuli` is a `StimulusSet` and `task` a `TaskContext`, as a benchmark gives them. This scope uses the experiment runner's validation, records and cleanup. It
does not own model execution or resets and does not intercept session inputs or
outputs. It records emitted tool measurements and lifecycle events. Use
`SessionProtocol` for recordings that also capture session inputs/outputs and
support input replay. A benchmark can use this scope around its own sessions
without changing its scoring or reset rules.

### Position and backend boundaries

Prediction on supplied assemblies supports leading position dimensions. Hooked
predictions classify each batch/token/spatial position independently; there is
no implicit averaging, last-token selection, or padding mask. Hook records name
unidentified leading axes `position_0`, `position_1`, etc.; these are tensor
indices, not token identities or physical time. For a pooled or masked analysis,
record activity, explicitly transform it, and call `predict` offline.

`Selection.axis` and `expected_shape` retain their existing meanings. A channel
selection on a CNN and a flattened spatial selection are different populations.
The instrumentation provider must support `record`; access to model outputs
alone is insufficient. Fitting requires scikit-learn; applying a fitted probe
uses NumPy/SciPy. Hooks reuse the provider's snapshots and do not modify tensors,
parameters or parameter gradients.

The selected site must execute at least once per attached trial/scope; otherwise
the run fails rather than reporting an unmeasured probe as successful. Cached
responses do not run model hooks. Use an uncached forward path when recording
new probe measurements; this tool does not change global cache settings.

Tests cover binary/multiclass predictions against an independent scikit-learn
reference on held-out examples, artifact integrity, original unit coordinates,
position axes, two probes alongside recording/ablation, and cleanup after
failure or interruption. These checks do not establish that the model uses
decoded information.

## Fit and apply LEACE concept erasure

LEACE learns an affine map for removing linearly accessible information about
specified categorical labels ([Belrose et al. 2023](https://arxiv.org/abs/2306.03819)).
The fit is in numpy. It follows the
[reference concept-erasure implementation](https://github.com/EleutherAI/concept-erasure)
([MIT License](https://github.com/EleutherAI/concept-erasure/blob/main/LICENSE)), and the tests
compare it with saved output of that library.
The tool does not establish that every representation of a concept has been
removed or that a behavioral change is specific to that concept.

Fitting a map, or applying a saved map offline, does not import PyTorch or transformers.

[Lesson 12](../../notebooks/lessons/12_read_and_change_information.ipynb) erases "animal or vehicle" from one SqueezeNet layer,
compares it with an eraser fitted on shuffled labels, and runs a benchmark with
and without the eraser. It is one demonstration on 120 images, not a validation.

```python
from brainscore import load_tool

eraser = load_tool("leace", target="language").fit(
    discovery_activity, discovery_labels,
    provenance={"checkpoint": "exact revision", "dataset": "discovery-v1"},
)
eraser.save("eraser.json")
loaded = load_tool("leace", artifact="eraser.json", name="erase_truthful")
erased_activity = loaded.transform(evaluation_activity)
```

`fit` returns an independent fitted tool. Supply `(presentation, neuroid)`
activity with the target's `layer` coordinate and original integer unit
addresses (`unit_index`, `neuron_number_in_layer`, or `neuroid_num`). Labels
are nonempty strings, with at least two classes; they are one-hot encoded.
Use a target matching the recorded layer address and bind instrumentation to
that address. A functional selection may supply this address without a benchmark
hard-coding model layers.

Fitting uses float64. Defaults match the reference library: `shrinkage=True`,
`constrain_cov_trace=True`, `svd_tol=0.01`, and an affine bias. The first three
can be configured when creating the learner. The LEACE fit never increases the
covariance trace, so `constrain_cov_trace` changes nothing; it stays for agreement
with the reference library. The shrinkage factor is limited to the range 0 to 1; the
reference library does not limit it, so the two differ near an isotropic covariance
(units with equal variance and no correlation). SVD thresholding, covariance
estimation and finite precision affect residual information. Fit settings are
stored in the artifact and cannot be overridden when loading it.

LEACE fitting stores a covariance matrix and uses quadratic memory in the
selected feature count. Choose your recorded population explicitly; the tool
does not silently apply PCA or remove units to fit a memory budget.

### Apply inside an experiment or benchmark

```python
tools = [
    load_tool("record-io"),
    load_tool("record-activity", targets=["language"], name="before", when="before"),
    load_tool("leace", artifact="eraser.json", conditions=["erased"]),
    load_tool("record-activity", targets=["language"], name="after"),
]
```

Pass these to `Experiment` with a protocol declaring `erased`, or use
`attach_tools` around caller-owned sessions. A direct scope uses condition
`default`, so omit filters or use that value. The backend must support
`transform`; currently this is the local `TorchInstrumentation` provider.
The subject contract and existing scoring are unchanged.

The saved map applies at every selected batch/token/spatial position without
pooling or masking. `Selection.axis` and `expected_shape` retain their usual
meanings. Repeated forwards, including generation steps, can reuse the map.
This does not provide a token scheduler. Hooks accept a floating tensor or
the first tensor of a tuple, preserving remaining entries.

Live application uses the activation's device and dtype. Offline application
returns a `NeuroidAssembly` with its coordinates and floating dtype preserved.
NumPy/CPU and low-precision backend results may differ numerically; only baseline
restoration is checked for exact equality. Mixed interventions use explicit list
order. Removing one scope removes only its hooks.

Artifacts use checksummed, versioned JSON and record parameters, fitting labels'
class set, settings, feature addresses, data fingerprint and package versions.
Supply checkpoint/dataset provenance explicitly; coordinate checks do not verify
checkpoint identity. `tool_artifact` and intervention application events preserve
the fitted map and actual shape/dtype/device in the shared record. No raw fitting
examples are embedded. Existing artifacts are not overwritten.

Use real, uncached forwards when measuring interventions. A scope that never
executes its target fails explicitly. Invalid maps and nonfinite results fail
and detach hooks. Check held-out probe behavior and unrelated-task controls;
reference-library parity and fixture checks are not human causal validation.

## Fit and apply contrastive steering

This tool learns `direction = mean(positive) - mean(negative)` on explicitly
supplied discovery activity, then applies `activity + strength * direction`.
Positive and negative strengths add opposite offsets; zero preserves activity.
The direction is a descriptive contrast, not evidence that its labels identify
a unique causal mechanism or that behavior will change monotonically with dose.

The method relates to [Contrastive Activation Addition (Rimsky et al., 2024)](https://aclanthology.org/2024.acl-long.828/).
That work uses paired residual-stream differences and applies them after the
prompt. This tool supplies the mean-difference and addition primitives. It does
not supply prompt construction, pairing, token alignment or a generation-token
scheduler. Balanced paired examples have the same mean difference; unmatched
groups can encode nuisance differences. Design those controls in the protocol.

[Lesson 12](../../notebooks/lessons/12_read_and_change_information.ipynb) steers one SqueezeNet layer at two opposite strengths,
reads the effect with a fixed probe, and shows why a benchmark whose readout is
fitted again on the steered layer does not change.

```python
from brainscore import load_tool

direction = load_tool("contrastive-steering", target="language", strength=0.5).fit(
    discovery_activity, discovery_labels,
    positive="truthful", negative="untruthful", normalize=False,
    provenance={"checkpoint": "exact revision", "dataset": "discovery-v1"},
)
direction.save("direction.json")
steer = load_tool("contrastive-steering", artifact="direction.json", strength=-0.5)
shifted_activity = steer.transform(evaluation_activity)
```

`fit` returns an independent tool and accepts `(presentation, neuroid)` activity
with one nonempty string label per example. Both named groups must occur, and
other labels fail explicitly. Choose any pooling before fitting. Preserve the
target's `layer` coordinate and original integer feature addresses (`unit_index`,
`neuron_number_in_layer`, or `neuroid_num`). Coordinate checks do not verify
checkpoint identity; supply that provenance explicitly.

Fitting uses float64 group means. `normalize=False` preserves their scale;
`normalize=True` gives a unit L2 vector and rejects a zero direction. Raw zero
directions are valid identity additions. Labels, counts, normalization and the
direction are fixed in the saved artifact. No extra fitter is required.

### Compose inside a protocol or benchmark

```python
tools = [
    load_tool("record-io"),
    load_tool("record-activity", targets=["language"], name="before", when="before"),
    load_tool("contrastive-steering", artifact="direction.json", strength=0.5,
              name="positive", conditions=["positive"]),
    load_tool("contrastive-steering", artifact="direction.json", strength=-0.5,
              name="negative", conditions=["negative"]),
    load_tool("record-activity", targets=["language"], name="after"),
]
```

Pass this collection to `Experiment` with the declared conditions, or use
`attach_tools` around caller-owned sessions. Direct scopes have condition
`default`; leave filters unset or use that value. Each instance needs a unique
name. Conditions and trials never implicitly fit a direction.

The backend must declare `transform`, currently local `TorchInstrumentation`.
Bind functional population names explicitly to modules. The same coordinates,
`Selection.axis` and `expected_shape` used for recording select the injection
site. Each selected batch/token/spatial position receives the same vector,
including prompt and padding positions if they pass through that site. Repeated
forwards reuse it. Use uncached execution; a scope without a target forward
fails. Hooks detach on completion, errors or interruption.

Interventions compose in list order. Steering before scaling scales the added
offset; scaling before steering does not. Multiple steering directions add,
subject to floating-point rounding. A later patch can replace a steered value.
Weights and the subject contract stay unchanged.

`strength` must be a finite number. Saving retains its default dose; loading
allows an explicit override without refitting. Each attachment snapshots the
dose, so changing `tool.strength` affects the next scope. For a protocol dose
sweep, use separately named instances with condition filters. The artifact's
effective checksum includes the dose, while fitting provenance stays the same.

Versioned, checksummed JSON stores the direction, target, default dose, fitting
fingerprint, settings and provenance without raw discovery examples or pickle.
Files are never overwritten. Loading and offline application import neither
PyTorch, transformers, sklearn nor a fitting package. Offline results are
`NeuroidAssembly` objects preserving coordinates and floating dtype.

Live application uses the actual activation dtype/device and preserves tensor
shape and tuple tails. Offline calculation uses float64 before casting back;
live low-precision arithmetic can differ. `tool_artifact` events retain the
effective parameters; application events retain actual shape, dtype, device,
package version and signed dose. Nonfinite outputs fail and detach hooks.
Use held-out evaluation, opposite-sign, zero-dose and unrelated-task controls
when testing a scientific hypothesis.

## Find and verify influential units

Use **attribution patching** to estimate which unit replacements affect a model's
answer preference. Then use **activation patching** to measure the replacement's
actual effect. A large activity difference alone does not establish influence.

| Component | Role |
| --- | --- |
| `TorchInstrumentation.attribute` | Compare two inputs and estimate each selected unit's effect using gradients |
| `Selection` | Name the layer and optional unit indices, as for recording and ablation |
| `PatchActivity` | Replace selected outputs with recorded values during an experiment |
| `RecordInputsOutputs` | Save requests, responses, patch references and analysis events |

These operations require a local, differentiable PyTorch forward path. They do
not change `Subject`, the benchmark's metric, or model weights. Existing
OpenPI/JAX and remote providers do not implement these two operations.

### Estimate effects

The examples of this section use a stand-in with the module path of a GPT-2 layer, two token inputs that differ
in the final token (the stand-in has no attention), and an objective that prefers the first of two answer tokens:

```python
class Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc, self.act = torch.nn.Linear(64, 64), torch.nn.GELU()

    def forward(self, x):
        return self.act(self.fc(x))


class StandInGPT2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(10, 64)
        self.transformer = torch.nn.Module()
        self.transformer.h = torch.nn.ModuleList(torch.nn.ModuleDict({'mlp': Mlp()}) for _ in range(6))
        self.logits = torch.nn.Linear(64, 10)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        for block in self.transformer.h:
            x = x + block['mlp'](x)
        return self.logits(x)


model = StandInGPT2()
reference_inputs = {'input_ids': torch.tensor([[1, 2, 3]])}
comparison_inputs = {'input_ids': torch.tensor([[1, 2, 4]])}


def answer_preference(logits):
    """Answer token 5 against answer token 6, after the final token."""
    return logits[0, -1, 5] - logits[0, -1, 6]
```

Prepare two matched inputs: a **reference** and a **comparison**. For example,
change the operation in an arithmetic question while preserving token alignment.
Define one scalar objective, such as the log-probability of answer A minus that
of answer B. Use the same objective and answer candidates for both inputs.

The callbacks below return the model's raw outputs. They are backend analysis
calls, not ordinary detached UMI predictions. `answer_preference` must return a
scalar tensor connected to the comparison forward pass.

```python
from brainscore.experiments import TorchInstrumentation

model.eval()  # Disable training behavior; gradients remain available.
instrumentation = TorchInstrumentation(model)
analysis = instrumentation.attribute(
    ["transformer.h.5.mlp.act"],  # A GPT-2 layer path; use your model's path.
    reference_call=lambda: model(**reference_inputs),
    comparison_call=lambda: model(**comparison_inputs),
    objective=answer_preference,
    location=(0, -1),  # Batch 0, final token; retain its unit axis.
)
unit_scores = analysis["attributions"]["transformer.h.5.mlp.act"]
```

The estimate is `(reference activity − comparison activity) × comparison
gradient`. By default it is divided by the reference-minus-comparison objective
difference. Set `normalize=False` to retain the objective's original units.
Near-zero denominators, mismatched shapes/dtypes and detached objectives fail.
A target that ran but has no gradient connection receives explicit zero scores
and appears in `disconnected_targets`.

`location` indexes every axis except the final unit axis. Omit it to retain all
positions; decide explicitly how to aggregate them before ranking units. The
method does not align tokens, identify reasoning steps or sum effects across
layers. Contributions at different layers overlap and are not additive.

### Verify with exact patches

Freeze unit selection using discovery examples. On independent validation
examples, collect reference activity and patch the same unit IDs into their
matched comparison calls. Select units again only for a new discovery study.

```python
from brainscore.experiments import PatchActivity, RecordInputsOutputs
from brainscore_core.events import Selection

# Put these in Experiment(tools=...) with the same instrumentation provider.
tools = [
    RecordInputsOutputs(),
    PatchActivity(
        [Selection("transformer.h.5.mlp.act", [12, 47])],
        reference=analysis["reference"],
    ),
]
```

The reference includes values, shapes, dtypes, unit IDs and coordinates. Patching
can use a subset of recorded units. It copies outputs rather than overwriting
the caller's tensor, and removes its hooks on success or failure. References
are saved in the run; the plan includes their content hash.

Each patch scope permits **one invocation per target**. Missing or repeated
invocations fail. Use one paired forward per trial, or separate `Experiment`s.
An autoregressive `generate()` loop invokes layers repeatedly and is not a
supported exact-patch scope here. Ordinary `Ablate` and `ScaleActivity` still
support repeated calls, including CogGym evaluation.

For direct verification without an experiment:

```python
with instrumentation.patch(
    [Selection("transformer.h.5.mlp.act", [12, 47])],
    reference=analysis["reference"],
):
    patched_output = model(**comparison_inputs)
```

### Run the trained-model tool check

The [GPT-2 example](../../examples/attribution_patching.py) uses cached weights,
CPU inference, 16 selected units, three matched random selections and a restored
baseline. It saves normal experiment records. It makes no downloads.

```bash
python examples/attribution_patching.py \
  --model-path /path/to/cached/gpt2 \
  --output-dir /path/to/new-run
```

This checks next-token preference on one prompt pair. Selection and evaluation
use that same pair: it is not evidence of a general circuit or held-out success.

### Transfer to CogGym

1. Establish baseline performance on a separate pilot set.
2. Choose paired localizer examples for a specific ability; retain unrelated
   tasks as controls. Keep discovery and evaluation examples separate.
3. Estimate effects, freeze selections, then verify them with exact patches.
4. Run CogGym with the frozen selections through `Ablate` or `ScaleActivity`.
   Keep its evaluator and scoring unchanged; compare matched random selections,
   unrelated tasks, completion rates and restoration.

Use actual answers and answer preferences together. Changed preferences need
not flip the final answer; decreased human-response R² is not automatically
decreased task accuracy. Null results remain valid outcomes.

Method reference: [de Varda et al., attribution patching and causal validation,
Appendices B–C](https://arxiv.org/pdf/2609.04463). This implementation supplies
mechanisms, not a replication of that paper's dataset or full protocol. It uses
two forward calls and a backward calculation; it does not train the model or
accumulate parameter gradients. Callbacks must preserve model state, and no
concurrent use of the model is supported.

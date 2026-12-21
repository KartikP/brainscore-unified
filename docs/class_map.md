# Class map

This page connects the [core concepts](concepts.md) to the classes you write and the methods you call.

## Which method do I call?

| You want to | Call |
| --- | --- |
| Score a model on a benchmark | `brainscore.score(model, benchmark)` with objects or registered names |
| Run your own session on a subject | `subject.participate(session)` |
| Run a study with conditions, repetitions and tools | `Experiment(...).run()` |
| Record a region of a subject on some stimuli | `neural_response(subject, stimuli, ['neural:IT'])` |
| Answer one step of a loop that a simulator owns | `model.process(row)` |

`participate(session)` is the only method the contract requires, and the only one benchmarks and experiments call. Do not write benchmarks against `process(row)`.

## Subjects

```mermaid
classDiagram
    class Subject {
        <<abstract>>
        identifier
        in_channels
        out_channels
        required_channels
        output_inputs
        participate(session)
        reset()
    }
    class BrainScoreModel {
        extractor
        region_layer_map
        answer / policy / intervention
    }
    class VisionModelAdapter
    class LanguageModelAdapter
    class YourSubject
    Subject <|-- YourSubject : write participate yourself
    Subject <|-- BrainScoreModel : assemble from parts
    Subject <|-- VisionModelAdapter : wraps a classic BrainModel
    Subject <|-- LanguageModelAdapter : wraps a classic ArtificialSubject
```

| Class | Choose it when | You provide |
| --- | --- | --- |
| `Subject` | Your system has its own loop: a remote API, a simulator agent, a hand-written rule. | `identifier`, channels, `participate` |
| `BrainScoreModel` | You have a network and want recording, behavior, intervention and closed-loop parts without writing a loop. | The parts below |
| `VisionModelAdapter`, `LanguageModelAdapter` | You have a classic Brain-Score model. `brainscore.load_model` applies these automatically. | Nothing |

## The parts of `BrainScoreModel`

Each part you supply adds channels.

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

**`behavior_map`.** It states which part owns an answer format that a part only derives, or that two parts give. A statement names a part and a conversion, such as `('readout', 'argmax')` or `('likelihood', 'softmax_argmax')`, or a method that an `answer` part states in place of generation: `similarity` (the answer is the option most similar to the input, as zero-shot CLIP does) or `classifier` (the answer is read from the network's own ImageNet classes, as `build_imagenet_answer` gives). The owner of `behavior:choice` decides the choice traits ([Compatibility](concepts.md#6-compatibility)). A registration with `build_imagenet_answer` states `behavior_map={'behavior:choice': 'classifier'}`.

## From an abstract part to a concrete class

Each `BrainScoreModel` part is a slot. Fill it with the class that matches your model.

### `extractor`: one per input type

| Your model's input | Use | Configure with |
| --- | --- | --- |
| Images as (batch, channels, height, width): a CNN, a ViT, a Hugging Face image model (CLIP, BLIP-2) | `PytorchWrapper` | `preprocessing=` function |
| Images in a vision-language model whose encoder takes flattened patches (Qwen-VL) | `VLMVisionWrapper` | `processor=`, `layer_aggregation=` (`mean`, `first`, `sequence`) |
| Video clips (V-JEPA, VideoMAE) | `VideoWrapper`, keyed `'video'` | `preprocessing=`, `post_hook_fn=` |
| Video clips through a vision-language model (Qwen-VL) | `VLMVideoWrapper`, keyed `'video'` next to the image wrapper | the model's own processor |
| Text | `TextWrapper` | `tokenizer=`, `layer_aggregation=` (`last`, `mean`, `sequence`) |
| Audio | `AudioWrapper` | `processor=`, `layer_aggregation=` (`mean`, `sequence`); `audio_loader=` when neither torchaudio nor librosa is installed ([an example](../templates/new_model_audio/model.py)) |
| Something else | Any callable `extractor(stimuli, layers=[...])` returning a `NeuroidAssembly` | |

```python
from brainscore_vision.model_helpers.activations.pytorch import PytorchWrapper
from brainscore.model_helpers.vlm_vision_wrapper import VLMVisionWrapper
from brainscore.model_helpers.video_wrapper import VideoWrapper
from brainscore.model_helpers.vlm_video_wrapper import VLMVideoWrapper
from brainscore.model_helpers.text_wrapper import TextWrapper
from brainscore.model_helpers.audio_wrapper import AudioWrapper
```

Each wrapper is named after what it wraps; pick the one for your model. A tower is the part of a network that takes one kind of input: CLIP has an image tower and a text tower. A model with two towers, such as CLIP, gets two entries: `extractor={'vision': image_wrapper, 'text': text_wrapper}`.

A callable extractor returns a `NeuroidAssembly` with one row per stimulus, in the order of `stimuli`. Give each axis at least two coordinates (`stimulus_id` and `stimulus_index`; `neuroid_id` and `layer`): with one alone, the assembly keeps the values and loses the name, and a metric then stops with `KeyError: 'stimulus_id'`. It cannot list its layers, so it counts as having every layer: next to another extractor, every region then names its input with `LayerSelector(name=..., modality=...)`.

### `region_layer_map` values

| Value | Means |
| --- | --- |
| `'layer4'` | Every unit of one layer (shorthand for `LayerSelector(name='layer4')`). |
| `LayerSelector(name=..., modality='text')` | One layer in a specific tower, when towers of two input families have a layer of that name. |
| `LayerSelector(name=..., modality=('text', 'vision'))` | The same, recorded by the text extractor, with the claim that pictures also reach the layer during an answer. |
| `CompositeSelector(layers=(('layer3', (0, 1)), ('layer4', None)))` | Units drawn from several layers. |

### Behavior, action and intervention parts

| Part | Signature | Ready-made builders |
| --- | --- | --- |
| `answer` | `(stimulus_row, instruction, label_set) -> text`, called with keywords | `build_api_answer` (hosted APIs) |
| `reply` | `prompt -> text` (or a `StreamEvent` with extra data) | `build_api_reply` (hosted APIs), `chat_parts` (Hugging Face chat models) |
| `likelihood` | `(prompt, candidates) -> {candidate: log probability}` | `chat_parts` |
| `policy` | `row -> {output channel: payload}`; keeps its own history and clears it in `reset()` | `build_api_policy` (hosted APIs), `DroidPolicy` (`brainscore.harnesses.droid_policy`), `LiberoChunkPolicy` (`brainscore.harnesses.libero_policy`) |
| `intervention` | a mapping `{channel: part}` (`lesion`, `stimulation`, `pharmacological`); each part is `StateChange -> (PerturbationApplied, undo_function)` | `build_pytorch_intervention(net)`, one part: `intervention={'lesion': build_pytorch_intervention(net)}` |
| `behavioral_readout_layer` | a layer path; to answer a choice, add `behavior_map={'behavior:choice': ('readout', 'argmax')}` | |

Each helper of `brainscore.model_helpers`, by job: [Model helpers](../brainscore/model_helpers/README.md).

## Events

| Direction | Payload | Channel |
|---|---|---|
| input | `StimulusSet` | stimuli (vision, text, audio) |
| input | a row | closed-loop step |
| input | `StateChange` | lesion / stimulation |
| output | `NeuroidAssembly` | neural |
| output | `BehavioralAssembly` | behavior |
| output | `PerturbationApplied` | perturbation |

Each is carried as the `payload` of a `StreamEvent` on the matching channel.

## Sessions, protocols and experiments

```mermaid
classDiagram
    class Session {
        next_input()
        respond(event)
        collect()
    }
    class Source {
        next_input()
    }
    Session o-- Source : events come from
    Source <|-- FixedSource : fixed inputs
    Source <|-- EnvironmentSource : closed loop
    class SessionProtocol {
        session_factory(repetition)
        conditions
        repetitions
    }
    class CallableProtocol {
        evaluate(subject, context)
    }
    class Experiment {
        subject
        protocol
        tools
        output_dir (optional)
        run()
    }
    class TaskProtocol {
        stimuli
        task
    }
    Experiment o-- SessionProtocol
    Experiment o-- CallableProtocol
    SessionProtocol <|-- TaskProtocol
    SessionProtocol ..> Session : creates one per repetition
    Experiment o-- Tool
    Tool <|-- RecordNeural
    Tool <|-- RecordBehavior
    Tool <|-- Intervene
    Tool <|-- RecordInputsOutputs
    Tool <|-- RecordActivity
    Tool <|-- Ablate
```

`TaskProtocol` presents a stimulus set under a task, once per repetition, and requests whatever the attached recorders ask for. `SessionProtocol` builds a fresh session for each repetition from your own factory. `CallableProtocol` wraps an evaluator that already exists, such as a classic benchmark or a robotics evaluator, and keeps its own loop.

## Where to import from

| Names | Module |
| --- | --- |
| `Subject`, `TaskContext`, `Benchmark`, `Score`, `Selection`, `StateChange`, `Perturbation`, `check_compatibility` | `brainscore_core` |
| `StreamEvent`, `Session`, `FixedSource` | `brainscore_core.streaming` |
| `run_environment`, `neural_response`, `apply_state_change` | `brainscore_core.streaming_helpers` |
| `score`, `load_model`, `load_benchmark`, `BrainScoreModel`, `LayerSelector`, `CompositeSelector`, `IndexSelection`, `RandomSelection`, `FunctionalSelection` | `brainscore` |
| `PytorchWrapper` | `brainscore_vision.model_helpers.activations.pytorch` |
| The other wrappers | `brainscore.model_helpers.<name>_wrapper` |
| `Experiment`, protocols, tools, replay | `brainscore.experiments` |
| `RunRecord` | `brainscore.run_record` |

`brainscore.validation` holds the test and release tools of the repository (pytest hooks, parity checks). It is internal: do not import from it.

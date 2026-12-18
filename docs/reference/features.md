# Feature status

Features are grouped by how much you need to know to use them, and by how settled they are.

## Core: needed by everyone

| Feature | Where |
| --- | --- |
| `Subject`, `participate`, `reset` | [Core concepts 1](../concepts.md#1-subject), [Lesson 1](../../notebooks/lessons/01_your_first_subject.ipynb) |
| Channels, `StreamEvent`, the channel catalog | [Core concepts 2-3](../concepts.md#2-channel) |
| `Session`, `stimulus_session`, `EnvironmentSource`, control events, trial memory | [Core concepts 4](../concepts.md#4-session) |
| `StimulusSet` (stimuli with a column for each input channel) | [Write a benchmark](../guides/write_a_benchmark.md) |
| `Benchmark`, `Score`, compatibility and N/A | [Lesson 2](../../notebooks/lessons/02_your_first_benchmark.ipynb) |
| `BrainScoreModel` with `extractor` and `region_layer_map` | [Wrap your model](../guides/wrap_your_model.md) |
| `PytorchWrapper`, `VLMVisionWrapper`, `VideoWrapper`, `TextWrapper`, `AudioWrapper` | [Class map](../class_map.md#extractor-one-per-input-type) |
| Adapters for classic vision and language models; classic benchmarks on any subject | [Existing models](../guides/existing_models.md) |
| `load_model`, `load_benchmark`, `score`, the unified registry | [Score a model](../guides/score_a_model.md) |
| Image-processor pinning (`pin_image_processor`) so preprocessing does not drift between library versions | `brainscore_core.hf_compat` |

## Advanced: for specific study designs

| Feature | Where |
| --- | --- |
| `LayerSelector`, `CompositeSelector`, several regions per run | [Models with several inputs](../guides/wrap_your_model.md#models-with-several-inputs), [Regions from several layers](../guides/perturb_and_select_units.md#regions-from-several-layers), [Lesson 5](../../notebooks/lessons/05_layers_and_regions.ipynb) |
| Native input forms: `vision:image`, `vision:video`, `VLMVideoWrapper`, `attrs['input_adaptation']` | [Core concepts 6](../concepts.md#6-compatibility) |
| Behavior: `TaskContext` responses (`Choice`, `Scale`, `Text`), reported and implied answers, `reply`, `likelihood`, readout | [Behavior](../guides/behavior.md) |
| Perturbation: `Selection`, `StateChange`, `intervention` | [Perturb and select units](../guides/perturb_and_select_units.md) |
| Unit selection: `IndexSelection`, `RandomSelection`, `FunctionalSelection` | same |
| Closed loop: `policy`, rows, `EnvironmentSource`, specs | [Closed loop](../guides/closed_loop.md) |
| `Experiment`, `TaskProtocol`, `SessionProtocol`, `CallableProtocol`, conditions, trials | [Experiments](../guides/experiments.md) |
| Recorders: `RecordNeural`, `RecordBehavior` (one presentation for both); `Intervene` | [Tools](tools.md#tools-of-an-experiment) |
| Tools: `RecordInputsOutputs`, `RecordActivity`, `Ablate`, `ScaleActivity`, `PatchActivity`; `list_tools()` names each tool identifier | [Tools](tools.md#tools-of-an-experiment) |
| `TorchInstrumentation`, `RunRecord`, `replay_sessions`, `compare_outputs` | [Experiments](../guides/experiments.md) |
| Timed delivery: `stimulus_session(..., streaming=True)`, a `Session` over any event source | [Core concepts 4](../concepts.md#4-session) |
| Temporal helpers: `temporal_bin`, HRF convolution, contiguous-block cross-validation | `brainscore.temporal`, [Experiment 10](../../notebooks/experiments/10_story_listening_fmri.ipynb) |
| Score provenance and status (`score.attrs`, N/A scores) | [How a score is made and recorded](scores.md) |
| Activation caching keyed by weights, settings and inputs | [Activation caching](caching.md) |
| Algonauts 2027 game benchmarks: `Algonauts2027-fMRI-mario-cortex`, `-mario3-cortex`, `-shinobi-cortex`. Built on `VoxelBenchmark`; each gives a within-game score (fit and test on separate visits of one game). One model score on the released data is verified for `-shinobi-cortex`; none yet for the two Mario benchmarks. | [Algonauts 2027 benchmarks](../../brainscore/benchmarks/algonauts2027/README.md), [data](../guides/data.md#datasets-in-the-unified-package) |

## Experimental: usable, but interfaces may change

| Feature | Notes |
| --- | --- |
| `VLMVisionWrapper`, `VideoWrapper` and other large-model wrappers | Tested on specific registrations (Qwen-VL, BLIP-2, V-JEPA, VideoMAE). |
| Custom channels, tools and capabilities (`register_channel`, `tool_registry`, `BrainScoreModel(capabilities=[...])`) | [Extend UMI](../guides/extend.md). Long-term structure still under discussion. |
| Robotics harnesses: DROID, LIBERO, OpenPI instrumentation | `brainscore.harnesses`, `examples/libero/`. No guide in this manual. |
| Game and multi-agent harnesses: Gymnasium, grid games, `multi_agent_rollout` (one session per subject for the whole conversation; answers on `behavior:text`, heard on `text`) | [Experiment 8](../../notebooks/experiments/08_learning_in_a_closed_loop.ipynb), [Experiment 13](../../notebooks/experiments/13_passing_outputs_between_subjects.ipynb) |
| Attribution and activation patching | `brainscore.experiments.attribution` |
| Reasoning records (`RecordReasoning`) | Records only reasoning text a subject exposes in the extra data of its answer events (`meta['reasoning']`). A `reply` part puts it there when it returns a `StreamEvent` with `reasoning` in its meta; an `answer` part cannot. |
| `ActivationWindow` (hooks on a torch network; `TorchInstrumentation` uses it) and the input capture window `load_tool('record-percept', target=network)` | Prefer `RecordActivity` in experiments. Pass the network, not the subject. [Experiments](../guides/experiments.md#see-what-the-network-took-in) |
| `Witness` (a panel per response of a subject, from its sessions) | `brainscore.witness`; inside its `with` block it replaces the subject's `participate` with one that watches each session with `observed`, and restores it at the end. |
| Brain-surface visualization | `brainscore.visualization`; [Whole-brain benchmarks](../guides/whole_brain.md#see-it-on-the-brain) |
| Human participants through the same session interface | Prototype, `brainscore.harnesses.human`. |

## Model entry points

`BrainScoreModel.process(row)` has one job: a loop that a simulator owns calls the model one step at a time. It is not part of the contract. Benchmarks call `participate`. The legacy vision `PytorchWrapper` keeps its own `backbone_id`: it names the path of its stored activations ([Activation caching](caching.md)).

# Glossary

One line per term, alphabetical. For how the terms fit together, read [Core concepts](02_core_concepts.md). The code, the error messages and these documents use one word for one thing; the words in this table are those words.

| Term | Meaning |
| --- | --- |
| **Act form** | How a subject acts on a screen, as a person does: `motor:key` (key acts) or `motor:pointer` (pointer acts), each a list of acts such as `[{'act': 'press', 'key': 'Space'}]`. |
| **Ablate** | An experiment tool that sets selected unit outputs of a network that is not a subject to zero during chosen conditions; a subject is changed with `Intervene`. |
| **Adapter** | A permanent wrapper that presents a classic Brain-Score vision or language model as a subject. |
| **`answer`** | A `BrainScoreModel` part, `(stimulus_row, instruction, label_set) -> text` called with keywords, that words its own prompt and answers a plain `Choice`. |
| **`_answer`, `_readout`** | The two variants of a behavior benchmark: the subject answers the task itself, or the benchmark fits its own readout on the region it names. |
| **Assembly** | A labeled array: `NeuroidAssembly` (`presentation`, `neuroid`, optionally `time_bin`) or `BehavioralAssembly` (choices). |
| **`behavior_map`** | A `BrainScoreModel` argument that names which part owns each answer format, and with which conversion or method, such as `{'behavior:choice': ('readout', 'argmax')}`. |
| **Benchmark** | A fixed test: stimuli, requested outputs, a metric and measured data; `__call__(subject)` returns a score. |
| **`BrainScoreModel`** | A ready-made subject assembled from parts (extractor, region map, answer, policy, intervention). |
| **`BRAINSCORE_REGIONS_PER_PASS`** | An environment variable: `all` (default) records the regions of a session in one pass where it can, `one` gives each region its own pass. |
| **`CallableProtocol`** | A protocol that wraps an existing evaluator and keeps its loop, resets and scoring. |
| **Ceiling** | An estimate of how well the measured data can be predicted, from its reliability; a ceiled score divides by it. |
| **Channel** | A named kind of input or output, written `family` or `family:address`, such as `vision:image` or `neural:IT`; names match exactly. |
| **Choice traits** | `choice:any_labels` (answers a choice among labels that the task names) and `choice:imagenet_labels` (answers a choice among ImageNet labels). |
| **`classifier`** | A method an `answer` part states: the answer is read from the network's own ImageNet classes (`build_imagenet_answer`). |
| **Column table** | The one table that says which channel each stimulus column feeds, such as `sentence` to `text`: `io_catalog.stimulus_columns()`. |
| **Compatibility** | The pre-flight check, from declarations only, of whether a subject can take part in a benchmark; failing pairs are N/A. |
| **`CompositeSelector`** | A region defined by units from several layers. |
| **Condition** | A setting compared within an experiment, such as `baseline` or `silenced`. |
| **Control events** | `begin`, `respond` and `end` on the `control` channel; a subject gets them only if it declares the `control` input. |
| **Data plugin** | A folder `brainscore/data/<name>/` that registers the stimuli and recorded responses of one study. |
| **`EnvironmentSource`** | A source that drives an environment (`reset`, `step`): each action changes the next row. |
| **Event (`StreamEvent`)** | One item on a channel: `channel`, `payload`, `t_ms`, `meta`. |
| **`ExecutionNotFeasibleError`** | The error of a compatible pair whose run is refused when a session or the benchmark starts, before model computation. |
| **Experiment** | A subject, a protocol, tools and an output folder, run together; it produces a saved record, not always a score. |
| **`extractor`** | A `BrainScoreModel` part, one per input type, that runs the network and returns layer activity: `extractor(stimuli, layers)`. |
| **Generation settings** | `max_tokens`, `temperature`, `top_p` and `seed` on a `Text` response; a `reply` part reads them from `prompt.response`. |
| **`in_channels`, `out_channels`** | What a subject declares: the inputs it can take and the outputs it can give. |
| **`independent_layers`** | What an extractor declares when it can record several layers in one call with the same result as one call for each layer. |
| **Instrumentation** | The connection that lets tools reach inside a model, such as `TorchInstrumentation`. |
| **`intervention`** | A change to a subject while it runs (`lesion`, `stimulation`, `pharmacological`), and the `BrainScoreModel` part that applies it. |
| **Layer path** | A module's name in the network, such as `layer3.0.conv1`; list them with `named_modules()`. |
| **`LayerSelector`** | One layer as a region; `modality=` picks the extractor when two input families have a layer of that name. |
| **`likelihood`** | A `BrainScoreModel` part, `(prompt, candidates) -> {candidate: log probability}`, that scores each option without generating. |
| **Metric** | The calculation that compares model outputs with measured data. |
| **Modality** | A kind of sensory input (`vision`, `video`, `text`, `audio`); not a channel. |
| **N/A** | Not applicable: the pair was not run because the declarations do not fit; never the same as a zero score. |
| **Neuroid** | The assembly dimension that holds recorded units: model units, voxels or parcels. |
| **Null baseline** | A reference without the signal of interest, such as chance or random features. |
| **`output_inputs`** | A subject declaration: for an output channel, the input channels it can be answered from. |
| **`outputs`** | The channels a session requests, such as `['neural:IT']`; a session rejects a response on another channel. |
| **Participant** | A person whose data a benchmark holds. |
| **`participate(session)`** | The one evaluation method every subject implements. |
| **`Perturbation`** | How an intervention changes selected units: `zero`, `scale` or `drive`, and `replace` for weights and attention heads. |
| **`policy`** | A `BrainScoreModel` part, `row -> {output channel: payload}`, that keeps its own history and clears it in `reset()`. |
| **`process(row)`** | The one-row call of `BrainScoreModel` for a loop that a simulator owns; not part of the contract. |
| **Prompt** | One trial as a replying model sees it: the instruction, the stimulus parts, then the response's directive. |
| **Protocol** | The procedure of an experiment: conditions, repetitions, where sessions begin and end, and when the subject is reset. |
| **Readout** | A classifier fitted on one layer's activity (`behavioral_readout_layer`). |
| **`record`** | To read activity from a subject, requested as an output (`neural:<region>`); a saved run is a `RunRecord`. |
| **Region** | A brain area a benchmark names, such as `IT`, requested as the channel `neural:<region>`. |
| **`region_layer_map`** | Which layer (or units) stands in for each brain region: a hypothesis that benchmarks test. |
| **Repetition** | One independent run of a condition: one session, with the subject reset before and after it. |
| **`reply`** | A `BrainScoreModel` part, `prompt -> text`, that gives the model's raw reply to one trial; the task parses it. |
| **`required_channels`** | The inputs a subject cannot run without, a subset of `in_channels`; leave it out on a `BrainScoreModel` of separate extractors. |
| **`required_input_channels`, `requested_output_channels`** | What a benchmark, a protocol or a tool declares: the inputs its stimuli give and the outputs it needs. |
| **`reset()`** | Clears run state between independent runs; does not retrain the model. |
| **Response** | An event a subject sends with `session.respond`; `TaskContext.response` is the form of the answer. |
| **Response record** | The record on every answer and score (`attrs['response']`): format, origin, method, conversion and parameters. |
| **Row** | One closed-loop step: a mapping of channel to payload. |
| **`RunRecord`** | Reads a saved experiment without running the model. |
| **Score** | A metric result with metadata, raw or ceiled. |
| **`Selection`** | A concrete set of units (layer path, optional indices, axis), shared by recording and interventions. |
| **Session** | One continuous visit by one subject between two resets: `next_input()`, `respond(event)`, `collect()`. |
| **`SessionProtocol`** | A protocol that creates a fresh session for each repetition and resets the subject around it. |
| **`similarity`** | A method an `answer` part states: the answer is the option most similar to the input, as zero-shot CLIP chooses a label. |
| **Source** | Where a session's inputs come from: a list or generator of events (`FixedSource`), or an environment (`EnvironmentSource`). |
| **`StateChange`** | The payload of an intervention: apply a change to a selection, or undo one by its handle. |
| **Stimuli** | A `StimulusSet` given to a session or a helper; the argument is always `stimuli`. |
| **`StimulusSet`** | A table with one row per stimulus; `stimulus_id` links each row to its response. |
| **Subject** | The thing evaluated: anything that declares channels and implements `participate`. |
| **Task** | The `TaskContext` of a session, given as `task`: what the subject is asked to do. |
| **`TaskContext`** | The instruction (or `task_type='passive'`), the form of the answer (`Choice`, `Scale`, `Text`) and the `fitting_stimuli` for a readout. |
| **Tool** | Equipment attached to an experiment that watches the session or the layers, or changes the subject through a declared channel. |
| **Trait `memory:trial_history`** | Declared by a subject that keeps earlier trials and its answers from `begin` until `end` (`memory='trial_history'`). |
| **Trial** | A unit within a session: one stimulus followed by a response. |
| **Trial memory** | How long a subject keeps its trials: `none` (default, each trial is its own episode) or `history` (one episode). |
| **Typed helpers** | `neural_response`, `behavioral_response`, `apply_state_change` and `run_environment`: each builds one session and collects it. |
| **`UnitSelection`** | A recipe for choosing units (`IndexSelection`, `RandomSelection`, `FunctionalSelection`) that resolves to a `Selection`. |
| **Verbatim, log probabilities** | `Choice(verbatim=True)` shows the trial text exactly as given; `behavior:log_probabilities` gives each option's summed log probability from a `likelihood` part. |
| **Visual form** | Whether a subject takes pictures (`vision:image`), video (`vision:video`) or both, natively. |
| **Wrapper** | An extractor shipped with Brain-Score: `PytorchWrapper`, `VLMVisionWrapper`, `VLMVideoWrapper`, `VideoWrapper`, `TextWrapper`, `AudioWrapper`. |

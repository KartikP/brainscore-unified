# Glossary

One line per term, alphabetical. [Core concepts](02_core_concepts.md) defines the main terms (subject, stimulus, region, data, metric, ceiling, score, benchmark, session, channel, capability, N/A, and the parts of `BrainScoreModel`); this page holds the others. The code, the error messages and these documents use one word for one thing.

| Term | Meaning |
| --- | --- |
| **Ablate** | An experiment tool that sets selected unit outputs of a network that is not a subject to zero during chosen conditions; a subject is changed with `Intervene`. |
| **Act form** | How a subject acts on a screen, as a person does: `motor:key` (key acts) or `motor:pointer` (pointer acts), each a list of acts such as `[{'act': 'press', 'key': 'Space'}]`. |
| **Adapter** | A permanent wrapper that presents a classic Brain-Score vision or language model as a subject. |
| **`CallableProtocol`** | A protocol that wraps an existing evaluator and keeps its loop, resets and scoring. |
| **`CompositeSelector`** | A region defined by units from several layers. |
| **Data plugin** | A folder `brainscore/data/<name>/` that registers the stimuli and recorded responses of one study. |
| **`ExecutionNotFeasibleError`** | The error of a compatible pair whose run is refused when a session or the benchmark starts, before model computation. |
| **Generation settings** | `max_tokens`, `temperature`, `top_p` and `seed` on a `Text` response; a `reply` part reads them from `prompt.response`. |
| **`independent_layers`** | What an extractor declares when it can record several layers in one call with the same result as one call for each layer. |
| **Layer path** | A module's name in the network, such as `layer3.0.conv1`; list them with `named_modules()`. |
| **`LayerSelector`** | One layer as a region; `modality=` picks the extractor when two input families have a layer of that name. |
| **Modality** | A kind of sensory input (`vision`, `video`, `text`, `audio`); not a channel. |
| **Null baseline** | A reference without the signal of interest, such as chance or random features. |
| **`outputs`** | The channels a session requests, such as `['neural:IT']`; a session rejects a response on another channel. |
| **Participant** | A person whose data a benchmark holds. |
| **`Perturbation`** | How an intervention changes selected units: `zero`, `scale` or `drive`, and `replace` for weights and attention heads. |
| **Prompt** | One trial as a replying model sees it: the instruction, the stimulus parts, then the response's directive. |
| **`record`** | To read activity from a subject, requested as an output (`neural:<region>`); a saved run is a `RunRecord`. |
| **Response** | An event a subject sends with `session.respond`; `TaskContext.response` is the form of the answer. |
| **Response record** | The record on every answer and score (`attrs['response']`): format, origin, method, conversion and parameters. |
| **`RunRecord`** | Reads a saved experiment without running the model. |
| **`Selection`** | A concrete set of units (layer path, optional indices, axis), shared by recording and interventions. |
| **`SessionProtocol`** | A protocol that creates a fresh session for each repetition and resets the subject around it. |
| **`StateChange`** | The payload of an intervention: apply a change to a selection, or undo one by its handle. |
| **Task** | The `TaskContext` of a session, given as `task`: what the subject is asked to do. |
| **`TaskContext`** | The instruction (or `task_type='passive'`), the form of the answer (`Choice`, `Scale`, `Text`) and the `fitting_stimuli` for a readout. |
| **`UnitSelection`** | A recipe for choosing units (`IndexSelection`, `RandomSelection`, `FunctionalSelection`) that resolves to a `Selection`. |
| **Verbatim, log probabilities** | `Choice(verbatim=True)` shows the trial text exactly as given; `behavior:log_probabilities` gives each option's summed log probability from a `likelihood` part. |
| **Wrapper** | An extractor shipped with Brain-Score: `PytorchWrapper`, `VLMVisionWrapper`, `VLMVideoWrapper`, `VideoWrapper`, `TextWrapper`, `AudioWrapper`. |

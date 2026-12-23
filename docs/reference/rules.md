# Rules that the code cites

The linter (`python -m brainscore.lint`), error messages and comments in the code name a rule by its number. This page
gives each such number, the rule in one or two sentences, and where it is checked. "Review" means that no code checks
it: the person who reviews a pull request does. A test keeps this page complete: each number cited in `brainscore/`
is on it.

## Contract rules

The contract is what a subject (a model in the place of a participant) and a benchmark agree on: `Subject`, `Session`,
the channels and the declarations ([Core concepts](../concepts.md)).

| Rule | What it says | Where it is checked |
| --- | --- | --- |
| 1.1 | `participate(session)` is the only method by which a benchmark evaluates a subject. | the public surface test (`tests/test_package/test_public_surface.py`) freezes the attributes of `Subject` |
| 1.3 | No named evaluation method (`process`, `look_at`, `generate`, `step`, ...) is added to `Subject`. | the linter (`1.3`); the public surface test |
| 2.1 | A benchmark, the compatibility check and a helper rely only on the subject's `identifier` and its declarations: `in_channels`, `out_channels`, `required_channels`, `output_inputs` and `traits`. | the linter (`E3`, `2.2`) finds a private read or a class check in a plugin that is not a model; review |
| 2.2 | No code finds an ability with `hasattr`, a read of a private name, signature inspection or a class check. | the linter (`2.2`: `hasattr` or `getattr` of a private name, a class check; `E3`: a private read of the subject); `tests/test_model/test_private_model_imports.py`; review for the rest: the linter does not find `hasattr` of a public name or signature inspection |
| 2.3 | A builder returns a plain subject; no subclass says what kind of subject it is. | review; the test of the `clip_vit_b_32` model plugin |
| 2.4 | A declaration comes from what is wired up, so it is true: a declared channel runs, or fails before any compute. | `BrainScoreModel` makes its declarations from its parts: an output only when a part gives it, a region only with an extractor |
| 2.5 | A subject can list, for an output, the inputs from which it can answer it (`output_inputs`). The pair is N/A when the subject takes in none of them. | the compatibility check of core; `BrainScoreModel` lists them from its registration |
| 3.1 | A channel is `family` or `family:address` (`text`, `neural:IT`, `vision:image`). An intervention channel (`lesion`, `stimulation`, `pharmacological`) has no address. | the channel catalog of core: `validate_channels` refuses an unknown family and an address on a family that has none |
| 3.6 | An adapter does not rescale, reinterpret or invent values without a statement. | review: no code reads an adapter for it; the parity runner of `brainscore.validation` compares the scores of six listed cases, by hand |
| 3.7 | A channel matches only the same string: `vision:image` does not match `vision`. There is no bare `vision` channel. | the linter (`3.7`); core: one match function (`channel_declared`) for pre-flight and the session, and the catalog refuses a bare `vision` |
| 3.8 | An external experiment library gets an adapter, never a channel. Code that a model and a harness share goes in `brainscore/model_helpers`. | the linter (`3.8`: a model imports a harness); review |
| 3.9 | An external library maps into the common channels: its instruction is the task, free answers come back on `behavior:text` and choices on `behavior:choice`. | the adapters make the mapping (`brainscore.harnesses.adapter`); the tests of the CogGym and EWoK adapters |
| 4.1 | What to record is a requested output channel; what to do is the task of the session. | `BrainScoreModel`: a session that requests only a region gets activity, also after a session with a task |
| 4.2 | Time is on the event (`t_ms`, in milliseconds), or `None`. A step count is never a time. | review: each harness states its clock (`time_source`); no code reads a harness for a step count |
| 4.5 | The task decides what the subject does; the requested outputs decide what is measured. A recording during a task comes from the same pass that makes the answer. | `BrainScoreModel`: its execution plan refuses, before the first pass, a case that one pass cannot give |
| 4.9 | The task is the one place where a benchmark says how a subject takes part. A part obeys each setting of the task, or it stops with an error. | the parts of `BrainScoreModel`; the experiment tools refuse `readout_fit='intact'` with a tool that changes the network |
| 4.10 | The same inputs, model, environment, seed, execution plan and batch composition give the same score: equal bit for bit only for a configuration shown to be deterministic, else within its stated tolerance (as in 10.1). Two execution plans for one pair agree within a tolerance that the benchmark states. | the score regression (`tools/score_regression.py`), which a maintainer runs; a benchmark with two plans states its tolerance on the score; review |
| 4.11 | How a model gives an answer is a property of the model, not of the task. A derived answer format needs a stated conversion. | `BrainScoreModel` checks the owner of each answer format when it is built |
| 4.12 | What counts as an answer is a property of the experiment: the benchmark states what its metric does with an invalid or a missing trial. | the linter (`4.12`: pass `answers=` and `answer_policy=` to `benchmark_score`) |
| 5.1 | A benchmark declares all the inputs that its human participants received and the outputs it requests, in exactly one input format. | the linter (`5.1`: `available_modalities`); the compatibility check of core refuses a benchmark with no input, or with an essential input that it does not send; review |
| 5.1a | A benchmark names each output it requests: each session requests only named outputs, and its sessions together request all of them. A measurement that names no brain region (scalp EEG, MEG sensors) asks for `neural:cortex` and states a limit. | the conformance test of the registered benchmarks (`tests/test_benchmarks/test_benchmark_conformance.py`); review |
| 5.2 | A pair is compatible when the subject gives each requested output, takes in a stimulus input of the benchmark (the instruction alone is not enough) and every essential input, and finds each of its required channels among the inputs. Rules 2.5 and 5.10 add the inputs listed for an output and the required traits. | the compatibility check of core (pre-flight) |
| 5.4 | Pre-flight gives the match as data (inputs taken in, inputs dropped, `full` or `partial`), and the score states it. | the compatibility check of core; `brainscore.score` writes it as `attrs['compatibility']` |
| 5.5 | A full and a partial match both run. A subject gets only the inputs it declares. | `Subject` in core declares its inputs to the session, which keeps the others out |
| 5.6 | An incompatible pair is N/A: never zero, never run, and known before any model pass. | `brainscore.score` returns the N/A result of the compatibility check before the run |
| 5.7 | Scoring checks compatibility first (a failure is N/A), then memory (a failure is an error). | `brainscore.score` |
| 5.9 | A benchmark shows the stimulus in the form that the subject takes. An adaptation (frames from a video) is stated on the score in `input_adaptation`. | the compatibility check of core matches each form exactly; the benchmarks adapt with `brainscore.presentation`; review |
| 5.10 | A benchmark that needs a property of the subject, not a channel, lists it in `required_traits`. A subject without it is N/A. | the compatibility check of core; `BrainScoreModel` makes its traits from its wiring |
| 5.12 | A benchmark states one trial memory. `none` (the default): the trials are independent, each between `begin` and `end`, with one answer on a channel for each trial. `history`: one `begin`, many trials, one `end`; it needs the trait `memory:trial_history`. A benchmark does not call `reset()` between trials. | the linter (`5.12`: a call of `reset()` on the subject); core: pre-flight requires the trait for `history`, and a stimulus session marks the trials and, with `none`, refuses a second answer on a channel in one trial |
| 5.13 | A registered benchmark has brain or behavior data, or a measure under a published protocol, and it states its reference. A ceiling comes from the data, through one function: `across_trial_variance` on the trials that make the target (the scored rows only, the same units and steps), or `reference_ceiling`, or `not_estimated`. No unit is selected with a number that reads the scored rows ([the ceiling](../guides/write_a_benchmark.md#the-ceiling)). | the linter (`5.13`: a typed ceiling, which is a number or any `Score(...)` written as the argument `ceiling=`, returned by a function or property `ceiling`, or written to `ceiling` or `self._ceiling`; `R15` finds a `Score(...)` elsewhere); `benchmark_score` refuses a ceiling that does not state its `status`; review for a number that reaches the ceiling through a variable; `not_estimated` refuses a score with no ceiling that states no reference |
| 5.14 | A compatible pair can still ask for a combination that the subject cannot run. The subject refuses it before any compute (`ExecutionNotFeasibleError`); this is not N/A. | the execution plan of `BrainScoreModel` |
| 5.15 | A benchmark asks for the act form that its human participants used: `motor:key` or `motor:pointer`. Positions are pixels of the last picture. | the act helpers of `brainscore.model_helpers` (`screen`); the NodeKit harness |
| 6.1 | A response is an event whose payload fits its channel. A malformed payload is an error, never a recorded answer. | the session of core checks each answer (`check_event`) |
| 6.2 | A trial with no usable answer keeps its state (`valid`, `invalid` or `missing`), its raw response and a reason. The benchmark states its policy for such trials. | the answer formats of core give each trial its state; `benchmark_score` refuses answers with no `answer_policy` |
| 6.3 | What can change a result (revision, weights, settings, versions) goes into the provenance of the score. | `BrainScoreModel` notes it for each session (`brainscore.model_helpers.provenance`); review |
| 7.3 | A recording and an intervention use the same address strings for a layer. | `BrainScoreModel` refuses an intervention whose target is not a layer of `region_layer_map`, or under one |
| 7.4 | A benchmark never names model layers: it names regions or selections. | the linter (`7.4`) |
| 7.5 | `<module path>-t<n>` names call `n` of a module that runs more than once for one input. | the extractors of `brainscore.model_helpers` refuse the plain name of such a module; the interventions refuse a call name |
| 8.3 | A benchmark leaves the subject as it found it. | `brainscore.score` checks after the run that each intervention of the benchmark's sessions is undone; `BrainScoreModel` gives back its task state after a session |
| 8.5 | A readout fitted with `readout_fit='intact'` is fitted with the interventions suspended, and they come back unchanged. | `BrainScoreModel` fits the readout inside `intact()` of its interventions, which refuses a change with no switch and a change of the interventions while they are off; the experiment tools refuse a tool that changes the network |
| 10.1 | On a pinned environment, existing scores do not move: equal bit for bit where the run is deterministic, else within a stated tolerance. | the score regression (`tools/score_regression.py`), which a maintainer runs |
| 11.4 | Tools, models, benchmarks, data and metrics are plugins, each in its own folder. A factory registers by one line `<kind>_registry['<identifier>'] = <factory>` in the folder's `__init__.py`. | the linter (`11.4`); `tests/test_data/test_data_packaging.py` for the data builders |

## Communication rules

These rules are for text about scores: pages, figures and score attributes. Their numbers start with C, so that no
number on this page names two rules.

| Rule | What it says | Where it is checked |
| --- | --- | --- |
| C2.3 | How scores of different experiments are combined is an open question of method. No text shows one number that mixes sources. | review |
| C2.4 | A raw score and a score divided by its ceiling never share a column or an axis. | review of each table and figure; `benchmark_score` supports it with the attribute `normalized` of each score |

## Names of checks

E3 and G5 are checks of the linter. Each R check gives a responsibility one owner: the linter reads a plugin folder
for it, and `tests/test_package/test_responsibility_owners.py` reads the library code of core and unified.

| Name | What it says | Where it is checked |
| --- | --- | --- |
| E3 | A plugin reads a subject only through its declarations and sends it inputs only through a session. | the linter (`E3`) |
| G5 | A plugin imports only public names. If it needs a name that is not public, ask for one in the pull request. | the linter (`G5`) |
| R1 | Only core defines `channel_declared`, the one match of channel names. Call it; do not compare channel names yourself. | the linter (`R1`); `tests/test_package/test_responsibility_owners.py` |
| R2 | Only core checks the declarations (`check_compatibility`, `check_channel_compatibility`, `form_problem`). Let `score()` and pre-flight check them; do not add a second check. | the linter (`R2`); `tests/test_package/test_responsibility_owners.py` |
| R4 | Only core (`na_score`) and the `score` functions of the packages make an N/A score. Declare inputs and outputs, and pre-flight decides. | the linter (`R4`); `tests/test_package/test_responsibility_owners.py` |
| R6 | No code, in any package, makes a subclass of `Session`. Vary the source and give it to `Session(source, outputs, task)`. | the linter (`R6`); `tests/test_package/test_responsibility_owners.py` |
| R7 | Only the session of core checks an answer (`check_event`). Answer through `session.respond`. | the linter (`R7`); `tests/test_package/test_responsibility_owners.py` |
| R9 | Only `BrainScoreModel` chooses the extractor of a region (`extractor_keys`). Name each extractor by its modality in the `extractor=` mapping. | the linter (`R9`); `tests/test_package/test_responsibility_owners.py` |
| R11 | Only the extractors and the interventions of `brainscore.model_helpers`, and the experiment tools, put hooks on a network; an observer that a user attaches (`ActivationWindow`, the percept window) is a stated exception. Use an extractor or `build_pytorch_intervention`. | the linter (`R11`); `tests/test_package/test_responsibility_owners.py` |
| R12 | In core and in the unified library (model plugins excluded), only `brainscore.model_helpers.intervention` writes the `.data` of a tensor in place. Change weights through an intervention, which applies and undoes the change. | the linter (`R12`); `tests/test_package/test_responsibility_owners.py` |
| R14 | Only the metrics `brainscore.metrics.encoding` and `brainscore.metrics.readout` import a regression of scikit-learn. Fit through these metrics or `load_metric`. | the linter (`R14`); `tests/test_package/test_responsibility_owners.py` |
| R15 | In benchmarks and harnesses, only `benchmark_score` makes a `Score`; `across_trial_variance`, `reference_ceiling` and `not_estimated` make a ceiling. Return the score with `benchmark_score`. | the linter (`R15`); `tests/test_package/test_responsibility_owners.py` |
| R17 | Only core (`stamp_score_metadata`) and the `score` functions of the packages write the metadata of a score. Do not write it yourself. | the linter (`R17`); `tests/test_package/test_responsibility_owners.py` |
| R18 | Only the activation cache of core reads or writes the switch `RESULTCACHING_DISABLE` and defines the cache key (`extraction_fingerprint`, `weight_fingerprint_scope`). Give the extractor a `cache_config()` and ask `store_enabled`. | the linter (`R18`); `tests/test_package/test_responsibility_owners.py` |
| R20 | Only `brainscore/__init__.py`, the `__init__.py` of vision and of language, and the channel catalog of core define a registry (`<kind>_registry`) or a function `register_*` at module level. Register with one line in the `__init__.py` of the plugin folder. | the linter (`R20`); `tests/test_package/test_responsibility_owners.py` |

# Rules that the code cites

The linter (`python -m brainscore.lint`), error messages and comments in the code name a rule by its number. This page
gives each such number, the rule in one or two sentences, and where it is checked. "Review" means that no code checks
it: the person who reviews a pull request does. A test keeps this page complete: each number cited in `brainscore/`
is on it.

## Contract rules

The contract is what a subject (a model in the place of a participant) and a benchmark agree on: `Subject`, `Session`,
the channels and the declarations ([Core concepts](../02_core_concepts.md)).

| Rule | What it says | Where it is checked |
| --- | --- | --- |
| 1.1 | `participate(session)` is the only method by which a benchmark evaluates a subject. | `Subject` in core; the public surface test (`tests/test_package/test_public_surface.py`) |
| 1.3 | No named evaluation method (`process`, `look_at`, `generate`, `step`, ...) is added to `Subject`. | the linter (`1.3`); the public surface test |
| 2.1 | A benchmark, the compatibility check and a helper rely only on the subject's `identifier` and its declarations: `in_channels`, `out_channels`, `required_channels`, `output_inputs` and `traits`. | the linter (`2.2`, `E3`); review |
| 2.2 | No code finds an ability with `hasattr`, a read of a private name, signature inspection or a class check. | the linter (`2.2`, `E3`); the tests of the repository |
| 2.3 | A builder returns a plain subject; no subclass says what kind of subject it is. | review; the tests of some model plugins |
| 2.4 | A declaration comes from what is wired up, so it is true: a declared channel runs, or fails before any compute. | `BrainScoreModel` makes its declarations from its parts |
| 2.5 | A subject can list, for an output, the inputs from which it can answer it (`output_inputs`). The pair is N/A when the subject takes in none of them. | the compatibility check in core; `BrainScoreModel` |
| 3.1 | A channel is `family` or `family:address` (`text`, `neural:IT`, `vision:image`). An intervention channel (`lesion`, `stimulation`, `pharmacological`) has no address. | the channel catalog of core |
| 3.6 | An adapter does not rescale, reinterpret or invent values without a statement. | review; the parity checks of `brainscore.validation` |
| 3.7 | A channel matches only the same string: `vision:image` does not match `vision`. There is no bare `vision` channel. | the linter (`3.7`); the session and the compatibility check of core |
| 3.8 | An external experiment library gets an adapter, never a channel. Code that a model and a harness share goes in `brainscore/model_helpers`. | the linter (`3.8`); review |
| 3.9 | An external library maps into the common channels: its instruction is the task, free answers come back on `behavior:text` and choices on `behavior:choice`. | the adapters of `brainscore.harnesses` |
| 4.1 | What to record is a requested output channel; what to do is the task of the session. | `BrainScoreModel` |
| 4.2 | Time is on the event (`t_ms`, in milliseconds), or `None`. A step count is never a time. | the harnesses and the capabilities that make events |
| 4.5 | The task decides what the subject does; the requested outputs decide what is measured. A recording during a task comes from the same pass that makes the answer. | `BrainScoreModel`; a case that one pass cannot give is refused before the first pass |
| 4.9 | The task is the one place where a benchmark says how a subject takes part. A part obeys each setting of the task, or it stops with an error. | the parts of `BrainScoreModel`; the experiment tools |
| 4.10 | The same inputs, model, environment, seed, execution plan and batch composition give the same score: equal bit for bit only for a configuration shown to be deterministic, else within its stated tolerance (as in 10.1). Two execution plans for one pair agree within a tolerance that the benchmark states. | the score regression (`tools/score_regression.py`), which a maintainer runs; a benchmark with two plans states its tolerance on the score; review |
| 4.11 | How a model gives an answer is a property of the model, not of the task. A derived answer format needs a stated conversion. | `BrainScoreModel`, when it is built |
| 4.12 | What counts as an answer is a property of the experiment: the benchmark states what its metric does with an invalid or a missing trial. | the linter (`4.12`: pass `answers=` and `answer_policy=` to `benchmark_score`) |
| 5.1 | A benchmark declares all the inputs that its human participants received and the outputs it requests, in exactly one input format. | the linter (`5.1`); the compatibility check of core |
| 5.1a | A benchmark names each output it requests: each session requests only named outputs, and its sessions together request all of them. A measurement that names no brain region (scalp EEG, MEG sensors) asks for `neural:cortex` and states a limit. | the conformance test of the registered benchmarks (`tests/test_benchmarks/test_benchmark_conformance.py`); review |
| 5.2 | A pair is compatible when the subject gives each requested output, takes in a stimulus input of the benchmark (the instruction alone is not enough) and every essential input, and finds each of its required channels among the inputs. Rules 2.5 and 5.10 add the inputs listed for an output and the required traits. | the compatibility check of core (pre-flight) |
| 5.4 | Pre-flight gives the match as data (inputs taken in, inputs dropped, `full` or `partial`), and the score states it. | the compatibility check of core |
| 5.5 | A full and a partial match both run. A subject gets only the inputs it declares. | `Subject` in core |
| 5.6 | An incompatible pair is N/A: never zero, never run, and known before any model pass. | `brainscore.score`; the compatibility check of core |
| 5.7 | Scoring checks compatibility first (a failure is N/A), then memory (a failure is an error). | `brainscore.score` |
| 5.9 | A benchmark shows the stimulus in the form that the subject takes. An adaptation (frames from a video) is stated on the score in `input_adaptation`. | the benchmarks; `brainscore.presentation` |
| 5.10 | A benchmark that needs a property of the subject, not a channel, lists it in `required_traits`. A subject without it is N/A. | the compatibility check of core; `BrainScoreModel` |
| 5.12 | A benchmark states one trial memory. It sends `begin` and `end` on the control channel, and it does not call `reset()` between trials. | the linter (`5.12`); the session of core |
| 5.13 | A registered benchmark has brain or behavior data, or a measure under a published protocol, and it states its reference. | review; `benchmark_score` |
| 5.14 | A compatible pair can still ask for a combination that the subject cannot run. The subject refuses it before any compute (`ExecutionNotFeasibleError`); this is not N/A. | `BrainScoreModel` |
| 5.15 | A benchmark asks for the act form that its human participants used: `motor:key` or `motor:pointer`. Positions are pixels of the last picture. | the act helpers of `brainscore.model_helpers`; the NodeKit harness |
| 6.1 | A response is an event whose payload fits its channel. A malformed payload is an error, never a recorded answer. | the session of core |
| 6.2 | A trial with no usable answer keeps its state (`valid`, `invalid` or `missing`), its raw response and a reason. The benchmark states its policy for such trials. | `benchmark_score`; the session of core |
| 6.3 | What can change a result (revision, weights, settings, versions) goes into the provenance of the score. | `brainscore.model_helpers.provenance`; the score attributes |
| 7.3 | A recording and an intervention use the same address strings for a layer. | the interventions of `BrainScoreModel` |
| 7.4 | A benchmark never names model layers: it names regions or selections. | the linter (`7.4`) |
| 7.5 | `<module path>-t<n>` names call `n` of a module that runs more than once for one input. | the interventions and recordings of `BrainScoreModel` |
| 8.3 | A benchmark leaves the subject as it found it. | review; the tests of the benchmarks |
| 8.5 | A readout fitted with `readout_fit='intact'` is fitted with the interventions suspended, and they come back unchanged. | the experiment tools |
| 10.1 | On a pinned environment, existing scores do not move: equal bit for bit where the run is deterministic, else within a stated tolerance. | the score regression (`tools/score_regression.py`) |
| 11.4 | Tools, models, benchmarks, data and metrics are plugins, each in its own folder. A factory registers by one line `<kind>_registry['<identifier>'] = <factory>` in the folder's `__init__.py`. | the linter (`11.4`); `python -m brainscore.data` for the data packaging |

## Communication rules

These rules are for text about scores: pages, figures and score attributes.

| Rule | What it says | Where it is checked |
| --- | --- | --- |
| 2.3 | How scores of different experiments are combined is an open question of method. No text shows one number that mixes sources. | review |
| 2.4 | A raw score and a score divided by its ceiling never share a column or an axis. | `benchmark_score` (the attribute `normalized`) |

## Names of checks

| Name | What it says | Where it is checked |
| --- | --- | --- |
| E3 | A plugin reads a subject only through its declarations and sends it inputs only through a session. | the linter (`E3`) |
| G5 | A plugin imports only public names. If it needs a name that is not public, ask for one in the pull request. | the linter (`G5`) |
| R18 | One place decides whether the activation cache is used: code does not read or write `RESULTCACHING_DISABLE` itself. | `tests/test_package/test_responsibility_owners.py` |

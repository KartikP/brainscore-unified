# Keys and pointer in one session

**Not built.** This page is a sketch. It shows how a task that needs key acts and pointer acts in one run could look. No code on this page runs today. It will be built with the first benchmark that needs it.

## What works today

One session takes acts on one channel (Contract Rules 5.15). A benchmark asks for `motor:key` or `motor:pointer`, the form its participants used. `environment_session` refuses a second motor form. A task where a person clicks a field and then types a text runs with one form only, and a step that needs the other form cannot be taken.

## How it could look

A benchmark requests both forms. Pre-flight then needs both in the subject's `out_channels`. The blocks below are pseudocode: they name parts that do not exist.

```text
class FormBenchmark(BenchmarkBase):            # a person clicks a field, then types
    required_input_channels = frozenset({'vision:image', 'instruction', 'observation'})
    essential_input_channels = frozenset({'vision:image'})
    requested_output_channels = frozenset({'motor:pointer', 'motor:key'})

    def __call__(self, subject):
        session = environment_session(FormEnvironment(), sorted(self.requested_output_channels),
                                      action_channels=('motor:pointer', 'motor:key'))   # not built
        subject.participate(session)
        ...
```

A model that answers in text writes both kinds of acts in one reply. The general act part (`build_act_policy`) reads JSON lines of the catalog's acts; each line would also name its form:

```text
{"form": "pointer", "act": "move", "x": 412, "y": 300}
{"form": "pointer", "act": "down"}
{"form": "pointer", "act": "up"}
{"form": "key", "act": "type", "text": "Boston"}
{"form": "key", "act": "press", "key": "Enter"}
{"form": "key", "act": "release", "key": "Enter"}
```

The policy returns one step with both channels. The event meta states the order of the acts across the two forms, and the environment keeps that order:

```text
{'motor:pointer': StreamEvent('motor:pointer', [move, down, up], None, {'order': [0, 1, 2]}),
 'motor:key':     StreamEvent('motor:key', [type, press, release], None, {'order': [3, 4, 5]})}
```

## What would have to change

- **Contract Rule 5.15.** Replace "A session takes acts on one channel; a benchmark whose task takes both forms asks for the one its participants needed" with: a session can take acts on both forms when the benchmark requests both. The subject answers each step on every requested form (an empty list is no act). The event meta states the order of the acts across the forms. A subject that declares one form is N/A before compute (Rule 5.2 as it is).
- **The core session.** `EnvironmentSource` takes a set of action channels, not one. `respond` waits until each requested form has answered once in the step, then calls `environment.step` once with all of them. `environment_session` stops refusing a second motor form when it is requested. `run_environment` collects both.
- **The general act part.** It reads the form of each line and returns one event for each requested form. Its version changes.
- **The NodeKit harness.** `NodeKitEnvironment` takes `forms`, not `form`, and plays the acts in the stated order. `play` passes both.

## Open questions

- One order field in the meta of each event, or one merged list of acts on one event.
- A step where one form answers None (no readable answer) and the other answers a list: a valid step or an invalid step.

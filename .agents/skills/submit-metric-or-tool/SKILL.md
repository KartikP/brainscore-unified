---
name: submit-metric-or-tool
description: Add a metric (compares model responses with measured data) or a tool (observes or changes an experiment) to Brain-Score as a plugin, and prepare its pull request. Use when a user asks to submit or add a metric or a tool.
---

# Submit a metric or a tool

The template pages are [the metric template](../../../templates/new_metric/README.md) and
[the tool template](../../../templates/new_tool/README.md). How a tool works: [A new tool](../../../docs/guides/extend.md#a-new-tool).

## Before you start

Ask the user for these. Stop and ask again if one is missing; never guess one.

- The identifier, and whether it is a metric or a tool.
- A metric: what it compares, the coordinates that each assembly must carry, and the paper that defines it.
- A tool: what it observes or changes, the outputs it needs (`requested_output_channels`), and its settings.
- A known result to test against: a value from the paper, or a case with a value that can be computed by hand.

Stop when a shipped metric already does the same ([Metrics](../../../docs/guides/write_a_benchmark.md#metrics),
`brainscore.list_metrics()`) or a shipped tool does ([Tools](../../../docs/reference/tools.md)).

## Steps

1. Run `python -m brainscore.new metric <identifier>` or `python -m brainscore.new tool <identifier>`.
2. A metric: write `__call__(assembly1, assembly2) -> Score` in `metric.py`. The first argument is the model's
   response, the second the measured data. Fail with a clear error when a coordinate is missing.
3. A tool: write `on_event(event)` in `tool.py` ([event keys](../../../docs/guides/extend.md#a-new-tool)). Copy a
   payload before you keep it; never change it.

## Requirements

- Rows are paired by `stimulus_id`, never by position
  ([What nothing checks for you](../../../docs/guides/write_a_benchmark.md#what-nothing-checks-for-you)).
- A metric that splits the data states its split, and fits on other rows than it tests on.
- A tool that changes the network undoes the change when its repetition ends, also after an error
  ([Which tool changes the model](../../../docs/reference/tools.md#which-tool-changes-the-model)).
- `__init__.py` imports no heavy package; the registry key is a literal.

## Tests to write

- Keep the template tests in `test.py`. A metric: `_toy_assembly` has only `stimulus_id` on `presentation`,
  which becomes the index, so `assembly['stimulus_id']` fails. Add a second coordinate (`object_name`).
- A metric: identical inputs, unrelated inputs, rows in another order (the same score), a missing coordinate,
  and the known result.
- A tool: it loads by its identifier, and its result equals a direct computation on a small subject.

## Checks to run

```bash
python -m brainscore.lint brainscore/metrics/<name>      # or brainscore/tools/<name>
pytest brainscore/metrics/<name>/test.py                  # or brainscore/tools/<name>/test.py
pytest tests/test_package/test_plugin_registrations.py tests/test_data/test_data_packaging.py
```

## Done when

- [ ] The known result is a test, with its source in the test or the docstring.
- [ ] Each check passes, or the pull request names the one that did not run.
- [ ] No existing score moves: the change adds a plugin and edits no shipped metric or tool.

## Pull request

- Branch from `unified-model-interface-v2`; title and commits `feat(metrics): add <identifier>` or
  `feat(tools): add <identifier>`.
- Fill in `.github/pull_request_template.md`. Add: the definition and its source, the known result, and each
  check that did not run.

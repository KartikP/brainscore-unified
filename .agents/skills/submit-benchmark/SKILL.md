---
name: submit-benchmark
description: Add a benchmark to Brain-Score that reproduces a figure of its paper, with its ceiling, split and a baseline score, and prepare its pull request. Use when a user asks to submit, add or write a benchmark.
---

# Submit a benchmark

The guide is [Write a benchmark](../../../docs/guides/write_a_benchmark.md). A benchmark reads registered data;
if its data is not in Brain-Score yet, do [submit-data](../submit-data/SKILL.md) first.

## Before you start

Ask the user for these. Stop and ask again if one is missing; never guess one.

- The new benchmark identifier.
- The paper (citation from the source), and the figure or number that the benchmark reproduces.
- The registered identifiers of the measurements and of the stimulus set, or the data to add first. They can be
  the same or differ (the data template makes `<id>` and `<id>-stimuli`): read the plugin's `__init__.py`.
- What the model is asked for: the region or the behavior, the time window, the task.
- The metric, the ceiling (how the paper estimates the noise ceiling) and the split that the paper uses.

Stop when the data cannot be loaded from a registered identifier, or the paper's analysis is unclear.

## Steps

1. Run `python -m brainscore.new benchmark <identifier>`
   ([The plain path](../../../docs/guides/write_a_benchmark.md#the-plain-path)).
2. Delete `standin_data.py`. Load the measurements with `load_dataset`; take the stimulus set from their
   `attrs['stimulus_set']`, else from `load_stimulus_set` with its registered identifier. Never import a data
   plugin module.
3. In `benchmark.py`, set `requested_output_channels`, the time window, the metric
   ([Metrics](../../../docs/guides/write_a_benchmark.md#metrics)) and the ceiling; build the score with
   `benchmark_score`.
4. A second setting is a variant: one more registry line
   ([Variants](../../../docs/guides/write_a_benchmark.md#variants)).

## Requirements

- From the packaged data alone, reproduce one figure of the paper. Give the published value, the reproduced
  value and the difference. If they do not agree, say so; never change the data or the metric to agree.
- Fit on other stimuli than you test on. Say which split, and why it is the paper's split.
- Give the ceiling and how it is made. Until it exists, keep `not_estimated(reference)`.
- Score the null model of the [Checklist](../../../docs/guides/write_a_benchmark.md#checklist) and give its
  score as the baseline.
- Existing scores do not move. A change of the science is a new version of the benchmark.

## Tests to write

- Keep the template tests in `test.py`: the identifier, a score of a stand-in subject.
- Add a test of the reproduction and of the baseline, marked `pytest.mark.slow` when it needs the real data.
- More test files go beside `test.py` as `test_<topic>.py`.

## Checks to run

```bash
python -m brainscore.lint brainscore/benchmarks/<name>
pytest brainscore/benchmarks/<name> -m "not slow"
pytest tests/test_package/test_data_boundaries.py
pytest tests/test_package/test_plugin_registrations.py tests/test_data/test_data_packaging.py
```

Run the `slow` tests where the data and the null model are; say where they ran, or that they did not run.

## Done when

- [ ] The figure, the published value, the reproduced value and the difference are written down.
- [ ] The ceiling, the split and the baseline score are written down.
- [ ] Each check passes, or the pull request names the one that did not run.

## Pull request

- Branch from `unified-model-interface-v2`; title and commits `feat(benchmarks): add <identifier>`.
- Fill in `.github/pull_request_template.md`. Add: the paper, the reproduction (figure, published value,
  reproduced value), the ceiling, the split, the baseline score, and each check that did not run.

# Template: a new benchmark

This template evaluates a subject through task/recording helpers and returns a `Score`: the raw value divided by a measured ceiling, or the raw value when the ceiling is `not_estimated(reference)` (as shipped; state what the raw value is read against). Never use `Score(1.0)` to mean "no ceiling".
See `EXTENDING.md` (Seam 2) for the contract.

## Use it

1. Copy this folder to `brainscore/benchmarks/<your_name>/`.
2. Replace `standin_data.py` with your data package: `load_assembly()` (your measurements +
   stimulus_set) and `BIBTEX`. Then edit `benchmark.py`: the ceiling in `__init__`, the
   metric via `load_metric(...)`, and `__call__(subject)`.
3. Pick your benchmark identifier in the line `benchmark_registry['<your-id>'] = YourBenchmark` of `__init__.py`. Write one literal line for each identifier, in `__init__.py` only (a test checks the literal line for every plugin; the folder is imported only when your identifier is asked for). `__init__.py` imports the class from `benchmark.py`, so `benchmark.py` imports a heavy package (torch and the like) inside the function that needs it, not at its top: a whole read of the benchmark registry imports every benchmark folder.
4. Nothing else to edit: the folder registers by its presence.
5. Keep `test.py` in the folder, adapt it and run it: `pytest brainscore/benchmarks/<your_name>/test.py`. More test files for the same benchmark go beside it as `test_<topic>.py`.

## Variants

A variant of a benchmark is one more registry line: `benchmark_registry['<id>-<suffix>'] = partial(YourBenchmark, <arguments>)`. Put the arguments that make the variant in that line, for example `channels=('text',)` for a variant that sends text. The registry line names the identifier too: a class with variants takes it as an argument, `identifier='<id>-<suffix>'`, as ROAR and Algonauts2025 do, and does not build it from a table of suffixes. When an argument changes what the variant requests, the class sets `self.requested_output_channels` in `__init__` from it (an instance attribute), before `super().__init__(...)`. Do not write a subclass or another factory function that only passes arguments. Write a subclass only when it adds behavior. The identifier of a variant stays fixed once registered.

From the `templates/` folder, the template benchmark scores the template model
offline:

```python
import brainscore
import new_model, new_benchmark      # registers 'your-model' and 'your-benchmark'

score = brainscore.score('your-model', 'your-benchmark')
print(score.attrs['metric'], score.attrs['normalized'])   # linear_predictivity False (no ceiling estimated yet)
```

## The interface contract

This template records responses with `neural_response(subject, stimuli, sorted(self.requested_output_channels), time_bins=...)`, which runs a session through `subject.participate(session)`. Any `Subject` can be scored: a `BrainScoreModel`, a legacy adapter, or a subject that implements only `participate`. For behavioral tasks use `behavioral_response(subject, stimuli, task)`. Do not call `start_recording`, `start_task` or `process` directly; a session-native `Subject` does not promise them.

The benchmark keeps the table it presents as `stimulus_set` (and a behavioral task as `task`); pre-flight reads its input channels from them. It declares its requested output channels (`requested_output_channels`); set `trial_memory = 'history'` only when the subject must keep earlier trials. A benchmark whose inputs do not come from one kept table declares them in `required_input_channels`. `score()` refuses a benchmark with neither.

Before opening a pull request, go through the
[checklist of Write a benchmark](../../docs/guides/write_a_benchmark.md#checklist).

## Worked references (read these)

- `brainscore/benchmarks/roar_yeatman2021/`: behavioral (generation + readout paths).
- `brainscore/benchmarks/lahner2024/`: naturalistic fMRI encoding (temporal kit, ROI variants).
- `brainscore/benchmarks/algonauts2025/`: movie fMRI (one frame, one clip, or the clip with its sound for each scan; banded ridge).

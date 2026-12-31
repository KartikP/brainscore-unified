# How a score is made and recorded

[Score a model](../guides/score_a_model.md) gives the first score and what it means. This page gives the details: the steps inside `score`, the memory check, how each metric makes one number, and what each score records.

## The steps inside `score`

`score` takes registered names or objects that you built yourself. The two arguments also have names: `brainscore.score(model_identifier=..., benchmark_identifier=...)`. The random policy of `random_action_policy` (`brainscore.harnesses.grid_game`) takes a new generator at the start of each episode, from its seed and the first board, so each run of a subject gives the same score. A random policy of your own that keeps its random state between runs needs a new subject for each score.

1. **Compatibility check.** The channels that the subject declares are compared with what the benchmark sends and requests. A pair that does not fit gets the N/A result before any compute: `attrs['reason']` says why, and `attrs['missing_channels']` names the channels. A reason can name the registration line to add, for example `behavior_map={'behavior:choice': ('readout', 'argmax')}`. See [Core concepts, section 6](../concepts.md#6-compatibility).
2. **Memory check.** One stimulus runs, to estimate the memory that the full benchmark needs. See [Memory check](#memory-check).
3. **The benchmark runs** the subject through sessions and returns a `Score`. Three cases give no score:
   - A subject that refuses a session when it starts raises `ExecutionNotFeasibleError`. For example, it cannot give the requested outputs together, or it has no part for the task. The pair passed the declared check, so the declarations do not yet state that limit. On an old benchmark, a refusal before any input reached the subject is N/A, with the refusal as the reason; a refusal after an input is an error.
   - A malformed declaration raises `ValueError`.
   - A benchmark that leaves an intervention active on the subject makes `score` fail.

A benchmark with no ceiling has `normalized` `False`: `attrs['ceiling']` is NaN with the status `'not_estimated'` ([What a ceiling states](#what-a-ceiling-states)).

### A model or benchmark that cannot load here

`brainscore.LoadError` is the one error for "this cannot load here". Its message says what is absent, where it is expected, and the next command. Absent local data (`LocalDataMissing`) and a checkpoint that needs a download (`ModelDownloadRequired`) are kinds of it. They are also a `FileNotFoundError` and a `RuntimeError`, so older `except` lines still catch them. A large checkpoint stops before the download ([Large model downloads](model_downloads.md)); private data is refused ([Data](../guides/data.md)). To go on with the next pair, catch `LoadError`:

```python
import brainscore

scores = {}
for model in ['chance-baseline']:
    try:
        scores[model] = brainscore.score(model, 'my-benchmark-that-is-not-here')
    # KeyError: an identifier that is not registered
    except (brainscore.LoadError, KeyError) as error:
        print(f'{model}: skipped: {error}')
```

## How the number is made from raw and ceiling

| Kind of benchmark | Formula |
| --- | --- |
| Brain-Score 2.0 vision, neural (MajajHong2015 and others) | `raw ** 2 / ceiling`: `raw` is a correlation and `ceiling` the split-half reliability. The RDM benchmarks use `raw / ceiling`. |
| Brain-Score 2.0 language | `raw / ceiling`, limited to 0 to 1. |
| This package (`benchmark_score`) | `raw / ceiling`, which can exceed 1, or `raw` with no ceiling. Right for an accuracy against people. |
| This package, a correlation with a reliability ceiling | `sign(raw) * raw ** 2 / ceiling`, given to `benchmark_score` as `value=`: `raw` is a correlation and `ceiling` a reliability, from `across_trial_variance`. r squared and a reliability are both shares of variance. It is the Brain-Score 2.0 formula with the sign kept. |
| This package, voxel benchmarks | `sign(m) * m ** 2 / C` for each participant, then a mean (below). |

The number of a correlation is a share of variance, so 0.25 here is 0.5 in a paper that divides r by the square root of the reliability.

### What a ceiling states

`attrs['ceiling'].attrs` says what the ceiling is:

| Field | Values |
| --- | --- |
| `status` | `'unbiased'`: a reliability, from repetitions under equal conditions. `'lower_bound'`: a reliability, from participants; they differ in their signal too, so the true ceiling is at or above it. `'reference'`: a number that is no reliability, such as the accuracy of people; a model can be above it. `'not_estimated'`: there is no ceiling. |
| `estimator` | How a reliability was estimated: `'across_trial_variance'` on the benchmarks of this package. |
| `trials` | What a trial is, on a reliability: `'repetition'` or `'participant'`. |
| `reference` | What the number (`'reference'`) or the raw value (`'not_estimated'`) is read against. |

`across_trial_variance` compares the variance across the trials of a row with the variance of their mean across the rows: `F = max(0, 1 - noise / (n * total))`, with n trials (Maier et al. 2026, without the square root).

With a ceiling that is a `lower_bound`, the score states an `interval`: the lowest and the highest value that the true ceiling allows, from the value with this ceiling to the value with a ceiling of 1. The end on the side of this ceiling stops at 1. The number of the score is not cut, so it can be above the interval. No other ceiling gives an interval.

`score` states in the same fields what the ceiling of a Brain-Score 2.0 benchmark is, where the estimator is known, and changes no value. A reliability has `status`, `estimator` and `trials`: `split_half` (repetitions, with the Spearman-Brown step) or `leave_one_out_prediction` (each participant predicted from the others, a `lower_bound`). The ceiling of an RDM benchmark is no reliability: it has the status `reference` and a `reference` that says what the number is (the RDM of each participant against the mean RDM of all participants, that participant included). Such a score has no `interval`.

## Memory check

- Pass `check_mem=False` to `score` to skip it.
- Every score that runs records the result in `attrs['memory_check']`: `'estimated'`, or `'not run: <reason>'`. An N/A result has none.
- The probe needs a neural region. If the benchmark names no `neural:<region>` output, no `region` and no feature width, there is no estimate. One line says so, and memory is not guarded for the run. To estimate anyway, declare the width: `check_memory(model, benchmark, feature_dim=...)`, or `feature_width` in the benchmark's execution plan.
- If the probe fails, one line gives its error.
- A model that loads a large checkpoint compares its stated size with the memory of the machine, also when the checkpoint is cached. A size above the total of host and GPU memory, or above the free memory, gives a warning.
- It is a refusal (`brainscore_core.memory.MemoryError`) only for a model whose code states `loaded_as_stored=True`: it loads the whole checkpoint at its stored precision, with no conversion and no offload to the disk (`vjepa2-vitl`, `vjepa2-vitl-16f`). A model that converts its weights, for example to float16, can need less memory than its download.
- On Apple computers the GPU uses the host memory, so that memory counts once.
- If the GPU runs out of memory during the run, `score` raises the same `brainscore_core.memory.MemoryError`, with the next step. It is not the built-in `MemoryError` of Python.
- A benchmark that you call directly (`benchmark(model)`, without `score`) gets no memory check. Call `check_memory(model, benchmark)` from `brainscore_core.memory` first.

## How a regression metric makes one number

The shipped regression metrics are `pls`, `ridge`, `linear_predictivity` and `neuron_to_neuron`. In each split, they fit the model units to each measured unit on the training stimuli. They correlate the prediction with the measured unit on the test stimuli (Pearson r).

- For each split, they take the median r over the measured units. The number is the mean of these medians over the splits (10 by default).
- `score.attrs['raw'].attrs['raw']` holds every r (`split` by `neuroid`). `score.attrs['raw'].attrs['error']` is the standard error of the mean over the splits.
- `neuron_to_neuron` predicts each measured unit with the one model unit that correlates best on the training stimuli.
- The `_split` forms (`pls_split` and the others) have one split that you give, and take the median over the units.

## How a voxel benchmark makes one number

Nine benchmarks predict many targets: voxels, vertices, parcels or sensors. Each correlates the prediction of each target with the measured responses on held-out rows. All but Algonauts2027 take the median r over the targets that count: a finite r and, where a reliability is given, a finite reliability. A target with a reliability of 0 stays in both medians: the reliability comes from the scored rows, so it selects no target. With a ceiling, a value is `sign(m) * m ** 2 / C`, with m that median r and C the median reliability of the same targets. Then each benchmark averages in its own way:

- Lahner2024: the data is the mean of the 10 participants. One held-out split gives one value.
- StLaurent2026: one held-out split for each participant gives one value. The number is the mean over the participants.
- Hebart2023: as StLaurent2026, over every brain-mask voxel; a voxel counts when its released test-set noise ceiling is above 10 percent and its r is finite, and its ceiling is that noise ceiling / 100, with the status `reference`.
- Allen2022, the forms with shared images: 5 folds for each participant. A value, a median r and a ceiling are made for each fold. Their means over the folds are the participant's value, median r and ceiling. The number is the mean over the participants. The forms with each participant's own images have one fit and no folds.
- Gifford2022: one held-out split. For each participant, a value is made at each time point; the participant's value is the mean over the time points. The number is the mean over the participants.
- Paugam2025: no ceiling. The participant's value is the median r over the parcels, on one held-out split of runs. The number is the mean over the participants.
- Algonauts2027: no ceiling. The participant's value is the mean r over the 1,134 parcels, on the test visits. The number is the mean over the participants.
- LeBel2023 and Algonauts2025: one participant and no ceiling. The number is the median r over the targets (vertices or parcels), on held-out folds of stories or stimuli.

`raw` and `ceiling` are means in the same way as the number, so the number is not `raw ** 2 / ceiling`. Where there is more than one participant, `attrs['per_participant']` holds each participant's values.

## The table of the units

Each benchmark that scores many brain units (all of the list above but Gifford2022, whose units are EEG sensors at time points) keeps the result of each unit in one table, `score.attrs['unit_scores']`, and the rule that makes its number from it, `score.attrs['unit_rule']`. No other attribute holds a value for each unit.

`unit_scores` is an xarray Dataset with two dimensions, `fold` and `unit`. There is one row on `unit` for each unit of each participant.

| Name | On | What it holds |
| --- | --- | --- |
| `r` | `fold`, `unit` | the held-out r of the unit, NaN where it is not defined, in the dtype the benchmark computes with |
| `ceiling` | `fold`, `unit` | the reliability of the unit, a share of variance; NaN where none is measured |
| `counted` | `fold`, `unit` | true when the unit is in the number of that fold (for example a finite r and a finite reliability) |
| `fold` | `fold` | the folds of the number: the 5 folds of the score for the Allen2022 forms with shared images, `all` for a benchmark whose number has no folds |
| `participant` | `unit` | the participant (`participant-mean` for Lahner2024, whose data is the mean of 10) |
| `space` | `unit` | the space the authors released the data in: `fsaverage`, `fsaverage5`, `schaefer1000`, `cneuromod2026` or `native-T1w` |
| `index` | `unit` | the place of the unit in its space: a vertex of both hemispheres (the left first), a parcel, or a voxel of the participant's own grid. A benchmark that scores part of a space (Lahner2024 `-visualROI`) gives the place in the full space |
| `hemisphere`, `region` | `unit` | `lh` or `rh`, and the region label of the data, where they apply |

A voxel of `native-T1w` is a place in the grid of its own participant: the same `index` in two participants is two places.

Allen2022 also keeps `per_vertex` beside this table. It holds, for each participant, the prediction, the target, the r and the reliability of each vertex, for a later score of a set of vertices with no model run. It is the one exception to the rule that a benchmark keeps the values of its units only in `unit_scores`.

`unit_rule` holds plain fields: `unit_value` (`median` or `mean` of r over the counted units of one participant in one fold), `ceiling` (`none`, the median of the same units, or one number for the benchmark in `ceiling_value`), `normalization` (`none`, or `sign(m) * m * m / C` and `sign(m) * pow(m, 2) / C`: one formula, two ways to compute the square that can differ in the last bit), `folds` (the mean over the folds) and `participants` (the mean over the participants). A benchmark gives the rule as a mapping of the first four fields (`unit_value` required; the others where they apply); `VoxelBenchmark` and `benchmark_score` check it and add the last two. A benchmark gives the rows as plain values: `benchmark_score(unit_scores=...)` takes one mapping of `participant`, `r`, `counted`, `space`, `index` (and `ceiling`, `fold`, `hemisphere`, `region` where they apply) or a list of them, and `VoxelBenchmark` the same fields but `participant` from its `units` part. Every score with a table is built by `benchmark_score`, which refuses a table that does not fit its rule: other variables or coordinates, a value of another shape or type (nothing is broadcast or rounded), a participant with a fold in which no unit counts, or, for a rule that normalizes by the median ceiling, a counted unit without a finite ceiling.

`region_score(score, mask=None)` (`brainscore.benchmarks`) applies the rule to the table. With no mask it gives the number of the score, to the bit; each benchmark has a test for this. With a mask it gives a region score: the same rule on fewer units. A mask is a boolean array with one value for each row, or a mapping of a coordinate to a value or a list of values:

```python
import brainscore
from brainscore.benchmarks import region_score

score = brainscore.score('resnet-50-robust', 'Allen2022-fMRI-nsd-cortex-shared515')
region_score(score)                                           # the number of the score
region_score(score, {'region': 'V1'})                         # the vertices of V1 of each participant
region_score(score, {'participant': 'subj01', 'hemisphere': 'lh'})
```

A participant with no selected unit is left out. A selection that has units of a participant but none that counts in a fold is an error. The table rides in the attributes: a pickle of the score keeps it. Arithmetic on a score (`Score.sel`, `mean`) can drop the attributes; read the table from the score that the benchmark returned.

## The record of a direct score

A score of a model that predicts brain units itself (the trait `units:<space>`, [A model that predicts brain units](../guides/whole_brain.md#a-model-that-predicts-brain-units)) states `score.attrs['neural_response']`, a mapping of plain values:

| Field | Value |
| --- | --- |
| `format` | the requested output, for example `neural:IT` |
| `method` | `direct`: the prediction itself, no fit |
| `space` | the space of the prediction |
| `index_map` | `None` when the prediction is in the space of the data; else the sentence of the exact map (fsaverage5 into fsaverage) |
| `participant_heads` | `group` (one prediction, compared with each participant) or `own` (one head for each participant) |
| `time`, `training_data` | the two sentences of the model |
| `null_raw` | the raw value with the held-out stimulus rows of the prediction permuted among themselves (seed 0), so that each stimulus gets the prediction of another: near 0 shows that the score depends on which stimulus each prediction belongs to |
| `null_raw_reason` | `None`, or why the null could not be computed (then `null_raw` is `None`; the score stands) |

`unit_scores` and `unit_rule` are the same as for a fitted score, so `region_score(score) == float(score)` holds. A fitted score has no `neural_response`. `score()` gives N/A, before any compute, for a subject with a `units:` trait on a benchmark that has no direct step for its space.

## How a score was produced

Every score that `score` computes names the pair and its check: `model_identifier`, `benchmark_identifier`, `entry_point`, `compatibility`, `requested_outputs`, `subject_traits` and `trial_memory`. It also records how it was made. An N/A result made before any compute names only the pair, with `status`, `reason` and `missing_channels`, and has none of the attributes below:

| Attribute | What it holds |
| --- | --- |
| `delivery` | `'listed'` when the sessions sent a list known before the run, `'stream'` when they sent one event at a time, both as a tuple, or None when no session answered. |
| `regions_per_pass` | The `BRAINSCORE_REGIONS_PER_PASS` setting of the sessions. |
| `software` | The versions of python, numpy, torch, transformers, scikit-learn, xarray and the four Brain-Score packages, and the three entries below. |
| `software['environment_fingerprint']` | A hash of the Python version, the platform and each installed package that an import can use, with its version and, where the installer recorded it, its commit or editable location. `'unavailable: <reason>'` when package metadata cannot be read. |
| `software['accelerator']` | The device that torch can use. |
| `software['math_threads']` | The thread counts of torch and of each BLAS or OpenMP pool, as a sorted string such as `'openblas=16,openmp=8,torch=8'`. `'not stated'` for a part that cannot be read. |
| `code_commits` | The commit of each imported Brain-Score package, from git or from a `COMMIT` file in an archive. `'not imported'` for a package that the run did not import; None when the commit is unknown. |
| `provenance` | For each subject that took part: the parts that its sessions used and what each part states about itself (settings fingerprint; for a hosted API its provider, model and generation settings; where its parameters are, their dtypes, batch size), and the activation store state. `'not stated'` where a part cannot say; `parts: 'not stated'` for a subject that states no parts. |

The fingerprint reads the `sys.path` entries known at start: the `PYTHONPATH` entries, the site-packages folders, the user site and the folders that their `.pth` files name. The first entry of a name counts. These settings can change the last digits of a score.

## Comparing two scores

Compare two scores bit for bit only when all of these are true:

- their `environment_fingerprint` values are equal and not unavailable;
- their `accelerator` values are equal and stated;
- their `math_threads` values are equal and stated (the default follows the CPU count, and the count changes the last digits);
- every entry of `code_commits` is known (not None) and equal. `'not imported'` is equal only to `'not imported'`.

Otherwise compare them within the benchmark's stated tolerance; a missing commit is never equality. `bit_for_bit_differences(first, second, commits_left_out=...)` in `brainscore_core.environment_check` applies this rule to two score `attrs`. It gives one sentence for each entry that differs or is not stated; an empty tuple means that you can compare the scores bit for bit. `commits_left_out` names packages whose commits it leaves out. Equal fingerprints do not prove that every imported file is equal: a module with no package metadata that shadows an installed package is not in the fingerprint.

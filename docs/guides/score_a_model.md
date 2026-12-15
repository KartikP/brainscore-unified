# Score a model

Run the first score below, then read [What the number means](#what-the-number-means).

## A first score, with no download

`GridGame-reach-5x5` is a closed-loop benchmark. The subject moves on a 5 x 5 grid to reach a goal, on 15 boards that the benchmark makes from fixed seeds. It needs no data file and no model weights, so it runs on any machine in a few seconds. `GridGame-reach-5x5-text` is the same game with the board as text. It has no measured brain or behavior data: the score is the success rate divided by that of a greedy oracle (the ceiling). It shows the scoring path, not alignment with the brain.

A subject that moves at random is the floor of this benchmark:

```python
import brainscore
from brainscore import BrainScoreModel
from brainscore.harnesses.grid_game import random_action_policy

# Subject with a random-move policy; it takes the rows of the picture board
# (the frame and the legal moves)
subject = BrainScoreModel(identifier='random-moves',
                          policy=random_action_policy(seed=0),
                          policy_in_channels=('observation', 'vision:image'))
score = brainscore.score(subject, 'GridGame-reach-5x5')
print(float(score), score.attrs['success_rate'],
      score.attrs['random_floor'])
# 0.5333333333333333 0.5333333333333333 0.3711111111111112
```

This random subject (seed 0) reaches the goal on more boards than the floor. The floor is the mean success rate of 30 random seeds; one seed gives 0.2 to 0.6. Score another seed and the score moves; the floor does not. A subject with no `policy` part, such as `chance-baseline`, does not give the `motor` output, so this pair is N/A.

## What the number means

`brainscore.score(model, benchmark)` returns a `Score`. `float(score)` is the number. Its `attrs` say what it is:

| Attribute | Meaning |
| --- | --- |
| `raw` | The metric value: how close the model came to the data, before any ceiling. |
| `ceiling` | How well the data can be predicted at all, for example from the agreement of two halves of the data. A `Score`. |
| `normalized` | `True`: the number is `raw` divided by the measured ceiling, and it can exceed 1. `False`: no ceiling was measured, and the number is `raw`. Then `attrs['ceiling']` is NaN with the status `'not_estimated'`, and `attrs['reference']` says what the raw value is read against. |
| `status` | Only on a pair that does not fit (N/A). The number is then NaN, never zero. `attrs['status']` is `'N/A'`, `attrs['reason']` says why, and `attrs['missing_channels']` names the channels. A score that ran has no `status`. |

**What to do with an N/A.** Read `attrs['missing_channels']`:

- A missing input: the benchmark sends something the model does not read. Choose a benchmark that sends an input of the model, or give the model a wrapper for that input.
- A missing output: the model has no part that gives it. Add the part: a region in `region_layer_map`, an `answer` or `reply` part, or a `policy`.
- A reason that names a registration line, because a part of a `BrainScoreModel` can derive the missing answer format (for example `behavior_map={'behavior:choice': ('readout', 'argmax')}`): add that line to the model.

**How a regression metric makes one number.** The shipped regression metrics are `pls`, `ridge`, `linear_predictivity` and `neuron_to_neuron`. In each split, they fit the model units to each measured unit on the training stimuli. They correlate the prediction with the measured unit on the test stimuli (Pearson r).

- For each split, they take the median r over the measured units. The number is the mean of these medians over the splits (10 by default).
- `score.attrs['raw'].attrs['raw']` holds every r (`split` by `neuroid`). `score.attrs['raw'].attrs['error']` is the standard error of the mean over the splits.
- `neuron_to_neuron` predicts each measured unit with the one model unit that correlates best on the training stimuli.
- The `_split` forms (`pls_split` and the others) have one split that you give, and take the median over the units.

**How a voxel benchmark makes one number.** Five benchmarks predict many targets: voxels, vertices, parcels or sensors. Each correlates the prediction of each target with the measured responses on held-out rows. It takes the median r over the targets that count: a finite r and, where a reliability is given, a reliability above 0. With a ceiling, a value is `sign(m) * m ** 2 / C`, with m that median r and C the median reliability of the same targets. Then each benchmark averages in its own way:

- Lahner2024: the data is the mean of the 10 participants. One held-out split gives one value.
- StLaurent2026: one held-out split for each participant gives one value. The number is the mean over the participants.
- Allen2022, the forms with shared images: 5 folds for each participant. A value, a median r and a ceiling are made for each fold. Their means over the folds are the participant's value, median r and ceiling. The number is the mean over the participants. The forms with each participant's own images have one fit and no folds.
- Gifford2022: one held-out split. For each participant, a value is made at each time point; the participant's value is the mean over the time points. The number is the mean over the participants.
- Paugam2025: no ceiling. The participant's value is the median r over the parcels, on one held-out split of runs. The number is the mean over the participants.

`raw` and `ceiling` are means in the same way as the number, so the number is not `raw ** 2 / ceiling`. `attrs['per_participant']` holds each participant's values.

**When two scores cannot be compared.** A raw score and a normalized score are not on one scale. Two benchmarks have other data, units, splits and ceilings, so their numbers are not on one scale either. Before you interpret a score, compare it with a **null baseline** that fits the benchmark:

- a random policy for a closed-loop benchmark (above);
- `random-vit-b-32` for image or text benchmarks: CLIP ViT-B/32 with random weights (it downloads the CLIP configuration and processor);
- `chance-baseline` for a choice task (`behavior`, `behavior:choice`, `behavior:probabilities`).

[Lesson 5](../../notebooks/lessons/05_layers_and_regions.ipynb) shows why. Scores of one pair from two runs can differ in the last digits. [How a score was produced](#how-a-score-was-produced) says when they must be equal.

## A model on brain data

This example downloads the CLIP weights and the public MajajHong2015 data (no credentials needed). A full run is slow on a laptop. [Laptop](laptop.md) gives the measured time and memory of pairs on a machine with 16 GB and no GPU:

```python
import brainscore

# macaque IT recordings
score = brainscore.score('clip-vit-b-32', 'MajajHong2015public.IT-pls')
print(float(score), score.attrs.get('raw'))
```

The `Yeatman2021` behavior benchmarks need hosted files that are for the Brain-Score organization only, and they have no local build. [Data](data.md#datasets-in-the-unified-package) says for each data set whether a user without access can load it or build it.

`score` takes registered names or objects that you built yourself. The two arguments also have names: `brainscore.score(model_identifier=..., benchmark_identifier=...)`. The random policy keeps its random state between runs, so build a new subject for a new score:

```python
benchmark = brainscore.load_benchmark('GridGame-reach-5x5')
# a new subject
subject = BrainScoreModel(identifier='random-moves',
                          policy=random_action_policy(seed=0),
                          policy_in_channels=('observation', 'vision:image'))
score = brainscore.score(subject, benchmark)
```

## What happens in `score`

1. **Compatibility check.** The channels that the subject declares are compared with what the benchmark sends and requests. A pair that does not fit gets the N/A result before any compute ([What to do with an N/A](#what-the-number-means)). See [Core concepts, section 6](../02_core_concepts.md#6-compatibility).
2. **Memory check.** One stimulus runs, to estimate the memory that the full benchmark needs. See [Memory check](#memory-check).
3. **The benchmark runs** the subject through sessions and returns a `Score`. Three cases give no score:
   - A subject that refuses a session when it starts raises `ExecutionNotFeasibleError`. For example, it cannot give the requested outputs together, or it has no part for the task. The pair passed the declared check, so the declarations do not yet state that limit. On an old benchmark, a refusal before any input reached the subject is N/A, with the refusal as the reason; a refusal after an input is an error.
   - A malformed declaration raises `ValueError`.
   - A benchmark that leaves an intervention active on the subject makes `score` fail.

### Memory check

- Pass `check_mem=False` to `score` to skip it.
- Every score of a pair that runs records the result in `attrs['memory_check']`: `'estimated'`, or `'not run: <reason>'`. An N/A result stops before the check and has no `memory_check`.
- The probe needs a neural region. If the benchmark names no `neural:<region>` output, no `region` and no feature width, there is no estimate. One line says so, and memory is not guarded for the run. To estimate anyway, declare the width: `check_memory(model, benchmark, feature_dim=...)`, or `feature_width` in the benchmark's execution plan.
- If the probe fails, one line gives its error.
- A model that loads a large checkpoint compares its stated size with the memory of the machine, also when the checkpoint is cached. A size above the total of host and GPU memory, or above the free memory, gives a warning.
- It is a refusal (`brainscore_core.memory.MemoryError`) only for a model whose code states `loaded_as_stored=True`: it loads the whole checkpoint at its stored precision, with no conversion and no offload to the disk (`vjepa2-vitl`, `vjepa2-vitl-16f`). A model that converts its weights, for example to float16, can need less memory than its download.
- On Apple computers the GPU uses the host memory, so that memory counts once.
- If the GPU runs out of memory during the run, `score` raises the same `MemoryError`, with the next step.
- A benchmark that you call directly (`benchmark(model)`, without `score`) gets no memory check. Call `check_memory(model, benchmark)` from `brainscore_core.memory` first.

## Find models and benchmarks

```python
# identifier and source (unified, vision or language)
brainscore.list_models()
brainscore.list_benchmarks()
```

These list every model identifier and benchmark identifier that `load_model` and `load_benchmark` can find, in the unified, vision and language codebases. A list downloads nothing and imports no plugin.

## Downloads and runtime

The first run downloads model weights and benchmark data.

- Hosted data comes from Amazon S3. Brain-Score first tries your AWS credentials, from the places boto3 reads (`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, or `aws configure`), then an anonymous request.
- Public files (for example `MajajHong2015public`) need no credentials. A refused request (403, with or without credentials) means that the file is private.
- A load of a private file fails with `brainscore.LoadError`. It names the part that was refused (the stimulus set, or the neural or behavioral data). It gives the command that builds the file locally from the source (`python -m brainscore.data package <data identifier>`), or says that there is no local build.
- Large checkpoints stop before the download and give their size. Set `BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1` to allow them.
- Full benchmark runs of large models need a GPU machine.

## A model or benchmark that cannot load here

`brainscore.LoadError` is the one error for "this cannot load here". Its message says what is absent, where it is expected, and the next command. Absent local data (`LocalDataMissing`) and a checkpoint that needs a download (`ModelDownloadRequired`) are kinds of it. They are also a `FileNotFoundError` and a `RuntimeError`, so older `except` lines still catch them. To go on with the next pair, catch `LoadError`:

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

## How a score was produced

Every score from `score` names the pair and its check: `model_identifier`, `benchmark_identifier`, `entry_point`, `compatibility`, `requested_outputs`, `subject_traits` and `trial_memory`. It also records how it was made:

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

**Comparing two scores.** Compare two scores bit for bit only when all of these are true:

- their `environment_fingerprint` values are equal and not unavailable;
- their `accelerator` values are equal and stated;
- their `math_threads` values are equal and stated (the default follows the CPU count, and the count changes the last digits);
- every entry of `code_commits` is known (not None) and equal. `'not imported'` is equal only to `'not imported'`.

Otherwise compare them within the benchmark's stated tolerance; a missing commit is never equality. `bit_for_bit_comparable(first, second, commits_left_out=...)` in `brainscore_core.environment_check` applies this rule to two score `attrs`. `commits_left_out` names packages whose commits it does not compare, for a caller that compares them itself. Equal fingerprints do not prove that every imported file is equal: a module with no package metadata that shadows an installed package is not in the fingerprint.

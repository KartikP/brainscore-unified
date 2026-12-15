# Score a model

## A first score, with no download

`GridGame-reach-5x5` is a closed-loop benchmark: the subject moves on a 5 x 5 grid to
reach a goal, on 15 boards that the benchmark generates from fixed seeds. It needs no
data file and no model weights, so it runs on any machine in a few seconds. `GridGame-reach-5x5-text` is the same game with the board as text. It has no
measured brain or behavior data: the score is the success rate divided by that of a
greedy oracle (the ceiling). It shows the scoring path, not alignment with the brain.

A subject that moves at random is the floor of this benchmark:

```python
import brainscore
from brainscore import BrainScoreModel
from brainscore.harnesses.grid_game import random_action_policy

# Subject with a random-move policy; it takes the rows of the picture board (the frame and the legal moves)
subject = BrainScoreModel(identifier='random-moves', policy=random_action_policy(seed=0),
                          policy_in_channels=('observation', 'vision:image'))
score = brainscore.score(subject, 'GridGame-reach-5x5')
print(float(score), score.attrs['success_rate'], score.attrs['random_floor'])
# 0.5333333333333333 0.5333333333333333 0.3711111111111112
```

This random subject (seed 0) reaches the goal on more boards than the floor, which is the
mean success rate of 30 random seeds (one seed gives 0.2 to 0.6). Score a different seed and
the score moves; the floor does not. A subject with no `policy` part,
such as `chance-baseline`, does not give the `motor` output, so this pair is N/A.

## A model on brain data

This example downloads the CLIP weights and the public MajajHong2015 data (no credentials
needed), and a full run is slow on a laptop. [Laptop](laptop.md) gives the measured time and memory of pairs on a
machine with 16 GB and no GPU:

```python
import brainscore

score = brainscore.score('clip-vit-b-32', 'MajajHong2015public.IT-pls')  # macaque IT recordings
print(float(score), score.attrs.get('raw'))
```

The `Yeatman2021` behavior benchmarks need hosted files that are for the Brain-Score organization only, and they have no local build; [Data](data.md#datasets-in-the-unified-package) states for each data set whether a user without access can load it or build it.

`score` accepts registered names or objects you built yourself. The random policy
keeps its random state between runs, so build a new subject for a new score:

```python
benchmark = brainscore.load_benchmark('GridGame-reach-5x5')
subject = BrainScoreModel(identifier='random-moves', policy=random_action_policy(seed=0),  # a new subject
                          policy_in_channels=('observation', 'vision:image'))
score = brainscore.score(subject, benchmark)
```

The two arguments also have names: `brainscore.score(model_identifier=..., benchmark_identifier=...)`
takes the same registered names or objects.

What happens:

1. **Compatibility check.** The subject's declared channels are compared with what the benchmark provides and requests. For an incompatible pair, known from the declarations, `score` returns the N/A result before any compute: the value is NaN (never zero), `attrs['status']` is `'N/A'`, `attrs['reason']` says why and `attrs['missing_channels']` names the channels. When a `BrainScoreModel` has a wired part that derives a missing answer format, the reason also names the registration line to write (for example `behavior_map={'behavior:choice': ('readout', 'argmax')}`). See [Core concepts, section 6](../02_core_concepts.md#6-compatibility).
2. **Memory check.** One stimulus is run to estimate the memory the full benchmark needs. Pass `check_mem=False` to skip it. When no neural region is available for that probe (the benchmark names no `neural:<region>` output and no `region`, and no feature width is declared), the estimate is not made: one line says so and that memory is not guarded for the run. To estimate anyway, declare the width: `check_memory(model, benchmark, feature_dim=...)` or `feature_width` in the benchmark's execution plan. When the probe itself fails, one line gives its error. Every score of a pair that runs records the outcome in `attrs['memory_check']`: `'estimated'`, or `'not run: <reason>'`. An N/A result stops before the memory check and has no `memory_check`. Before that, when a model loads a large checkpoint, its stated size is compared with the memory of the machine, also when the checkpoint is cached: a size larger than the total of host and GPU memory, or than the free memory, is a warning. It is a refusal (`brainscore_core.memory.MemoryError`) only for a model whose code states `loaded_as_stored=True`: it loads the complete checkpoint at its stored precision, with no conversion and no offload to the disk (`vjepa2-vitl`, `vjepa2-vitl-16f`). A model that converts its weights, for example to float16, can need less memory than its download. On Apple computers the GPU uses the host memory, so that memory counts once. When the GPU runs out of memory during the run, `score` raises the same `MemoryError` with the next step, from the error of torch. A benchmark that you call directly (`benchmark(model)`, without `score`) gets no memory check: call `check_memory(model, benchmark)` from `brainscore_core.memory` first.
3. **The benchmark runs** the subject through sessions and returns a `Score`. A subject that refuses a session when it starts (it cannot answer the requested outputs together, or has no part for the task) raises `ExecutionNotFeasibleError`: the pair passed the declared check, so the declarations do not yet express that limit, and there is no result. On an old benchmark, a refusal before any input reached the subject is N/A, with the refusal as the reason; a refusal after an input is an error. A malformed declaration also raises (`ValueError`). If the benchmark leaves an intervention active on the subject, `score` fails.

Every unified benchmark score carries the same attributes: `raw` (the metric value before any ceiling normalization), `ceiling` (the reference, a `Score`), `normalized` (whether the score is `raw` divided by a measured ceiling; when it is `False` the score is the raw value, and the ceiling is NaN with `attrs['status'] == 'not_estimated'`), `metric`, `benchmark_version`, `benchmark_identifier` and `compatibility`. A raw score and a normalized score are not on one scale.

Every score from `score` also records how it was produced: `delivery` (`'listed'` when the sessions sent a list known up front, `'stream'` when they sent one event at a time, both as a tuple, or None when no session answered), `regions_per_pass` (the `BRAINSCORE_REGIONS_PER_PASS` setting the sessions ran under), `software` (the versions of python, numpy, torch, transformers, scikit-learn, xarray and the four Brain-Score packages; `environment_fingerprint`, a hash of the Python version, the platform and each installed package an import uses (the `sys.path` entries known at start: the `PYTHONPATH` entries, the site-packages folders, the user site and the folders their `.pth` files name; the first entry of a name counts) with its version and, where the installer recorded it, its repository commit or editable location, or `'unavailable: <reason>'` when package metadata cannot be read; `accelerator`, the device torch can use; and `math_threads`, the thread counts of torch and of each BLAS or OpenMP pool that `threadpoolctl` reports, as a sorted string such as `'openblas=16,openmp=8,torch=8'`, with `'not stated'` for a part that cannot be read) and `code_commits` (the commit of each imported Brain-Score package's checkout, from git or from a `COMMIT` file in an archive; `'not imported'` for a package the run did not import; None when the commit of an imported package is unknown). These settings can change the last digits of a score.

`provenance` lists, for each subject that took part, the parts its sessions used and what each part states about itself (settings fingerprint, or for a hosted model API its provider, model and generation settings; where its parameters are, their dtypes, batch size; `'not stated'` where a part cannot say), and the activation store state. A subject that states no parts has `parts: 'not stated'`.

**Comparing two scores.** Two scores may be compared bit for bit only when their `environment_fingerprint` values are equal and not unavailable, their `accelerator` values are equal and stated, their `math_threads` records are equal and stated (the default follows the CPU count, and the count changes the last digits of a score), and every entry of `code_commits` is known (not None) and equal (`'not imported'` is a stated value: equal only to `'not imported'`). `bit_for_bit_comparable(first, second, commits_left_out=...)` in `brainscore_core.environment_check` applies this rule to two score `attrs`; `commits_left_out` names packages whose commits it does not compare, for a caller that compares them itself. Otherwise they are compared within the benchmark's stated tolerance; a missing commit is never equality. Equal fingerprints are necessary for a bit-for-bit comparison, not a proof that every imported file is equal: a module with no package metadata that shadows an installed package is not in the fingerprint.

## Find models and benchmarks

```python
brainscore.list_models()         # identifier and source (unified, vision or language)
brainscore.list_benchmarks()
```

These list every model identifier and benchmark identifier that `load_model` and `load_benchmark` can find, across the unified, vision and language codebases. Listing downloads nothing and imports no plugin.

## Downloads and runtime

The first run downloads model weights and benchmark data. Hosted data comes from Amazon S3: Brain-Score first tries your AWS credentials, from the places boto3 reads (`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, or `aws configure`), then an anonymous request. Public files (for example `MajajHong2015public`) need no credentials. The rule for a hosted file is simple: a file that the request reaches is public; a refused request (403, with or without credentials) means the file is private. A load of a private file fails with `brainscore.LoadError`, which names the part that was refused (the stimulus set, or the neural or behavioral data) and gives the command that builds it locally from the source (`python -m brainscore.data package <data identifier>`), or says that it has no local build. Large checkpoints stop before downloading and report their size; set `BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1` to allow them. Full benchmark runs of large models need a GPU machine.

## A model or benchmark that cannot load here

`brainscore.LoadError` is the one error for "this cannot load here": the message says what is absent, where it is expected and the next command. Absent local data (`LocalDataMissing`) and a checkpoint that needs a download (`ModelDownloadRequired`) are kinds of it; they are also a `FileNotFoundError` and a `RuntimeError`, so older `except` lines still catch them. To go on with the next pair, catch `LoadError`:

```python
import brainscore

scores = {}
for model in ['chance-baseline']:
    try:
        scores[model] = brainscore.score(model, 'my-benchmark-that-is-not-here')
    except (brainscore.LoadError, KeyError) as error:      # KeyError: an identifier that is not registered
        print(f'{model}: skipped: {error}')
```

## Reading a score

- **Raw** is the metric value. **Ceiled** divides by the benchmark's ceiling and can exceed 1.
- Compare a model with a **null baseline** that fits the benchmark before interpreting it: a random policy for a closed-loop benchmark (above), `random-vit-b-32` (CLIP ViT-B/32 with random weights; it downloads the CLIP configuration and processor) for image or text benchmarks, `chance-baseline` for a choice task (`behavior`, `behavior:choice`, `behavior:probabilities`). [Lesson 5](../../notebooks/lessons/05_layers_and_regions.ipynb) shows why.
- The score's `attrs` record provenance: compatibility result, behavioral path, model and benchmark identifiers, the subject's traits (`subject_traits`) and the trial memory (`trial_memory`). `requested_outputs` names the outputs the benchmark requested (a subject's `out_channels` are the outputs it can give), `model_identifier` the scored subject and `entry_point` the `score()` that made the score (`'brainscore'`, `'brainscore_vision'` or `'brainscore_language'`).

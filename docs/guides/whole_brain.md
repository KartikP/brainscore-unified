# Whole-brain benchmarks

A whole-brain benchmark asks a model to predict each measured point of the cortex (a surface vertex, a voxel or a parcel), not one region. The score is one number. Most of these benchmarks also keep the r of each point, so you can see where on the brain the model predicts well.

## The benchmarks

| Benchmark | Stimuli | Participants | Targets | Fitted on, scored on | Data |
| --- | --- | --- | --- | --- | --- |
| [`Allen2022-fMRI-nsd-cortex-shared515`](../../brainscore/benchmarks/allen2022/README.md) | natural scene images (NSD) | 8 | fsaverage vertices with a noise ceiling above 30 percent | 5 folds of the 515 shared images: 412 images, 103 images | local build, after the NSD data access form |
| `Allen2022-fMRI-nsd-cortex-shared1000` | the same | 4 | the same | 5 folds of the 1,000 shared images: 800, 200 | the same |
| `Allen2022-fMRI-nsd-cortex-full` | the same | 4 | the same | each participant's own images (about 9,000), the 1,000 shared images | the same |
| `Allen2022-fMRI-nsd-cortex-shared515-fsaverage5` | the same; a model that takes clips only sees each image as a still clip of 3 s | 8 | the vertices of `-shared515` that are fsaverage5 vertices (the first 10,242 of each hemisphere) | as `-shared515`; a model that predicts the vertices itself is not fitted | the same |
| [`StLaurent2026-fMRI-things-cortex`](../../brainscore/benchmarks/stlaurent2026/README.md) | THINGS images | 4 | cortical voxels of each participant (native space) with a noise ceiling of at least 10 percent | 576 categories, 144 other categories | local build from CNeuroMod; THINGS images under their licence |
| [`Hebart2023-fMRI-things-cortex`](../../brainscore/benchmarks/hebart2023/README.md) | THINGS images | 3 | every brain-mask voxel of each participant (native space); a voxel counts when its released test-set noise ceiling is above 10 percent and its r is finite; that noise ceiling is also its ceiling (status `reference`) | the 8,640 images shown once, the 100 test images (the mean of 12 repeats) | the public hosted copy (the default of a new installation), or a local build from OpenNeuro (CC0), which is read first when it is there; THINGS images under their licence |
| [`LeBel2023-UTS03-encoding`](../../brainscore/benchmarks/lebel2023/README.md) | 25 spoken stories | 1 | all 20,484 fsaverage5 vertices | folds of whole stories | hosted for the Brain-Score organization; else a source file that is on no public page |
| [`Lahner2024-fMRI-naturalistic`](../../brainscore/benchmarks/lahner2024/README.md) | 3-second videos (BOLD Moments) | the mean of 10 | all 20,484 fsaverage5 vertices | 933 training-set videos, 93 test-set videos | hosted for the Brain-Score organization only |
| [`Algonauts2025-friends-sub01`](../../brainscore/benchmarks/algonauts2025/README.md), `-sub02`, `-sub03`, `-sub05` | Friends episodes and films | 1 each | 1,000 Schaefer parcels | 5 folds of the stimuli | local build from the challenge data (CC0, about 140 GB) |
| [`Paugam2025-fMRI-mario-cortex`](../../brainscore/benchmarks/paugam2025/README.md) | the participant's own Super Mario Bros. play: video, frame, sound | 5 | 1,134 parcels of each participant's atlas | 395 runs, 88 other runs | local build from CNeuroMod |
| [`Algonauts2027-fMRI-mario-cortex`](../../brainscore/benchmarks/algonauts2027/README.md), `-mario3-cortex`, `-shinobi-cortex` | the participant's own play of one game | 5, 5 and 3 | 1,134 parcels | the fit visits, the test visits | local build from the challenge release |

All of them except LeBel2023, Lahner2024 and Algonauts2025 ask for `neural:cortex`. LeBel2023 asks for `neural:language_system`, Lahner2024 for `neural:IT`, and Algonauts2025 for `neural:V1`, `neural:V4` and `neural:IT`: each benchmark predicts all its targets from the layers of those regions. [Data](data.md#plugins-that-need-access) says how to get each data set.

## Score a model

```python
import brainscore

score = brainscore.score('resnet-50-robust', 'Allen2022-fMRI-nsd-cortex-shared515')
print(float(score), score.attrs['per_participant']['subj01']['value'])
```

A model takes part when its `region_layer_map` has a `cortex` line. The line names as many layers as you want; the fit gives each layer its own weight (one band for each layer):

```python
from brainscore import BrainScoreModel, CompositeSelector

LAYERS = ['layer1.2', 'layer2.3', 'layer3.5', 'layer4.2']
region_layer_map = {
    'IT': 'layer4.0',
    'cortex': CompositeSelector(tuple((layer, None) for layer in LAYERS)),   # None: every unit of the layer
}
```

Without the line, the pair is not applicable (N/A) and nothing runs. These fits need the package `himalaya`, which the install includes.

## Read the score

Each benchmark correlates its prediction of each target with the measured responses on held-out stimuli. StLaurent2026, Hebart2023, Paugam2025, LeBel2023, Algonauts2025 and the Allen2022 form with each participant's own images then take the median r over the targets of each participant, and the mean over the participants. Lahner2024 first averages the responses of its 10 participants, then makes one fit and takes one median. With a ceiling, the value is the squared median r (with its sign) over the median reliability of the same targets. The Allen2022 forms with shared images make a value for each of the 5 folds, then take their mean. Algonauts2027 takes the mean r over the parcels, not the median. [How a voxel benchmark makes one number](../reference/scores.md#how-a-voxel-benchmark-makes-one-number) gives the steps of each benchmark.

- Allen2022, StLaurent2026, Hebart2023, Paugam2025 and Algonauts2027 keep each participant's numbers in `score.attrs['per_participant']`: the counts, the median r (`mean_r` for Algonauts2027) and, only with a ceiling, the `value`.
- Every one of them keeps the r of each unit in `score.attrs['unit_scores']`, and the rule of its number in `score.attrs['unit_rule']` ([See it on the brain](#see-it-on-the-brain)).
- The benchmarks with no ceiling (LeBel2023, Lahner2024 without `-visualROI`, Algonauts2025, Paugam2025, Algonauts2027) give a raw r. Compare it with a null model on the same benchmark, not with a ceiling-normalized score.
- Allen2022 also states the value of each region of the cortex (`region_values`) and the mean weight of each layer in each region (`region_band_weights`).

## See it on the brain

Each of these benchmarks keeps the r of each target in one table, `score.attrs['unit_scores']`, with one row for each unit of each participant: `r`, `ceiling`, `counted`, and the place of the unit (`participant`, `space`, `index`, and `hemisphere` and `region` where they apply). [The table of the units](../reference/scores.md#the-table-of-the-units) describes it.

| Benchmark | `space` of the table | `index` | Draw with |
| --- | --- | --- | --- |
| Allen2022 | `fsaverage` | a vertex of both hemispheres, the left first (`-fsaverage5`: only the fsaverage5 vertices, at their fsaverage numbers); one row of `r` for each of the 5 folds of the score | `vertex_surface_map(score, participant=..., resolution='fsaverage')` |
| StLaurent2026 | `native-T1w` | a voxel of the participant's own grid | no surface function |
| Hebart2023 | `native-T1w` | the authors' `voxel_id` of each brain-mask voxel; every voxel is a row, counted or not | no surface function; `nilearn.masking.unmask` with the participant's mask (the data README) |
| Lahner2024 | `fsaverage5` | a vertex of the 20,484; for `-visualROI` and `-auditoryROI`, only the selected vertices, at their places | `vertex_surface_map(score, resolution='fsaverage5')` |
| LeBel2023 | `fsaverage5` | a vertex of the 20,484 | `vertex_surface_map(score, resolution='fsaverage5')` |
| Algonauts2025 | `schaefer1000` | a parcel, in Schaefer order | `cortical_surface_map(score, n_parcels=1000)` |
| Paugam2025 | `cneuromod2026` | a parcel of the participant's atlas; `region` is its name | no surface function; a bar plot |
| Algonauts2027 | `cneuromod2026` | a parcel, in the column order of the data | no surface function; a bar plot |

`vertex_surface_map` and `cortical_surface_map` take the score itself: they put the r of one participant (the mean over the folds) at its places and leave the other places NaN, drawn as background. Name the participant when the score has more than one.

```python
import brainscore
from brainscore.visualization import vertex_surface_map

lahner = brainscore.score('alexnet', 'Lahner2024-fMRI-naturalistic-frames-visualROI')
vertex_surface_map(lahner, resolution='fsaverage5', hemi='left', title='held-out r', out_png='lahner_left.png')

allen = brainscore.score('resnet-50-robust', 'Allen2022-fMRI-nsd-cortex-shared515')
vertex_surface_map(allen, participant='subj01', resolution='fsaverage', hemi='left', out_png='subj01_r.png')
```

Read the rows yourself for other figures:

```python
import numpy as np

table = allen.attrs['unit_scores']
rows = table['participant'].values == 'subj01'
r = table['r'].values[:, rows].mean(axis=0)                       # the mean over the 5 folds
values = np.full(2 * 163842, np.nan)                              # NaN: not scored, drawn as background
values[table['index'].values[rows]] = r
```

`region_score` gives the number of a score from its table, or the score of the units of a region with the same rule:

```python
from brainscore.benchmarks import region_score

region_score(allen) == float(allen)                               # True, to the bit
region_score(allen, {'region': 'V1'})                             # the V1 vertices of each participant
```

- `Allen2022Cortex(identifier=..., all_vertices=True)` from `brainscore.benchmarks.allen2022.benchmark` also predicts the vertices below the noise ceiling limit, for a map of the whole cortex. The value does not change. Read the r of such a vertex, not a normalized value: its ceiling is near 0.
- `vertex_surface_map` and `cortical_surface_map` need `nilearn` (in the `[notebooks]` install). nilearn includes the fsaverage5 surface; the full fsaverage surface and the Schaefer parcels are downloaded at the first use.
- `parcel_grid_heatmap` and `network_strip` draw with matplotlib only. [Lesson 13](../../notebooks/lessons/13_a_whole_brain_benchmark.ipynb) draws measured, predicted and accuracy maps, and bars by region.

### What it looks like

`clip-vit-b-32` and the same network with random weights, `random-vit-b-32`, on `Allen2022-fMRI-nsd-cortex-shared515`, participant `subj01`. Every prediction is for an image that the fit did not see.

**One image: measured and predicted.** CLIP predicts the strong responses at the back and the side of the brain; the random network predicts only a weak version of them. The predictions have a smaller colour range than the measurement.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/whole-brain-prediction-dark.webp">
  <img src="../assets/whole-brain-prediction.webp" alt="A baseball photo, and three rows of brain maps: the measured response, the CLIP prediction and the random network prediction." width="760">
</picture>

**Accuracy by region.** CLIP keeps about the same accuracy from V1 to IT. The random network is best in V1 and loses accuracy towards IT.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/whole-brain-accuracy-dark.webp">
  <img src="../assets/whole-brain-accuracy.webp" alt="Bars of the mean held-out r in V1, V2, V3, V4 and IT. CLIP: 0.53, 0.54, 0.52, 0.52, 0.48. Random network: 0.35, 0.27, 0.22, 0.22, 0.14." width="760">
</picture>

**Which layer carries the prediction.** The fit gives each layer a weight. For CLIP, layer 5 of 12 has the largest weight in V1 to V4, and layer 8 in IT.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/whole-brain-layers-dark.webp">
  <img src="../assets/whole-brain-layers.webp" alt="Lines of the mean weight of each of the 12 layers in V1, V2, V3, V4 and IT. CLIP has its peak at layer 5 in V1 to V4 and at layer 8 in IT." width="760">
</picture>

## A model that predicts brain units

Some models predict fMRI responses themselves, for example [TRIBE v2](../../brainscore/models/tribe_v2/README.md) (`tribe-v2`, the vertices of fsaverage5). A benchmark with a direct step compares the prediction with its data unit by unit, with no fit: today the two Lahner2024 clip forms and `Allen2022-fMRI-nsd-cortex-shared515-fsaverage5`. Every other benchmark gives N/A; the fitted twin (`tribe-v2-fitted`) takes part there. Write such a model as one function with `responds_in` (`brainscore.model_helpers.direct`):

```python
from brainscore import model_registry
from brainscore.model_helpers.direct import responds_in

@responds_in('fsaverage5', identifier='my-model', regions=('IT',), inputs={'vision:video'},
             time='the delay, the reduction to one value for each stimulus, and the rows it was chosen on',
             training_data='the data sets the model was trained on')
def my_model(stimuli):
    ...    # stimuli: stimulus_id and one column for each input; return an array (rows, 20484)

model_registry['my-model'] = my_model
```

The subject states the trait `units:fsaverage5`; the benchmark matches the units by their place in the space (`space`, `index`), never by position. With `participants=(...)` the function returns one array for each participant, matched by the participant name of the data. With `environment=`, the provenance states the versions of the model's own environment. The rules:

- `time` states the delay, the reduction to one value for each stimulus, and the rows on which they were chosen: choose them on rows that the benchmark does not score. A response with a time axis is refused. Another rule is another identifier.
- `training_data` names every data set the model was trained on, also one that a benchmark scores. The score states both sentences ([The record of a direct score](../reference/scores.md#the-record-of-a-direct-score)).
- Give every unit of the space; a missing unit or head is refused. Read a part of the score with `region_score(score, mask)`.
- Register a fitted twin under a second identifier for the benchmarks with no direct step.

A `VoxelBenchmark` gets a direct step with `direct=` and `space=`, and `index` (the place of each target column in `space`) in each participant's part. A subject in fsaverage5 is also scored by a benchmark in fsaverage.

## Add your own

Build a `VoxelBenchmark` (`brainscore.benchmarks`) and give it the parts that belong to your data set. The class asks the subject for `neural:<region>`, averages the time bins, puts the rows in stimulus order, calls your parts for each participant and makes the score.

| Part | What it does |
| --- | --- |
| `stimuli()` | returns the stimulus set that every participant saw; or give `participant_stimuli(participant)` for each participant's own stimuli |
| `data(participant, stimuli)` | returns a mapping: `stimulus_id` (the stimulus of each target row), the target, what the fit needs and `facts`; or `facts` and `excluded` for a participant that does not count |
| `fit(features, layers, part)` | returns the held-out r of each target and a mapping of facts |
| `value(benchmark, r, part)` | returns the participant's value, median r, ceiling and facts. Give the ceiling as the score holds it (`score.attrs['ceiling']`, not `float(...)`), so that it keeps what it says. Value and ceiling are both `None` when no ceiling is measured |
| `stated(layers, fitted)` | returns more attributes for the score; `fitted` maps each participant to `(part, r)`, or to `(None, r)` with `participant_stimuli` (the part is freed after its value) |
| `direct(prediction, part)` with `space` (optional) | the direct step: returns the r of each target unit of a prediction that a model made itself, and a mapping of facts ([A model that predicts brain units](#a-model-that-predicts-brain-units)) |
| `units(r, part)` with `unit_rule` | returns the rows of the participant in the table of the units as a mapping of plain values: `r`, `counted` (a boolean for each unit), `space`, `index`, and `ceiling`, `fold`, `hemisphere`, `region` where they apply. `unit_rule` is a mapping of the fields of [the rule](../reference/scores.md#the-table-of-the-units): `unit_value`, and `ceiling`, `normalization`, `ceiling_value` where they apply |
| `consume` (optional) | keeps only what the fit needs of each part of a long response |

```python
import numpy as np
import pandas as pd
from brainscore.benchmarks import across_trial_variance, VoxelBenchmark, voxel_score
from brainscore.metrics.encoding import NormalEquations, cross_validated_r, grid_search, group_kfold, ridge
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

def load_my_stimuli():
    stimuli = StimulusSet(pd.read_csv('stimuli.csv'))               # columns stimulus_id and image_path
    stimuli.identifier = 'MyLab2026-images'
    stimuli.stimulus_paths = dict(zip(stimuli['stimulus_id'], stimuli['image_path']))
    return stimuli

def data(participant, stimuli):
    trials = np.load(f'{participant}.npy')                          # (stimuli, repetitions, vertices), in stimulus order
    responses = trials.mean(axis=1)                                 # the target: the mean over the repetitions
    test = np.arange(len(stimuli)) % 5 == 0                         # every fifth stimulus is held out
    return {'stimulus_id': list(stimuli['stimulus_id']), 'target': responses, 'test': test,
            'ceiling': across_trial_variance(trials[test], trials_are='repetition'),       # of the scored rows only
            'facts': {'n_vertices': responses.shape[1]}}

def fit(features, layers, part):
    penalty = grid_search([(1.0,), (100.0,), (10000.0,)], group_kfold)    # chosen on 5 inner folds
    folds = [(~part['test'], part['test'])]
    r, chosen = cross_validated_r(features, part['target'], folds, ridge(penalty, NormalEquations(shape_aware=True)),
                                  groups=np.arange(len(part['test'])))   # one group for each stimulus
    return r, {}

def value(benchmark, r, part):
    score = voxel_score(benchmark, r, part['ceiling'])             # sign(m) m^2 / C
    return float(score), float(score.attrs['raw']), score.attrs['ceiling'], {}       # the ceiling keeps what it says

def units(r, part):
    # The rows of the participant in the table of the units: each vertex of fsaverage5 (both hemispheres, the left
    # first). A vertex counts as in voxel_score: a finite r and a finite reliability (a reliability of 0 too).
    ceiling = np.asarray(part['ceiling'], dtype=float)              # voxel_score takes its median in float64
    return {'r': r, 'ceiling': ceiling, 'counted': np.isfinite(r) & np.isfinite(ceiling),
            'space': 'fsaverage5', 'index': np.arange(len(r))}

benchmark = VoxelBenchmark(
    'MyLab2026-fMRI-cortex', region='cortex', participants=('sub-01', 'sub-02'), stimuli=load_my_stimuli,
    data=data, fit=fit, value=value, bibtex='', stated=lambda layers, fitted: {},
    units=units, unit_rule={'unit_value': 'median', 'ceiling': 'median of the counted units',
                            'normalization': 'sign(m) * m * m / C'})      # the rule of voxel_score
```

A benchmark of many units has the table from its first commit. Keep the data in the space its authors released it in (here `fsaverage5`), give each unit its place in that space, and give no other attribute with a value for each unit. Test that `region_score(score) == float(score)` on made-up data. A user must be able to build the data from the authors' release with the `data_packaging/` steps of the data plugin ([Add data](add_data.md#how-the-files-are-built)).

`load_my_stimuli` returns your `StimulusSet`. [Lesson 13](../../notebooks/lessons/13_a_whole_brain_benchmark.ipynb) runs a complete benchmark of this form on synthetic data. For a large fit, use `banded_ridge` and `layer_products` of `brainscore.metrics.encoding`, and state `banded_ridge_stated(alphas)` on the score, as `brainscore/benchmarks/allen2022` does. `cross_validated_r` pools the held-out predictions of all folds before it correlates, so a small outer fold is allowed; `grid_search` refuses an inner fold with fewer than three rows. A measurement that names no brain region (scalp EEG, MEG sensors) asks for `neural:cortex` and states a `Limit:` sentence (`brainscore/benchmarks/gifford2022`). For a time series, use the tools of `brainscore.temporal` (`hrf_convolve`, `contiguous_block_cv`). [Long responses and memory](#long-responses-and-memory) describes `consume`, `rows_per_session`, `layers_per_pass` and `execution_plan`; the module text of `brainscore/benchmarks/_voxel_benchmark.py` describes the other options (`inputs`, `form`, `time_bins`).

Use another class when these steps do not fit: `VoxelBenchmark` asks for one region, and gives each participant its own fit. A benchmark that asks for several regions in one session (`Algonauts2025`) or that has its own steps for a time series (`LeBel2023Encoding`) subclasses `BenchmarkBase` and makes its score with `benchmark_score` ([Add a benchmark](write_a_benchmark.md)).

## Long responses and memory

A long response (many stimuli, many layers, a time series) need not be held whole. Four options of `VoxelBenchmark` decide how it comes and what is kept.

**`rows_per_session`.** The class asks the subject in one session for each `rows_per_session` rows of a table, else in one session for each table, and puts each session's rows in table order. A session never holds rows of two tables.

**`consume`** returns `(add, finish)`. `add(values, layers, positions)` takes each session's response (`positions`: its rows in the table) and keeps what the fit needs, so a long session is not held whole; `finish()` returns `(features, layers)`, the features of the fit. With shared stimuli `consume(stimuli, parts)` gets the stimulus set and the kept part of each participant (read only; the features are made once for all participants); with each participant's own stimuli `consume(part)` gets the participant's part. Without `consume` the sessions are joined and the features are the response.

**`layers_per_pass`** (with `consume`). The class asks the response in parts of at most that many layers (`Session(layers_per_pass=...)`) and gives each part to `add` as it comes, so one part is held at a time. `add` then gets the same rows once for each part, each time with other layers; a subject that answers in one event gives it once with every layer. The answers of one part (or of no part) are kept until they hold every row of the session, so a subject that answers one row for each event is joined as before; a part that never gets every row, or no answer at all, is an error. The parts go to `add` in the order of their first answer, the order of the whole response.

With `layers_per_pass='memory'` the class picks one count for the run, before it records the first stimuli. One picture in parts of one layer gives the widest layer `w` (its values of one row: neuroids times time bins; a probe outside the score's record, as it is not a measurement). The count is the largest `k` with `rows * k * w * b * 2` within 70 percent of the available host memory (30 percent kept for the band, the fit and the rest of the process), and at most the count of layers: `rows` is `rows_per_session` when stated, else the rows shown; `b` is the plan's `activation_dtype_bytes`, or the probed layer's item size when larger (8 for float64); the factor 2 is a part held twice while the extractor joins its batches. Then the memory check of core judges that count (`check_memory` with the plan's `layers_per_pass = k` and the width `k * w`) when it is above 1; a count it refuses is lowered. One layer per pass is the plan that `score(..., check_mem=True)` judges before the run, so `check_mem=False` still overrides the check. The values do not depend on `k`; the score states it once (`layers_per_pass`) and the part count.

**The activation store.** The legacy store (`result_caching`, the vision `PytorchWrapper`) keeps every layer of a model and stimulus set in one file, and loads and joins all stored layers for each new part (measured: up to 4.4 copies of the stored layers). So before the first session of a run the class probes the layers (the picture above, also for an integer `layers_per_pass`, one time for a run, outside the score's record). The probe runs with the store as it is: it stores its entry of one picture (`<stimuli>-layer-width`), which a later run with stored results only reads. When the response comes in more than one part (the count is below the count of layers), each session records inside `activation_cache_disabled()` of core; the fit and the data reading are outside it. One part keeps the store on, but with `'memory'` only when `rows * layers * w * b * 5` is within the same 70 percent; else the count is lowered by one, so the run is in parts with the store off. With one layer the count stays 1 and the sessions record with the store off (`'off: the copies of the store do not fit'`). A later run of the same model and stimuli in parts computes the model passes again. When the user turned every store off (`store_enabled('')` of core is False), or set stored results only (`RESULTCACHING_CACHEDONLY` with a value other than empty or `0`: `1` or a list of name prefixes), the class enters no switch and applies no five-copy rule (no probe for an integer). A list of name prefixes in `RESULTCACHING_DISABLE` changes nothing here: the switch turns every store off for the sessions and then gives the user's value back. The score states `activation_store`, what this run did: `'off: the response came in parts'`, `'off: the copies of the store do not fit'`, or `'not changed by this run'` (the store on, or as the user set it). The provenance of each session states the store state itself (core writes its `activation_store`).

**`execution_plan`**: fields of the `ExecutionPlan` that the plugin knows (for example the width the fit sees, `metric_feature_width`); the fields the class sets itself are refused. A value may be a function with no argument, called when the plan is read (for example the bytes of the participants' data, `data_bytes`, from small files of the data). `n_extraction_presentations` defaults to the rows of one session; a plugin whose shown table has more rows than its stimulus set states it. `metric_width_factor` states that the fit sees that many times the width of the model (for example a window of feature rows side by side); the plan then counts that width for the fit. The plan's `n_targets` is the largest target (voxels or vertices) of one participant, or a function that returns it from small files (no response is read); when it is not stated, the memory check assumes 100 and says so.

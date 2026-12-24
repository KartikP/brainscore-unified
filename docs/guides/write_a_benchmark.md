# Write a benchmark

This page adds a benchmark to Brain-Score: stimuli that a model is shown, the outputs that it is asked for, the data that people or animals gave, and a metric that compares the two. Everything on it runs offline.

## The plain path

**1. Make the folder.** From any folder, with the `brainscore-unified` environment active:

```bash
python -m brainscore.new benchmark my-it-test
```

It writes a new folder, `brainscore/benchmarks/my_it_test/`, into your unified checkout, and prints the files, the test command and each `TODO` place, as for a model ([Wrap your model](wrap_your_model.md)).

| File | What it holds |
| --- | --- |
| `__init__.py` | The one registry line, `benchmark_registry['my-it-test'] = MyItTestBenchmark`. |
| `benchmark.py` | The benchmark class: what it requests, its ceiling, its metric and `__call__(subject)`, which shows the stimuli, records the response and returns the score. |
| `standin_data.py` | Made-up data, so that everything runs now: 32 images in 4 categories, and 16 made-up IT units with 4 trials for each image. On the first load it writes the images once to the Brain-Score data home (`BRAINSCORE_DATA_HOME`, default `~/brainscore-data`). |
| `test.py` | The tests of the benchmark, with a small stand-in subject. |
| `README.md` | A short note in the new folder: what each file is, and where this page is. |

**2. Fill in the `TODO` places.**

- `standin_data.py`: replace it with your data: `load_assembly()` returns your measurements, one row for each trial with a `repetition` coordinate, and the stimulus set in `attrs['stimulus_set']`, and `BIBTEX` is the citation of the data.
- `benchmark.py`: the region you request (`requested_output_channels`), the time window and the metric. The ceiling is ready: `across_trial_variance` takes the reliability of their mean from the trials ([the ceiling](#the-ceiling)), the metric gets that mean, and the score is `sign(r) * r ** 2 / reliability` ([the score](#inside-benchmarkpy)). If your data has one trial for each stimulus, there is no such ceiling: give `ceiling=not_estimated(reference)`, write what the raw value is read against, and remove `value=` from `benchmark_score`.

**3. Test it.** Run the test command that step 1 printed:

```bash
pytest <unified checkout>/brainscore/benchmarks/my_it_test/test.py
```

You see `7 passed, 1 skipped`. One test scores the registered `pixels` model (no weights, no download) on the stand-in data. The skipped test scores a real model on your data: enable it when you have both.

**4. Score a model on it.** With the model of [Wrap your model](wrap_your_model.md):

```bash
python -c "import brainscore
print(float(brainscore.score('my-cnn', 'my-it-test')))"
```

You see one number near zero: a model with random weights on made-up data. [Score a model](score_a_model.md) says what the number means.

**5. Check it before you share it.**

```bash
python -m brainscore.lint <unified checkout>/brainscore/benchmarks/my_it_test
```

It prints one line for each finding: at first the `TODO` places that are left, and `no finding` when nothing is left to do. Then go through the [checklist](#checklist).

## What nothing checks for you

- **Rows are joined by `stimulus_id` only if the metric does it.** The registered regression metrics, such as `pls`, pair each model response with the measured row of the same `stimulus_id` label that the model returns, not by position (the row number): response row 1, labeled `image7`, goes with the measured row labeled `image7`, not with measured row 1. With correct labels the order of the rows then does not matter. A metric that compares arrays by position, such as the `correlation` example below and the `new_metric` template, does not join: give it the two arrays in the same row order (for example, both sorted by `stimulus_id`). With wrong labels (the measured rows of one stimulus under the `stimulus_id` of another) the score is plausible and wrong, and nothing can detect it.
- **The identifier is the same in two places**: the key of the registry line and `identifier=` in `super().__init__(...)`. The command writes both. Only `test.py` compares them.
- **Two coordinates on each axis.** Give the `presentation` axis of your data `stimulus_id` and at least one more coordinate (a category, a condition), and the `neuroid` axis two as well (`neuroid_id` and `region`). With one coordinate on an axis, the array keeps the values without the coordinate's name, and the metric fails later with `no stimulus_id on the presentation axis`.
- **The coordinate the metric splits on.** The cross-validated metrics balance their folds by the `presentation` coordinate `object_name`. The template copies it from the stimulus set to the model's response; keep that line.
- **The metric name is written twice**: in `load_metric(...)` and in `benchmark_score(..., metric=...)`. Keep them equal.
- **The image paths must exist.** The tests use a stand-in subject that opens no file; a real model opens each one.

## Inside `benchmark.py`

A benchmark is a `BenchmarkBase` subclass with declarations and a `__call__(subject)` that returns a `Score`:

```python
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.streaming_helpers import neural_response
from brainscore.benchmarks import benchmark_score


class MyITBenchmark(BenchmarkBase):
    requested_output_channels = {'neural:IT'}     # what it needs back

    def __init__(self, stimuli, measured, metric, ceiling):
        # ceiling: the reliability of the data, from its trials (below)
        super().__init__(identifier='MyLab2026.IT-pls', version=1,
                         ceiling=ceiling, parent='neural', bibtex='')
        # what it shows: the inputs are read from its columns
        self.stimulus_set = stimuli
        self._measured, self._metric = measured, metric

    def __call__(self, subject):
        # Record IT, 70 to 170 ms after image onset
        responses = neural_response(
            subject, self.stimulus_set,
            sorted(self.requested_output_channels), time_bins=[(70, 170)])
        # Compare with the measured data: raw is a correlation r
        raw = self._metric(responses, self._measured)
        # sign(r) * r ** 2 / reliability: both are shares of variance
        r = float(raw)
        return benchmark_score(self, raw=raw, metric='pls',
                               value=abs(r) * r / float(self.ceiling))
```

`BenchmarkBase` holds the identifier, version and ceiling. To try the class, give it six stimuli, made-up measurements, a correlation as the metric and a subject that answers each image with its position in the table. In your benchmark, these are your stimuli, your recorded data, a metric such as `brainscore.load_metric('pls')` and the model to test:

```python
import numpy as np
import pandas as pd
from brainscore_core import Score, Subject
from brainscore_core.streaming import StreamEvent
from brainscore_core.supported_data_standards.brainio.assemblies import (
    NeuroidAssembly)
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore.benchmarks import across_trial_variance, restated

# Six images, each shown twice: made-up IT data (6 images x 2 trials x 2 sites)
ids = [f'image{i}' for i in range(6)]
stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ids,
                                    'image_path': [f'{i}.png' for i in ids]}))
response, noise = np.arange(6.0)[:, None] * [1, 2], np.array([1, -1] * 3)[:, None]
trials = np.stack([response + noise, response - noise], axis=1)
measured = NeuroidAssembly(trials.mean(axis=1),      # the target: the mean over the trials
                           dims=['presentation', 'neuroid'],
                           coords={'stimulus_id': ('presentation', ids),
                                   'condition': ('presentation', ['a'] * 6),
                                   'neuroid_id': ('neuroid', [0, 1])})


# Metric: correlation of the means across images, row by row (both arrays are in table order)
def correlation(predicted, measured):
    return Score(np.corrcoef(predicted.values.mean(1),
                             measured.values.mean(1))[0, 1])


# Subject: one unit, its activity is the image's row
class Counter(Subject):
    """Answers each image with its position in the table."""
    identifier = 'counter'
    in_channels = {'vision:image'}
    out_channels = {'neural:IT'}

    def participate(self, session):
        while (event := session.next_input()) is not None:
            position = event.meta['stimulus_index']
            stimulus_id = event.meta['stimulus_id']
            response = NeuroidAssembly(
                [[float(position)]], dims=['presentation', 'neuroid'],
                coords={'stimulus_id': ('presentation', [stimulus_id]),
                        'stimulus_index': ('presentation', [position]),
                        'neuroid_id': ('neuroid', ['IT.0'])})
            session.respond(StreamEvent('neural:IT', response, t_ms=event.t_ms,
                                        meta=dict(event.meta)))


import brainscore

# One reliability for each site, and their median
reliability = across_trial_variance(trials, trials_are='repetition')
ceiling = restated(reliability, reliability.median())
benchmark = MyITBenchmark(stimuli=stimuli, measured=measured,
                          metric=correlation, ceiling=ceiling)
score = brainscore.score(Counter(), benchmark)
print(round(float(score), 3), round(float(score.attrs['raw']), 3),
      score.attrs['normalized'])
# 1.273 1.0 True
```

The counter matches the made-up data exactly (raw r = 1.0), and `1.0 ** 2 / 0.786` gives 1.273: a ceiled score can exceed 1.

**The score.** `benchmark_score` writes the attributes that every score carries: `raw` (the metric value), `ceiling`, `normalized` (whether the score is made from `raw` and a measured ceiling), `metric` and `benchmark_version`. Keyword arguments after these are your own attributes. Its value is `raw / ceiling`, which is right for an accuracy against people. For a raw correlation r and a ceiling that is a reliability, give `value=sign(r) * r ** 2 / reliability`, as above: r squared and a reliability are both shares of variance. This is the Brain-Score 2.0 formula, with the sign of r kept. With no ceiling, give the benchmark `ceiling=not_estimated(reference)` (from `brainscore.benchmarks`): the score is then the raw value, `normalized` is `False`, and `reference` says what the raw value is read against (human data, a criterion or reference models). A benchmark builds no `Score` itself: the linter refuses `Score(raw)`, and a ceiling that is a typed number or a `Score(...)`. A voxel, vertex or parcel benchmark with a reliability for each target builds its score with `voxel_score` (from `brainscore.benchmarks`).

### The ceiling

A ceiling comes from the data, through one function of `brainscore.benchmarks`:

- Give `across_trial_variance` the trials that make your target: the scored rows only, with the same units and steps as the mean that you compare the model with.
- Say what a trial is: `trials_are='repetition'` or `trials_are='participant'`. With participants the ceiling is a lower bound, and the score states an `interval`.
- Do not select units with a number that reads the scored rows.
- Do not take a square root of a ceiling. It is a share of variance, as r squared is.
- Do not type a ceiling.
- The accuracy of people, an agreement or the rate of an oracle is a reference: `reference_ceiling(value, reference)`.
- With no repeated data there is no ceiling: `not_estimated(reference)`.

For many units take the median, `restated(F, F.median())`, not the mean: the values stop at 0, so the mean of weak units is too high. A ceiling says what it is for its own number only. `restated(ceiling, value)` puts what the ceiling says on a number that you derive from it: a median, a mean over folds or a selection of units. `benchmark_score`, `voxel_score` and `VoxelBenchmark` refuse a ceiling that does not say what it is, and one whose number changed in another way, such as `ceiling * 0.5`, `ceiling.copy(data=value)` or a selection `F[mask]` that is not `restated(F, F[mask])`. Nothing checks that your number is a correct reduction, so keep the step easy to read. A value that is a mean of such values over participants or folds gives `benchmark_score` the same means of the two ends as `interval=`; a `VoxelBenchmark` does this for the participants. [What a ceiling states](../reference/scores.md#what-a-ceiling-states) lists the fields.

**What the benchmark declares.** It keeps the table it shows as `stimulus_set` (and a behavioral task as `task`): Brain-Score reads the inputs from their columns, before any compute. It names the outputs it needs in `requested_output_channels`. A benchmark without one kept table declares `required_input_channels`. Optional: `essential_input_channels`, the inputs a subject must take (without one, the pair is N/A), and `required_traits`, such as `memory:trial_history`. Channels match by exact name.

## A behavior benchmark

A behavior benchmark keeps its task as `self.task`, gives the task's `fitting_stimuli` a `label` column (a readout reads its labels from that column), runs one session that requests `behavior:choice`, and passes the answers and the answer policy to `benchmark_score`. This one has two participants, so its ceiling is their agreement. It uses a made-up model that answers "real", except that it gives no readable answer for "cloud": that trial is invalid, so it counts as wrong:

```python
import numpy as np
import pandas as pd
from brainscore import BrainScoreModel
from brainscore_core import TaskContext
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.responses import Choice
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore.benchmarks import benchmark_score, reference_ceiling

LABELS = ['real', 'pseudo']


def words(items, labels):
    return StimulusSet(pd.DataFrame({'stimulus_id': items, 'sentence': items,
                                     'label': labels}))


class MyWordBenchmark(BenchmarkBase):
    requested_output_channels = frozenset({'behavior:choice'})

    # participants: {name: [label for each test word]}
    def __init__(self, participants):
        self.stimulus_set = words(['river', 'snarp', 'cloud', 'glorb'],
                                  ['real', 'pseudo', 'real', 'pseudo'])
        self.task = TaskContext(
            instruction='Is this a real word?', response=Choice(LABELS),
            fitting_stimuli=words(['house', 'blick', 'table', 'florp'],
                                  ['real', 'pseudo', 'real', 'pseudo']))
        self._human = np.array(participants['p1'])
        first, second = (np.array(labels) for labels in participants.values())
        super().__init__(identifier='MyLab2026.word-choice', version=1,
                         parent='behavior', bibtex='',
                         ceiling=reference_ceiling(np.mean(first == second),
                                                   'the agreement of the two participants'))

    def __call__(self, subject):
        session = stimulus_session(self.stimulus_set,
                                   sorted(self.requested_output_channels),
                                   self.task)
        subject.participate(session)
        answers = session.collect()       # presentation x choice
        # an invalid or missing row is all NaN
        valid = answers['response_state'].values == 'valid'
        chosen = np.array(LABELS)[np.nan_to_num(answers.values).argmax(axis=1)]
        # agreement with participant p1; a trial that is not valid is wrong
        raw = float(np.mean(valid & (chosen == self._human)))
        return benchmark_score(
            self, raw=raw, metric='agreement', answers=answers,
            answer_policy='invalid: wrong, counted; missing: wrong, counted')


benchmark = MyWordBenchmark({'p1': ['real', 'pseudo', 'real', 'pseudo'],
                             'p2': ['real', 'pseudo', 'real', 'real']})
def reply(prompt):
    return 'unsure' if 'cloud' in prompt.text() else 'real'


score = benchmark(BrainScoreModel(identifier='always-real',
                                  in_channels={'text'}, reply=reply))
print(float(score.attrs['raw']), float(score.attrs['ceiling']),
      score.attrs['n_valid'], score.attrs['n_invalid'])
# 0.25 0.75 3 1
```

A choice benchmark whose answer can come from the model's own answer or from a fitted readout is two variants: `_answer` (the task has no `fitting_stimuli`; list `required_traits = frozenset({'choice:any_labels'})` when the labels are your own choice) and `_readout` (request the region you name, fit `brainscore.metrics.readout.ProbabilitiesClassifier` on the region's responses to the fitting stimuli, the same way for every subject, and state the region on the score). The Yeatman2021 lexical decision is the example ([Answers](../reference/answers.md#which-part-answers)).

## Variants

A variant is one more registry line: `benchmark_registry['<id>-<suffix>'] = partial(YourBenchmark, <arguments>)`, with the identifier among the arguments (`identifier='<id>-<suffix>'`), as ROAR and Algonauts2025 do. When an argument changes what the variant requests, set `self.requested_output_channels` in `__init__` before `super().__init__(...)`. Write a subclass only when it adds behavior. The identifier of a variant stays fixed once registered.

## Metrics

Load a shipped metric with `brainscore.load_metric(metric_identifier, **arguments)`; `brainscore.list_metrics()` lists them. The first argument of a metric is the model's response, the second the measured data. [Score a model](score_a_model.md#what-the-number-means) says how each one combines units and splits into one number.

| Identifier | Compares | Arguments |
| --- | --- | --- |
| `pls`, `ridge`, `linear_predictivity`, `neuron_to_neuron` | model units regressed onto each measured unit, Pearson r on held-out stimuli, cross-validated | `crossvalidation_kwargs` (below) |
| `pls_split`, `ridge_split`, `linear_predictivity_split`, `neuron_to_neuron_split` | the same, with a train and a test set you give: `metric(source_train=..., target_train=..., source_test=..., target_test=...)` | none |
| `rdm`, `rdm_cv` | representational dissimilarity matrices | `rdm_cv`: `crossvalidation_kwargs` (default `test_size=0.9`: each fold compares 90 % of the stimuli) |
| `cka`, `cka_cv` | centered kernel alignment | `cka_cv`: `crossvalidation_kwargs` |
| `accuracy` | behavioral answers against labels | none |
| `i1`, `i2n` | per-image behavioral consistency with participants (Rajalingham et al. 2018) | none |
| `topographic-alignment` | spatial layout of model units against cortical topography | `n_bins=15` |

The folders of `brainscore_vision/metrics/` hold more specialized metrics. A metric of your own starts with `python -m brainscore.new metric <identifier>` ([the metric template](../../templates/new_metric/README.md)).

**Cross-validation and data size.** By default the cross-validated regression metrics make 10 splits, each with 90 % of the stimuli to fit and 10 % to test, balanced by the `presentation` coordinate `object_name`. A correlation on two stimuli is always +1 or -1, so each test fold needs at least three stimuli. The balanced split also needs at least two stimuli of each object, and at least as many test stimuli as objects, else it fails with `ValueError`; a test set need not hold each object. With the default split, that is at least 21 stimuli for up to three objects, and 10 more for each further object. These metrics warn when a fold holds fewer than three, and score it anyway. With fewer stimuli, give a larger test fold:

```python
import brainscore

# 10 splits, half the stimuli to fit
metric = brainscore.load_metric(
    'linear_predictivity',
    crossvalidation_kwargs=dict(splits=10, train_size=0.5))
```

Keys of `crossvalidation_kwargs`: `splits` (10), `train_size` (0.9) or `test_size`, `stratification_coord` (`'object_name'`; `None` for no stratification), `split_coord` (`'stimulus_id'`), `kfold` (`False`; `True` for k-fold with `splits` folds) and `random_state` (1).

**Many targets (voxels, parcels).** A benchmark that fits a ridge from model features to many targets uses the regression kit in `brainscore.metrics.encoding`: `cross_validated_r` with `row_kfold` or `group_kfold` folds and a `ridge` fit, or `banded_ridge` for one band for each layer. For time-resolved data, `brainscore/temporal.py` has `temporal_bin`, `hrf_convolve`, `contiguous_block_cv` and `window_plan`. [Whole-brain benchmarks](whole_brain.md) shows how to build such a benchmark on `VoxelBenchmark`.

**The table of the units.** A benchmark that scores many brain units (voxels, surface vertices or parcels) puts the result of each unit in one table, `unit_scores`, with the rule that makes its number, `unit_rule`, from its first commit ([The table of the units](../reference/scores.md#the-table-of-the-units)). Keep each data set in the space its authors released it in, and give each unit its place in that space (`space`, `index`). Give no other attribute with a value for each unit, also not under `per_participant`. A `VoxelBenchmark` makes the table from its `units` part and `unit_rule`, both plain values ([Whole-brain benchmarks](whole_brain.md#add-your-own)); for a benchmark of its own class, `voxel_score(..., units={'participant': ..., 'space': ..., 'index': ...})` makes the table and its rule (add `hemisphere` and `region` where they apply), or give `benchmark_score(..., unit_scores={'participant': ..., 'r': ..., 'counted': ..., 'space': ..., 'index': ...}, unit_rule={'unit_value': 'median'})` the rows as plain values (a list of such mappings for several participants). A test of the registry (`tests/test_benchmarks/test_unit_scores.py`) fails a benchmark built on `VoxelBenchmark` or `voxel_score` without the table. Test that `region_score(score) == float(score)` on your made-up data: the number must come from the table, to the bit.

## Checklist

- Score the null model that fits your benchmark first. A model result is only meaningful above that floor, and a null on which the benchmark is N/A tells you nothing.
  - `random-vit-b-32` (CLIP ViT-B/32 with random weights; it downloads the CLIP configuration and processor, not the trained weights) takes images and text and gives the regions of CLIP's map and a readout. Use it for neural benchmarks with images or text and for behavioral tasks answered by a readout.
  - Offline, for a first run: your own network with untrained (randomly initialized) weights, wrapped like the model you test, is a valid floor. Fix its random seed, and report the registered null once you have the download.
  - `chance-baseline` answers a choice task by chance (`behavior`, `behavior:choice`, `behavior:probabilities`). Use it for a choice task such as `Yeatman2021-lexical_decision_answer-image`. It is N/A on neural benchmarks, on tasks that request other formats (text, ratings) and on closed-loop benchmarks.
  - For a closed-loop benchmark, score a random policy: `BrainScoreModel(identifier='random-moves', policy=random_action_policy(seed=0), policy_in_channels=('observation', 'vision:image'))`, with `random_action_policy` from `brainscore.harnesses.grid_game` ([Score a model](score_a_model.md)).
- [Reproduce one figure](#reproduce-one-figure) of the paper from the packaged data, before you score a model.
- Fit any readout or regression on different stimuli from the ones you test on.
- Build the score with `benchmark_score`, so it says whether the value is raw or ceiled (`normalized`) and carries its `ceiling`, which says how it was estimated ([the ceiling](#the-ceiling)).
- A benchmark of many brain units states `unit_scores` and `unit_rule`, in the space of the authors' release, and a test shows `region_score(score) == float(score)`.
- A user can build the data of the benchmark on their own computer from the authors' release with the `data_packaging/` steps of its data plugin ([Add data](add_data.md)).
- Mark a test that needs real data or weights with `pytest.mark.slow`. More test files for the same benchmark go beside `test.py` as `test_<topic>.py`.
- Optional: give the benchmark an `execution_plan` (`brainscore_core.execution_plan.ExecutionPlan`) with the rows, the width the fit sees and the target count (`n_targets`), so that the memory check before a run is closer.

### Reproduce one figure

A wrong unit, a shuffled row or a lost participant gives a plausible score. A figure of the paper that comes out again from your packaged data shows that the data are right. It needs no model.

1. **Choose one number that the paper prints** and that uses all rows and the labels: a reliability for each region, an accuracy for each condition, a correlation between two groups. A value in a table or in the text is better than one read from a plot.
2. **Compute it from `load_dataset`** and the stimulus set, not from the authors' files, with the method of the paper.
3. **State the tolerance before you look**: half of the last digit that the paper prints, or the error of the reading from a plot.
4. **Keep it as a test** in `test.py`, marked `slow` when it loads real data, and write in the pull request the figure, the two numbers and the difference. If they do not agree, say so and why; do not change the tolerance.

Here with made-up data, for a paper that prints an accuracy of 0.75 for words and 0.50 for pseudowords:

```python
import pandas as pd

# In your test: choices = brainscore.load_dataset('MyStudy2026')
choices = pd.DataFrame({
    'condition': ['word'] * 4 + ['pseudoword'] * 4,
    'correct': [1, 1, 1, 0, 1, 0, 0, 1]})
PUBLISHED = {'word': 0.75, 'pseudoword': 0.50}      # Figure 2b
TOLERANCE = 0.005                                   # half of the last digit


def test_the_data_reproduce_figure_2b():
    accuracy = choices.groupby('condition')['correct'].mean()
    for condition, published in PUBLISHED.items():
        assert abs(accuracy[condition] - published) <= TOLERANCE, condition


test_the_data_reproduce_figure_2b()
```

[Lesson 2](../../notebooks/lessons/02_your_first_benchmark.ipynb) builds a complete toy benchmark. [External libraries](external_libraries.md) maps the experiments of an existing library. Registered examples live in `brainscore/benchmarks/`.

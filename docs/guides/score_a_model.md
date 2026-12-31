# Score a model

This page scores a real model on real brain data and says what the number means.

## Your first score

To check the install first, with no download, see [No download? Check your install](#no-download-check-your-install).

This scores the activity of AlexNet against recordings from macaque IT cortex:

```python
import brainscore

score = brainscore.score('alexnet', 'MajajHong2015public.IT-pls')
print(float(score), float(score.attrs['raw']), float(score.attrs['ceiling']))
```

It needs no GPU and no credentials. On a machine with 16 GB of memory it downloads 0.79 GB, takes about 6 minutes and uses 2.1 GB of memory ([Laptop](laptop.md)). The first number is 0.4118.

## What the number means

`float(score)` is the number. `score.attrs` says what it is:

| Attribute | Meaning |
| --- | --- |
| `raw` | How close the model came to the data, before the ceiling. |
| `ceiling` | How well the data can be predicted at all, estimated from repeated trials. Its `attrs` say what it is ([What a ceiling states](../reference/scores.md#what-a-ceiling-states)). |
| `interval` | Only with a ceiling that is a lower bound: the lowest and the highest number that the true ceiling allows. |
| `normalized` | Only on the benchmarks of this package, not on Brain-Score 2.0 benchmarks such as the first example. `True`: the number is made from `raw` and `ceiling`. `False`: there is no ceiling, the number is `raw`, and `attrs['reference']` says what it is read against. |
| `status` | `'N/A'` only on a pair that does not fit. The number is then NaN, never zero. |

For MajajHong2015, the metric fits the model units to each recorded unit on part of the images. It correlates the prediction with the recording on the other images. It takes the median correlation over the recorded units, and the mean of these medians over 10 splits: that is `raw`. The number is `raw` squared, divided by `ceiling`: the square of a correlation is the share of the variance that the model explains. Other benchmarks use other formulas ([How the number is made](../reference/scores.md#how-the-number-is-made-from-raw-and-ceiling)).

## Compare models

Score each model on the same benchmark, with a null baseline among them, and keep for each score what says how to read it:

```python
import brainscore
import pandas as pd
from brainscore_core.memory import MemoryError

benchmark = 'MajajHong2015public.IT-pls'
rows = []
for model in ['alexnet', 'resnet-50-robust', 'random-vit-b-32']:    # the last one is the null baseline
    try:
        score = brainscore.score(model, benchmark)
    except (brainscore.LoadError, MemoryError) as error:             # go on with the next model
        rows.append({'model': model, 'status': type(error).__name__})
        continue
    rows.append({'model': model, 'score': float(score),
                 'status': score.attrs.get('status', 'scored'),      # 'N/A': the pair does not fit
                 'normalized': score.attrs.get('normalized', True),  # not written by a Brain-Score 2.0 benchmark
                 'raw': float(score.attrs.get('raw', float('nan')))})
table = pd.DataFrame(rows, columns=['model', 'score', 'status', 'normalized', 'raw'])
print(table.sort_values('score', ascending=False))
```

- Rank only the rows with the status `scored` and one value of `normalized`. An N/A is not a low score: leave it out, and say so.
- Read each score against the null baseline of the same benchmark, not against zero. A model that is not above it shows no effect of training.
- Do not take a mean over benchmarks: their units and ceilings differ (next section).
- `brainscore.score` gives no test of the difference between two models. A small difference can come from the splits or the stimuli: do not read it as a rank.

## When two scores cannot be compared

A raw score and a normalized score are not on one scale. Two benchmarks have other data, units and ceilings, so their numbers are not on one scale either. Before you interpret a score, compare it with a **null baseline** on the same benchmark:

- `random-vit-b-32` for image or text benchmarks: CLIP ViT-B/32 with random weights. It scores 0.1039 on this benchmark.
- `chance-baseline` for a choice task.
- A random policy for a closed-loop benchmark (see the install check below).

[Lesson 5](../../notebooks/lessons/05_layers_and_regions.ipynb) shows why. Two runs of one pair can differ in the last digits.

## When there is no score

| What you see | Why | What to do |
| --- | --- | --- |
| `status == 'N/A'`, a missing input in `attrs['missing_channels']` | The benchmark sends something that the model does not read. | Choose a benchmark that sends an input of the model, or give the model a wrapper for it. |
| `status == 'N/A'`, a missing output | The model has no part that gives it. | Add the part: a region in `region_layer_map`, an `answer` or `reply` part, or a `policy`. |
| `status == 'N/A'`, the reason names a registration line | A part can derive the answer, but the model does not say which. | Add that line to the model. |
| `brainscore.LoadError` with 403 | The data is private. | Build it locally with the command in the message, or choose a public benchmark ([Data](data.md)). |
| `brainscore.LoadError`, a request to a server got no answer | No network, a wrong proxy, or no answer from the server that the plugin connects to. | Check the connection, the proxy setting or that server, then run again. |
| `brainscore.LoadError`, a file is not in the Hugging Face cache | No network, or `HF_HUB_OFFLINE` is set. | Connect once so that the file downloads, then run again. |
| `brainscore.LoadError`, a package is not installed | The plugin needs a package that the normal install does not have. | Run the install command in the message. |
| `brainscore.LoadError`, absent local data or a large checkpoint | A file is not on the machine. | Do the step that the message gives. Catch `LoadError` to go on with the next pair. |
| `brainscore_core.memory.MemoryError`: a memory check refusal, or a GPU out of memory | It is not the `MemoryError` of Python, so `except MemoryError` does not catch it: write `from brainscore_core.memory import MemoryError` first. The pair needs more memory than the machine has. | Choose a smaller pair from [Laptop](laptop.md), or use a GPU machine. |

## Find models and benchmarks

```python
import brainscore

# identifier and source (unified, vision or language)
brainscore.list_models()
brainscore.list_benchmarks()
```

They download nothing.

## No download? Check your install

```python
import brainscore
from brainscore import BrainScoreModel
from brainscore.harnesses.grid_game import random_action_policy

subject = BrainScoreModel(identifier='random-moves',
                          policy=random_action_policy(seed=0),
                          policy_in_channels=('observation', 'vision:image'))
score = brainscore.score(subject, 'GridGame-reach-5x5')
print(float(score), score.attrs['random_floor'])
# 0.5333333333333333 0.3711111111111112
```

A subject that moves at random plays a grid game. It has no brain data and tests only the scoring path.

## Details

- [How a score is made and recorded](../reference/scores.md): the metrics of each benchmark, the memory check, the steps inside `score`, and the record of each score.
- [Laptop](laptop.md): measured time and memory of pairs on 16 GB with no GPU.
- [Data](data.md): public and private data, the access each plugin needs, and local builds.
- [Existing models](existing_models.md): the models of Brain-Score 2.0.

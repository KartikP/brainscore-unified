<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brain-score-logo-dark.png">
    <img src="docs/assets/brain-score-logo.png" alt="Brain-Score" width="540">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/one-experiment-flat-dark.svg">
    <img src="docs/assets/one-experiment-flat.svg" alt="A person and a model take the same experiment, with images, text, sound, video, games or choices. The recorded brain activity and behavior of the person are compared with the predicted brain activity and the behavior of the model. The result is a score." width="100%">
  </picture>
</p>

Score models against brain and behavior data from people and animals.

- Write an experiment once, and it runs on every model that fits.
- Adapt a model once, and it takes part in every experiment that fits.

## Install

You need Linux, or macOS with Apple silicon, with `conda` and `git`.

```bash
mkdir brainscore-umi && cd brainscore-umi    # empty folder for the four repositories
base=https://raw.githubusercontent.com/KartikP/brainscore-unified/unified-model-interface-v2/install
curl -fsSLO "$base/setup.sh" && curl -fsSLO "$base/environment-unified.yml"
bash setup.sh
conda activate brainscore-unified
```

For other cases and for problems, see [Install](docs/guides/install.md).

## Score a model

First check the install. This needs no download and takes about 45 seconds: a subject that moves at random plays a
grid game.

```python
import brainscore
from brainscore import BrainScoreModel
from brainscore.harnesses.grid_game import random_action_policy

subject = BrainScoreModel(identifier='random-moves', policy=random_action_policy(seed=0),
                          policy_in_channels=('observation', 'vision:image'))
score = brainscore.score(subject, 'GridGame-reach-5x5')
print(round(float(score), 4))    # 0.5333
```

Then score a real model on brain data:

```python
import brainscore

score = brainscore.score('alexnet', 'MajajHong2015public.IT-pls')
print(float(score))    # 0.4118
```

This needs no GPU and no credentials. It downloads 0.79 GB and takes about 6 minutes on a laptop.
[Score a model](docs/guides/score_a_model.md) says what the number means.

## Next steps

| I want to | Read |
| --- | --- |
| learn the concepts | [Lessons](notebooks/README.md#lessons) |
| add my model | [Add a model](docs/guides/wrap_your_model.md) |
| add my experiment | [Add a benchmark](docs/guides/write_a_benchmark.md) |
| score a model on the whole brain | [Whole-brain benchmarks](docs/guides/whole_brain.md) |
| add my data | [Add data](docs/guides/add_data.md) |
| record from a model or change it | [Experiments](docs/guides/experiments.md) |
| find anything else | [Manual](docs/README.md) |

## Help

This is a beta version. Report a problem in the [issues](https://github.com/KartikP/brainscore-unified/issues), with the
output of `python -m brainscore.doctor`. To contribute, read [CONTRIBUTING.md](CONTRIBUTING.md). Changes are in
[CHANGELOG.md](CHANGELOG.md).

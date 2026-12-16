# Brain-Score Unified Model Interface (UMI)

A Brain-Score benchmark is an experiment with brain or behavior data from people and animals, and a metric that compares a model with that data. With UMI an experimenter writes the experiment once and it runs on every model that fits, and a modeler adapts a model once and it takes part in every experiment that fits, with recording and experiment tools for both. A `Subject` connects the model to the experiment; `BrainScoreModel` supplies extraction and task helpers. Use `Experiment` to combine a protocol with recording and intervention tools.

**Start here:** [Install](docs/guides/install.md), then [Score a model](docs/guides/score_a_model.md): its first pair needs no GPU and no credentials, and downloads 0.79 GB; its install check needs no download. To learn the concepts, work through the [lessons](notebooks/README.md#lessons), from [your first subject](notebooks/lessons/01_your_first_subject.ipynb) to [a whole study in one notebook](notebooks/lessons/10_run_an_experiment.ipynb). The [manual](docs/README.md) says what UMI is and lists every page.

## Status: beta

UMI is in a beta test. Public names, behavior and the scores of existing pairs are frozen: a change of one of them is
a bug. What can still change: the features under "Experimental" in
[Features](docs/reference/features.md#experimental-usable-but-interfaces-may-change), and the name "UMI".
A score that you make on your own machine stays there: nothing sends it to the Brain-Score website or its leaderboard.

Report a problem, or ask for access to data, in the [issues of this repository](https://github.com/KartikP/brainscore-unified/issues).
Paste the output of `python -m brainscore.doctor`: it names the version and the commit of each of the four packages.

## Layout

- `brainscore/model_helpers/`: extraction wrappers for image, text, VLM vision, video and audio.
- `brainscore/harnesses/`: environment and subject harnesses (robotics environment harness, a prototype human subject `HumanSubject`), and the adapters for external experiment libraries (`adapter.py` holds what every adapter shares; `coggym/`, `ewok.py`).
- `brainscore/models/`: registered models (CLIP, Qwen-VL, BLIP-2, V-JEPA, null controls and others).
- `brainscore/benchmarks/`: registered benchmarks (ROAR, Lahner2024, LeBel2023, Algonauts2025, CogGym, EWoK, the grid game). MajajHong2015, Pereira2018 and the other Brain-Score 2.0 benchmarks are registered in the vision and language packages; `brainscore.score` runs them for any subject that fits.
- `brainscore/metrics/`: scoring metrics.
- `brainscore/data/`: data plugins (stimuli, recorded responses, and the packaging scripts that build them).
- `brainscore/tools/`: tools to fit, apply and register (linear probe, LEACE, steering, layer mapping, auto-register, Algonauts prediction export).

## What you can do

- [Install](docs/guides/install.md) (the short form is below).
- [Score a model](docs/guides/score_a_model.md).
- [Add a model](docs/guides/wrap_your_model.md).
- [Add a benchmark](docs/guides/write_a_benchmark.md).
- Add [data](docs/guides/data.md), a [metric](templates/new_metric/README.md) or a [tool](docs/guides/extend.md#a-new-tool); run on a [laptop](docs/guides/laptop.md) with 16 GB and no GPU.
- Go further, understand, look up: the [manual](docs/README.md), with [Core concepts](docs/02_core_concepts.md), the [lessons](notebooks/README.md#lessons) and every kind of plugin in [one table](EXTENDING.md#extension-points).
- Open a pull request: [CONTRIBUTING.md](CONTRIBUTING.md).

## Install

Runs on Linux, or on macOS with Apple silicon (not on an Intel Mac). Requires `conda` (Miniforge or
Miniconda; [how to get it](docs/guides/install.md#requirements)), which installs Python 3.11, and `git` (on macOS, from the Xcode Command Line Tools: `xcode-select --install`).
The four packages are installed from their checkouts; they are not on PyPI.

**On a new machine:** the set-up clones all four repositories, builds the environment and checks it:

```bash
mkdir brainscore-umi && cd brainscore-umi    # empty folder for the four repositories
base=https://raw.githubusercontent.com/KartikP/brainscore-unified/unified-model-interface-v2/install
curl -fsSLO "$base/setup.sh" && curl -fsSLO "$base/environment-unified.yml"
bash setup.sh
conda activate brainscore-unified
```

**With the four repositories already checked out side by side:**

```bash
cd <workspace-root>          # the directory holding core/ vision/ language/ unified/
conda create -y -n brainscore-unified --override-channels -c conda-forge python=3.11
conda activate brainscore-unified
# Install the four checkouts together, at the tested versions
python -m pip install -c unified/install/v2-constraints.txt -e ./core -e ./vision -e ./language -e "./unified[notebooks,test]"
python -m pip check
python -m brainscore.doctor
```

Several installs on one machine, the full lock of the scoring platform and troubleshooting
are on [the install page](docs/guides/install.md).

## Local datasets and external experiments

`python -m brainscore.data` lists the files you supply yourself and where to get each
([Data](docs/guides/data.md)). [External libraries](docs/guides/external_libraries.md)
shows how EWoK and CogGym map into benchmarks.

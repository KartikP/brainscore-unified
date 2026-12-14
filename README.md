# Brain-Score Unified Model Interface (UMI)

A Brain-Score benchmark is an experiment with brain or behavior data from people and animals, and a metric that compares a model with that data. With UMI an experimenter writes the experiment once and it runs on every model that fits, and a modeler adapts a model once and it takes part in every experiment that fits, with recording and experiment tools for both. A `Subject` connects the model to the experiment; `BrainScoreModel` supplies extraction and task helpers. Use `Experiment` to combine a protocol with recording and intervention tools.

**Start here:** [Lesson 1: your first subject](notebooks/lessons/01_your_first_subject.ipynb), then [Lesson 10: a whole study in one notebook](notebooks/lessons/10_run_an_experiment.ipynb) (design a task, record answers and activity, save the run, turn it into a benchmark). [Score a model](docs/guides/score_a_model.md) scores a first pair with no download and no credentials; it says what a refused (private) download means. Reference: [Manual](docs/README.md) | [What UMI is](docs/01_what_is_umi.md) | [Core concepts](docs/02_core_concepts.md) | [All lessons](notebooks/README.md#lessons) | [Experiments](notebooks/README.md#experiments)

## Layout

- `brainscore/model_helpers/`: extraction wrappers for image, text, VLM vision, video and audio.
- `brainscore/harnesses/`: environment and subject harnesses (robotics environment harness, a prototype human subject `HumanSubject`), and the adapters for external experiment libraries (`adapter.py` holds what every adapter shares; `coggym/`, `ewok.py`).
- `brainscore/models/`: registered models (CLIP, Qwen-VL, BLIP-2, V-JEPA, null controls and others).
- `brainscore/benchmarks/`: registered benchmarks (ROAR, Lahner2024, LeBel2023, Algonauts2025, CogGym, EWoK, the grid game). MajajHong2015, Pereira2018 and the other Brain-Score 2.0 benchmarks are registered in the vision and language packages; `brainscore.score` runs them for any subject that fits.
- `brainscore/metrics/`: scoring metrics.
- `brainscore/data/`: data plugins (stimuli, recorded responses, and the packaging scripts that build them).
- `brainscore/tools/`: tools to fit, apply and register (linear probe, LEACE, steering, layer mapping, auto-register, Algonauts prediction export).

## What you can do

- Score a model on a benchmark: [Score a model](docs/guides/score_a_model.md); the pairs that run on a laptop with 16 GB and no GPU, with their measured time and memory: [Laptop](docs/guides/laptop.md). Or bring a model that Brain-Score 2.0 already has: [Existing models](docs/guides/existing_models.md).
- Add a model: [EXTENDING.md](EXTENDING.md#seam-1--a-new-model) and [templates/new_model](templates/new_model/README.md).
- Add a benchmark: [EXTENDING.md](EXTENDING.md#seam-2--a-new-benchmark) and [templates/new_benchmark](templates/new_benchmark/README.md).
- Add data: [EXTENDING.md](EXTENDING.md#extension-seams), [Data](docs/guides/data.md) and [templates/new_data](templates/new_data/README.md).
- Add a metric: [EXTENDING.md](EXTENDING.md#seam-3--a-new-metric) and [templates/new_metric](templates/new_metric/README.md).
- Add a tool: [EXTENDING.md](EXTENDING.md#extension-seams), [Extend UMI](docs/guides/extend.md#a-new-tool) and [templates/new_tool](templates/new_tool/README.md).

## Install

Requires `conda` (Miniforge or Miniconda; [how to get it](docs/guides/install.md#requirements)), which installs
Python 3.11, and `git` (on macOS, from the Xcode Command Line Tools: `xcode-select --install`).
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

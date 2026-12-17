# Notebooks

There are two kinds of notebook.

- **Lessons** teach the concepts in order, download nothing and need no credentials. Lessons 1, 2 and 9 use tiny synthetic models; lessons 3-8 and 10-13 use bundled SqueezeNet weights and CIFAR-10 images, and lesson 13 adds synthetic brain data. Each runs on a laptop CPU in under two minutes.
- **Experiments** use those concepts to answer one scientific question each, written as a short lab report: question, background, hypothesis, method, results, conclusion and limits.

Start with the lessons. Read the [manual](../docs/README.md) alongside them when a term is new.

## Set up

The [install](../docs/guides/install.md) puts the packages of the notebooks in the environment. From the workspace root:

```bash
jupyter notebook unified/notebooks/
```

If the result cache points to an unmounted drive, set `RESULTCACHING_HOME` to a writable folder before starting Jupyter.

## Lessons

| # | Lesson | You learn |
| --- | --- | --- |
| 1 | [Your first subject](lessons/01_your_first_subject.ipynb) | Subjects, channels, events, sessions, `participate` |
| 2 | [Your first benchmark](lessons/02_your_first_benchmark.ipynb) | Benchmarks, metrics, scores, compatibility and N/A |
| 3 | [Wrap a PyTorch model](lessons/03_wrap_a_pytorch_model.ipynb) | `BrainScoreModel`, `extractor`, `region_layer_map`; record a region; a null from shuffled labels |
| 4 | [Bring an existing Brain-Score model](lessons/04_bring_an_existing_model.ipynb) | Adapters; translating a classic registration |
| 5 | [Layers and regions](lessons/05_layers_and_regions.ipynb) | Several regions in one pass; decode on held-out images; a trained network against the same network untrained |
| 6 | [Behavior](lessons/06_behavior.ipynb) | `TaskContext` and its `response` (`Choice`, `Scale`, `Text`); reported versus implied answers |
| 7 | [Perturb a model](lessons/07_perturb_a_model.ipynb) | `Selection`, `Perturbation`, `StateChange`, `intervention`, undo |
| 8 | [Choose units](lessons/08_choose_units.ipynb) | Functional localizers (`FunctionalSelection`), matched random controls (`RandomSelection`) |
| 9 | [Closed loop](lessons/09_closed_loop.ipynb) | Environments, rows, `policy`, `environment_session` |
| 10 | [From an experiment to a benchmark](lessons/10_run_an_experiment.ipynb) | Choose a model, design a task, attach recorders, run, inspect and reuse the protocol in a benchmark |
| 11 | [Interventions in an experiment](lessons/11_interventions_in_an_experiment.ipynb) | `Intervene` per condition, functional and matched random lesions, recording activity and answers together |
| 12 | [Read and change information](lessons/12_read_and_change_information.ipynb) | Linear probe, LEACE and contrastive steering with `attach_tools`; a benchmark with and without a tool |
| 13 | [A whole-brain benchmark](lessons/13_a_whole_brain_benchmark.ipynb) | `VoxelBenchmark` and a `cortex` line, on synthetic data; accuracy on the cortex surface and by region; a trained network against the same network untrained |

## Experiments

| # | Question | Lessons | Requires |
| --- | --- | --- | --- |
| 2 | [Does category structure increase along the layers mapped to V1 to IT?](experiments/02_which_layer_matches_which_region.ipynb) | 3, 5 | CPU, ResNet-50 weights (100 MB) |
| 3 | [How well do CLIP features predict macaque IT responses, and how much comes from training?](experiments/03_predicting_it_responses.ipynb) | 2, 3, 5 | GPU recommended; MajajHong2015 data and CLIP weights, about 40 minutes |
| 4 | [Which image half does a digit classifier rely on?](experiments/04_silencing_units_in_a_digit_classifier.ipynb) | 7, 10 | CPU, seconds |
| 6 | [At what spatial scale does a topographic network organize its units?](experiments/06_spatial_organization_of_units.ipynb) | 3, 5 | CPU, TDANN download (280 MB), a few minutes |
| 8 | [Does a policy cloned from an expert solve new games in a closed loop?](experiments/08_learning_in_a_closed_loop.ipynb) | 9 | CPU, under a minute |
| 9 | [Does silencing one residual branch change ResNet-18's predictions?](experiments/09_recording_and_silencing_resnet18.ipynb) | 7, 10 | CPU, ResNet-18 weights (45 MB) |
| 10 | [How well do GPT-2 features predict fMRI during story listening, and does timing matter?](experiments/10_story_listening_fmri.ipynb) | 2, 5 | GPU recommended; LeBel 2023 data (750 MB; Brain-Score organization access or the UTS03 source pickle), GPT-2 weights |
| 13 | [Do messages passed around a loop of language models forget where they started?](experiments/13_passing_outputs_between_subjects.ipynb) | 1, 9 | CPU or GPU, GPT-2 and DistilGPT-2 weights (850 MB) |
| 14 | [Does a vision-language model read instructions and words like a reading-study participant?](experiments/14_reading_instructions_and_words.ipynb) | 6, 7, 8, 10 | One 24 GB GPU, Qwen2.5-VL-7B weights (16.6 GB), 36 minutes after the download |

Results from saved runs, synthetic data or untrained networks demonstrate a procedure. Each notebook's "Conclusion and limits" section says what its result does and does not establish.

## Folders

- `assets/lessons/`: bundled SqueezeNet weights and CIFAR-10 images the lessons read.

Every lesson and experiments 4 and 8 run offline in the checks, with the installed packages ([tests/README.md](../tests/README.md#install-pin-and-notebook-checks)).

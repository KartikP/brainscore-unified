# Existing Brain-Score models

Models and benchmarks written for classic Brain-Score keep working. Nothing needs to be rewritten.

```python
import brainscore

model = brainscore.load_model('legacy/alexnet')                       # a classic vision plugin
score = brainscore.score('legacy/alexnet', 'MajajHong2015public.IT-pls')    # a classic benchmark, public data
```

A name can be registered both here and in the vision or language registry (`alexnet` is one). The plain name and `unified/<name>` then load the unified registration, and `legacy/<name>` loads the classic one. A name that only a classic registry has needs no prefix.

## How this works

- `load_model` looks in the unified registry first, then in the vision and language registries. A classic vision `BrainModel` is wrapped in `VisionModelAdapter`; a classic language `ArtificialSubject` in `LanguageModelAdapter`. Both present the model as a subject with the right channels.
- A classic benchmark calls methods such as `look_at` or `digest_text`. When it is scored, it receives a facade that turns those calls into sessions for the subject's `participate`. Any subject can therefore run a classic benchmark, including a `BrainScoreModel` or a hand-written `Subject`. A classic vision benchmark also needs `visual_degrees()` from the subject; `BrainScoreModel` provides it.

Adapters and the facade are permanent parts of Brain-Score, not a temporary migration path.

## When a model will not load

A listed model may still fail to load in your environment. `load_model` then raises `brainscore.LoadError` with the reason and a next step:

| Reason | What to do |
| --- | --- |
| Its weights (or a benchmark's data) are no longer at their recorded address | Nothing on your side; report it to a maintainer with the message. |
| A request to a server got no answer while its weights (or a benchmark's data) loaded | Check the network connection and the proxy setting (`HTTPS_PROXY`), or the server that the plugin connects to, then load it again. The error above the message has the address. |
| The request for a benchmark's data is refused (403): the file is private | The message names the part (the stimulus set, or the neural or behavioral data) and gives the command that builds it locally from the source, or says that it has no local build. |
| Its requirements conflict with the packages this environment is pinned to (numpy, torch, transformers, ...) | Nothing is installed. Clone the environment and install the plugin's `requirements.txt` there, as the message shows. |
| A package it needs has no release for your platform | Try it on Linux. |
| A package it needs is not installed | Load it with `BS_INSTALL_DEPENDENCIES` unset, so its requirements are installed, or install the package yourself. |

Requirements files sometimes list Python's own modules (`imp`, `collections`); those lines are skipped.

## Plugins that need access

Most plugins load and score with no account. The plugins below need an access, a key, a file or a package that a new user does not have. The variables are in the [install page](install.md#environment-variables).

| Plugin | What it needs | Where you get it |
| --- | --- | --- |
| NodeKit benchmarks (`NodeKit.DriftingGabor`, `NodeKit.TripletSimilarity`, `NodeKit.FaceArrangement`) | Read access to NodeKit's task repository on GitHub (`intelligence-observatory/umi-nkl`), which the plugin states is private, and git credentials for github.com. The first load clones it into `$BRAINSCORE_DATA_HOME/sources/nodekit/umi-nkl`. | Ask the owners of the repository for read access. |
| EWoK benchmarks (`EWoK-core-1.0-logprobs`, `EWoK-core-1.0-choice`) | The EWoK text, built locally; Brain-Score does not host it. Its source is the Hugging Face data set `ewok-core/ewok-core-1.0`, which needs approved access and a Hugging Face login, or the authors' paper checkout with the password of its archive (`EWOK_ARCHIVE_PASSWORD`). | Ask for access on the data set page, or get the password under the authors' terms; then follow the [EWoK data page](../../brainscore/data/ewok/README.md). |
| The Gemma 3 models of the study (`gemma-3-4b_UMI-dev`, `gemma-3-12b_UMI-dev`, `gemma-3-27b_UMI-dev`) | The weights of `google/gemma-3-4b-it`, `-12b-it` and `-27b-it` from Hugging Face. If the model page is gated, the download needs the token of a Hugging Face account that accepted its terms. | On the model page, accept the terms of use if it asks you to; then log in with `hf auth login`, or set `HF_TOKEN`. |
| API models (`brainscore/models/api_closed`: the names that end in `-behavioral` or `-bedrock`) | A `-behavioral` model needs the key of its provider: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` or `OPENROUTER_API_KEY`. A `-bedrock` model needs AWS credentials with access to that model on Amazon Bedrock, in the region of `AWS_REGION` or of the AWS configuration. A load needs no key. A score sends a request for each answer that is not in the plugin's answer cache, and each request needs the key; an Anthropic answer is never cached. | An account with the provider; for Bedrock, access to the model in the AWS account. |
| VOneNet (`voneresnet-50-non_stochastic`) | The VOneNet package (GPL-3.0), which Brain-Score does not ship. The plugin loads its weights from the Brain-Score storage (`brainscore-storage`). | Install it by hand with the line of its `requirements.txt`: `pip install "vonenet @ git+https://github.com/dicarlolab/vonenet@3c3a0b24a4996dc9339e384bad7b97545c570cbb"`. The load error gives the same command. |
| The Mario environment (`brainscore.harnesses.mario`, `play_level`) | The Super Mario Bros. (NES) ROM, a file that you own. Brain-Score never downloads or stores it, and checks its SHA1. `play_level` also fetches the state of the level from the CNeuroMod store with DataLad, into `$BRAINSCORE_DATA_HOME/sources/cneuromod`: it needs DataLad and git-annex 10.20230126 or later, installed by hand. | Your own copy of the game; give its path as `rom`. For DataLad and git-annex, see the [CNeuroMod data page](../../brainscore/data/cneuromod/README.md). |
| CNeuroMod benchmarks (`StLaurent2026-fMRI-things-*`, `Paugam2025-*`) | DataLad and git-annex 10.20230126 or later, installed by hand; the build downloads the CNeuroMod repositories and makes the files locally. `StLaurent2026-fMRI-things-*` also needs the THINGS images (next row). | The build command checks both first and its message says how to install them; see the [CNeuroMod data page](../../brainscore/data/cneuromod/README.md). |
| THINGS images (`StLaurent2026-fMRI-things-*`, `Gifford2022-EEG-things`, `Gifford2022-EEG-things-3000`) | The images of the THINGS database (Hebart et al. 2019): a licensed, password-protected archive, `images_THINGS.zip` on https://osf.io/jum2f. Neither the CNeuroMod DataLad download nor the public THINGS EEG2 download has them. The benchmarks read them at `$BRAINSCORE_DATA_HOME/things-images`. Brain-Score hosts the Gifford2022 files with their images for its organization only, so a user outside the organization needs them for all three families. | Get the archive and its password under the terms of its OSF page; [Data](data.md#package-a-dataset-from-its-source) says how to put the images in place. |
| Algonauts2025 friends benchmarks (`Algonauts2025-friends-sub01`, `-sub02`, `-sub03`, `-sub05`, `-sub01-video`, `-sub01-video-audio`) | The Algonauts 2025 competition data (about 140 GB), which you download by hand with DataLad into `$BRAINSCORE_DATA_HOME/sources/algonauts2025` and then package locally. It needs DataLad, git-annex, ffmpeg and ffprobe, installed by hand. | The DataLad instructions of https://github.com/courtois-neuromod/algonauts_2025.competitors; then the [Algonauts2025 data page](../../brainscore/data/algonauts2025/README.md). |
| Allen2022 benchmarks (`Allen2022-fMRI-nsd-cortex-*`) | Agreement to the NSD Terms and Conditions and the NSD Data Access form. The download needs no account. | The [Allen2022 data page](../../brainscore/data/allen2022/README.md) links the form. |
| Benchmarks on data that is hosted for the Brain-Score organization only | `Yeatman2021-lexical_decision_*` and `Lahner2024-fMRI-naturalistic*` have no local build, so a user outside the organization cannot run them. `LeBel2023-UTS03-encoding*` has a local build from a source that is on no public page. `Gifford2022-EEG-things` and `Gifford2022-EEG-things-3000` build locally from the public EEG files and the THINGS images (row above). | The access of each data set is in the table of [Data](data.md#datasets-in-the-unified-package). |
| `LeBel2023-UTS03-encoding-languagemask` | In addition to the LeBel2023 files, the LanA language atlas (Lipkin et al. 2022), a separate download from https://osf.io/kzwbh under its own terms, read at `$BRAINSCORE_DATA_HOME/lana-atlas`. | `python -m brainscore.data lana-atlas` prints how to obtain it; see the [LeBel2023 data page](../../brainscore/data/lebel2023/README.md). |

## Translating a registration

Translate only if you want features the classic interface lacks (several input types, interventions, closed-loop control). The parts map one to one:

| Classic | `BrainScoreModel` |
| --- | --- |
| `PytorchWrapper(identifier, model, preprocessing)` | `extractor={'vision': PytorchWrapper(identifier=..., model=..., preprocessing=...)}` |
| `ModelCommitment(..., region_layer_map={'IT': 'layer4'})` | `region_layer_map={'IT': 'layer4'}` |
| `behavioral_readout_layer='fc'` | `behavioral_readout_layer='fc'`, and `behavior_map={'behavior:choice': ('readout', 'argmax')}` if the model answers a choice (the readout gives probabilities; its choice is the most probable option) |
| `visual_degrees=8` | nothing: 8 is the default, and a registration states only a value that differs from the default |
| `HuggingfaceSubject(model_id, region_layer_mapping)` | `extractor={'text': TextWrapper(model, tokenizer)}` plus `region_layer_map` |
| `look_at(stimuli)`, `digest_text(text)` | `participate(session)` |

[Lesson 4](../../notebooks/lessons/04_bring_an_existing_model.ipynb) does this translation and checks that both versions record the same activity.

# Data

A **data plugin** holds the source files of a study: the stimuli that were shown and the responses that were recorded. A **benchmark** is an experiment over them: a protocol, the data it compares against, and a score. Keeping the two apart lets several benchmarks share one dataset. Lahner 2024, for example, backs a whole-cortex benchmark, a visual-ROI benchmark and a multimodal one.

## Load a dataset

This block downloads the public MajajHong2015 files (macaque V4 and IT) on first use and caches them. A hosted file that the request reaches is public; a refused request (403) means the file is private, and the load error names the part and the one command that builds it locally, or says that no local build exists. Brain-Score first tries your AWS credentials, from the places boto3 reads (`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, or `aws configure`), then an anonymous request.

```python
import brainscore

stimuli = brainscore.load_stimulus_set('hvm-public')              # what was shown
responses = brainscore.load_dataset('MajajHong2015.public')       # what was recorded
```

`load_dataset` looks in the unified registry first, then in the vision and language registries; `load_stimulus_set` looks in the unified registry, then in the vision registry. The data sets of the unified package load by the names of the table below. Some need arguments:

- `load_dataset('cneuromod-things', 'sub-01', 'FFA')`: a participant and a region.
- `load_dataset('cneuromod-mario', 'sub-01')` and `load_stimulus_set('cneuromod-mario', 'sub-01')`: a participant.
- `load_dataset('Algonauts2027-mario', 'sub-01')` and `load_stimulus_set('Algonauts2027-mario', 'sub-01')`, also `-mario3` and `-shinobi`: a participant.
- `load_dataset('things-eeg2', 'sub-01', 'test')`: a participant and a split.
- `load_dataset('hebart2023-things-fmri', 'sub-01')`: a participant.
- `load_dataset('allen2022-nsd', 'subj01')`, also `allen2022-nsd-means` and `allen2022-nsd-noise-ceiling`: a participant.
- `load_stimulus_set('allen2022-nsd-images', 'subj01')`: a participant.

To present your own images instead, build a stimulus set from a table with `stimulus_id` and `image_path` columns ([Wrap your model](wrap_your_model.md#try-it-on-your-own-images)).

A wrapper reads a stimulus file path only from the column names that the core catalog binds to its input (`brainscore_core.io_catalog.stimulus_columns()` gives each column and its channel), tried in the catalog's order, for example `image_path` for images and `audio_path` for sound; a table with none of them is refused with that list.

## Datasets in the unified package

| Dataset | Stimulus set | What it is | Files | Used by |
| --- | --- | --- | --- | --- |
| [`Lahner2024-fMRI`](../../brainscore/data/lahner2024/README.md), `-timeresolved`, `-timeresolved-events`, `-timeresolved-motion` | `BOLDMoments` | fMRI to 1,102 three-second videos (1,000 training-set, 102 test-set), as GLM betas and as TR time series with events and motion confounds; the hosted GLM betas and stimulus set hold 1,026 of the videos (933 and 93) | GLM betas and `BOLDMoments`: hosted, for the Brain-Score organization only, no local build; time series, events and motion: built locally from OpenNeuro (`Lahner2024-fMRI-timeresolved`, `Lahner2024-fMRI-timeresolved-motion`). The GLM betas and the time series assembly load with `BOLDMoments`: a user with no access to it cannot load these two assemblies yet | `Lahner2024-fMRI-naturalistic*` (GLM betas); the time series back the class `Lahner2024BOLDMoments_timeresolved`, which is not registered |
| [`LeBel2023-UTS03`](../../brainscore/data/lebel2023/README.md) | `LeBel2023-UTS03` (one row per TR), `LeBel2023-UTS03-words` (one row per word) | whole-cortex fMRI while listening to 25 stories, one participant | hosted, for the Brain-Score organization only; a local build needs the source pickle, which is on no public page (`LeBel2023-UTS03`) | [`LeBel2023-UTS03-encoding*`](../../brainscore/benchmarks/lebel2023/README.md) |
| [`Algonauts2025-{friends,friends-s7,ood}-sub{01,02,03,05}`](../../brainscore/data/algonauts2025/README.md) | `Algonauts2025-{friends,friends-s7,ood}` | Courtois NeuroMod fMRI while watching Friends and films, Schaefer 1,000 parcels | local: CC0, not hosted by Brain-Score | `Algonauts2025-friends-sub*`; the held-out `friends-s7` and `ood` splits have no fMRI and serve prediction export only (`brainscore.tools.algonauts2025_predictions`, see the [benchmark README](../../brainscore/benchmarks/algonauts2025/README.md)) |
| [`Algonauts2027-mario`, `-mario3`, `-shinobi`](../../brainscore/data/algonauts2027/README.md) | the same names (the whole scans inside each play video, one set for each participant) | Courtois NeuroMod fMRI while people play Super Mario Bros., Super Mario Bros. 3 and Shinobi III, 1134 parcels of the `cneuromod2026` atlas, TR 1.49 s | local: built from the challenge release, with the access that the challenge page states; packaged size 1.02 GB, 0.571 GB and 0.330 GB (`Algonauts2027-mario`, `Algonauts2027-mario3`, `Algonauts2027-shinobi`) | [`Algonauts2027-fMRI-mario-cortex`, `-mario3-cortex`, `-shinobi-cortex`](../../brainscore/benchmarks/algonauts2027/README.md) |
| [`EWoK-core-1.0`](../../brainscore/data/ewok/README.md) | `EWoK-core-1.0` | world-knowledge contrasts and their answer keys | local: gated text | `EWoK-core-1.0-logprobs`, `-choice` |
| [`allen2022-nsd`](../../brainscore/data/allen2022/README.md), `-means`, `-noise-ceiling` | `allen2022-nsd` (515 shared images), `allen2022-nsd-1000`, `allen2022-nsd-images` (one participant's own images) | Natural Scenes Dataset fMRI on the cortex surface, 8 participants | local: built from the public NSD store after its data access form (`allen2022-nsd`, `allen2022-nsd-images`); the shared image sets are the hosted sets of the vision benchmarks | [`Allen2022-fMRI-nsd-cortex-*`](../../brainscore/benchmarks/allen2022/README.md) |
| [`cneuromod-things`, `cneuromod-mario`](../../brainscore/data/cneuromod/README.md) | `cneuromod-things` (THINGS images), `cneuromod-mario` (the media of each TR) | Courtois NeuroMod fMRI: THINGS image trials (GLMsingle) and Super Mario play (TR time series) | local: built from the public CNeuroMod repositories (`cneuromod-things`, `cneuromod-mario`); the THINGS images from `things-images` | [`StLaurent2026-fMRI-things-*`](../../brainscore/benchmarks/stlaurent2026/README.md), [`Paugam2025-*`](../../brainscore/benchmarks/paugam2025/README.md) |
| [`Sun2025-second-order-motion`](../../brainscore/data/sun2025/README.md) | `Sun2025-second-order-motion` | human responses to second-order motion clips (40 scenes) | local: built from the public source (`Sun2025-second-order-motion`) | `Sun2025-motion-vector-error` |
| [`hebart2023-things-fmri`](../../brainscore/data/hebart2023/README.md) | `hebart2023-things-fmri` | single-trial fMRI of 3 participants to 8,740 THINGS images (Hebart et al. 2023), every voxel of each participant's brain mask in its own T1w space; the loader gives every voxel | hosted, the default of a new installation: the loader fetches the public hosted copy at the first use and checks its sha1; local: a build from the public OpenNeuro source (CC0, `hebart2023-things-fmri`), whose files the loader reads first when they are there. A failed fetch raises an error that names the build command; no local build starts by itself. The THINGS images come from `things-images` | [`Hebart2023-fMRI-things-cortex`](../../brainscore/benchmarks/hebart2023/README.md) |
| [`things-eeg2`](../../brainscore/data/things_eeg2/README.md) | `things-eeg2` | EEG of 10 participants to 16,740 THINGS images (Gifford et al. 2022) | hosted, for the Brain-Score organization only; built locally from the public OSF source (`things-eeg2`), with the THINGS images from `things-images` (`python -m brainscore.data package things-images --accept-licence`) | `Gifford2022-EEG-things`, `Gifford2022-EEG-things-3000` |
| [`Yeatman2021`](../../brainscore/data/roar_yeatman2021/README.md) | `Yeatman2021` | word and pseudoword images with human lexical decisions (ROAR) | hosted, for the Brain-Score organization only; no local build | `Yeatman2021-lexical_decision_answer-*`, `Yeatman2021-lexical_decision_readout-*` |

CogGym's experiments, human results and scoring code come from the authors' repository at a pinned commit. Brain-Score puts them in a folder at the first load, with CogGym's own environment ([the CogGym page](../../brainscore/data/coggym/README.md)).

A data set has one public name, its data identifier. `load_dataset` and `load_stimulus_set` take it, and `python -m brainscore.data package <data identifier>` builds it.

- A build that makes several data identifiers (the LeBel2023 recordings and their two stimulus sets) answers to each of them. It builds its whole output one time.
- A data identifier with no loader is build only: `things-images`, the atlases, the frames and sound tracks of Lahner2024, and the CNeuroMod time series that no benchmark reads yet.
- `python -m brainscore.data` lists each unified data identifier: its loaders or `build only`, its build command, and whether its source and its local files are found.
- `python -m brainscore.data <data identifier>` prints how to get its files.

## Plugins that need access

Most plugins load and score with no account. The plugins below need an access, a key, a file or a package that the install does not give. The variables are in the [install page](install.md#environment-variables).

| Plugin | What it needs | Where you get it |
| --- | --- | --- |
| NodeKit benchmarks (`NodeKit.DriftingGabor`, `NodeKit.TripletSimilarity`, `NodeKit.FaceArrangement`) | Read access to NodeKit's task repository on GitHub (`intelligence-observatory/umi-nkl`), which the plugin states is private, and git credentials for github.com. The first load clones it into `$BRAINSCORE_DATA_HOME/sources/nodekit/umi-nkl`. | Ask the owners of the repository for read access. |
| EWoK benchmarks (`EWoK-core-1.0-logprobs`, `EWoK-core-1.0-choice`) | The EWoK text, built locally; Brain-Score does not host it. Its source is the Hugging Face data set `ewok-core/ewok-core-1.0`, which needs approved access and a Hugging Face login, or the authors' paper checkout with the password of its archive (`EWOK_ARCHIVE_PASSWORD`). | Ask for access on the data set page, or get the password under the authors' terms; then follow the [EWoK data page](../../brainscore/data/ewok/README.md). |
| The Gemma 3 models of [the study](../../brainscore/models/umi_dev_models/README.md) (`gemma-3-4b_UMI-dev`, `gemma-3-12b_UMI-dev`, `gemma-3-27b_UMI-dev`) | The weights of `google/gemma-3-4b-it`, `-12b-it` and `-27b-it` from Hugging Face. If the model page is gated, the download needs the token of a Hugging Face account that accepted its terms. | On the model page, accept the terms of use if it asks you to; then log in with `hf auth login`, or set `HF_TOKEN`. |
| API models (`brainscore/models/api_closed`: the names that end in `-behavioral` or `-bedrock`) | A `-behavioral` model needs the key of its provider: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` or `OPENROUTER_API_KEY`. A `-bedrock` model needs AWS credentials with access to that model on Amazon Bedrock, in the region of `AWS_REGION` or of the AWS configuration. A load needs no key. A score sends a request for each answer that is not in the plugin's answer cache, and each request needs the key; an Anthropic answer is never cached. | An account with the provider; for Bedrock, access to the model in the AWS account. |
| VOneNet (`voneresnet-50-non_stochastic`) | The VOneNet package (GPL-3.0), which Brain-Score does not ship. The plugin loads its weights from the Brain-Score storage (`brainscore-storage`). | Install it by hand with the line of its `requirements.txt`: `pip install "vonenet @ git+https://github.com/dicarlolab/vonenet@3c3a0b24a4996dc9339e384bad7b97545c570cbb"`. The load error gives the command that installs that file. |
| The Mario environment (`brainscore.harnesses.mario`, `play_level`) | The Super Mario Bros. (NES) ROM, a file that you own. Brain-Score never downloads or stores it, and checks its SHA1. `play_level` also fetches the state of the level from the CNeuroMod store with DataLad, into `$BRAINSCORE_DATA_HOME/sources/cneuromod`: it needs DataLad and git-annex 10.20230126 or later, installed by hand. | Your own copy of the game; give its path as `rom`. For DataLad and git-annex, see the [CNeuroMod data page](../../brainscore/data/cneuromod/README.md). |
| CNeuroMod benchmarks (`StLaurent2026-fMRI-things-*`, `Paugam2025-*`) | DataLad and git-annex 10.20230126 or later, installed by hand; the build downloads the CNeuroMod repositories and makes the files locally. `StLaurent2026-fMRI-things-*` also needs the THINGS images (next row). | The build command checks both first and its message says how to install them; see the [CNeuroMod data page](../../brainscore/data/cneuromod/README.md). |
| THINGS images (`StLaurent2026-fMRI-things-*`, `Hebart2023-fMRI-things-cortex`, `Gifford2022-EEG-things`, `Gifford2022-EEG-things-3000`) | The images of the THINGS database (Hebart et al. 2019): a licensed, password-protected archive, `images_THINGS.zip` on https://osf.io/jum2f. Neither the CNeuroMod DataLad download nor the public THINGS EEG2 download has them. The benchmarks read them at `$BRAINSCORE_DATA_HOME/things-images`. Brain-Score hosts the Gifford2022 files with their images for its organization only, so a user outside the organization needs them for all three families. | Get the archive and its password under the terms of its OSF page; [Package a dataset from its source](#package-a-dataset-from-its-source) says how to put the images in place. |
| Algonauts2025 friends benchmarks (`Algonauts2025-friends-sub01`, `-sub02`, `-sub03`, `-sub05`, `-sub01-video`, `-sub01-video-audio`) | The Algonauts 2025 competition data (about 140 GB), which you download by hand with DataLad into `$BRAINSCORE_DATA_HOME/sources/algonauts2025` and then package locally. It needs DataLad, git-annex, ffmpeg and ffprobe, installed by hand. | The DataLad instructions of https://github.com/courtois-neuromod/algonauts_2025.competitors; then the [Algonauts2025 data page](../../brainscore/data/algonauts2025/README.md). |
| Algonauts2027 benchmarks (`Algonauts2027-fMRI-mario-cortex`, `-mario3-cortex`, `-shinobi-cortex`) | The fMRI time series and game events of the challenge release, which you get by hand and then package locally (`python -m brainscore.data package Algonauts2027-mario --source <release root>`, or `Algonauts2027-mario3`, `Algonauts2027-shinobi`). The packaged data are 1.02 GB (Super Mario Bros.), 0.571 GB (Super Mario Bros. 3) and 0.330 GB (Shinobi III). The media of the play videos are a second step, which needs PyAV (`pip install "av>=17.1,<19"`). | The access directions of https://algonautsproject.com/2027/data.html; then the [Algonauts2027 data page](../../brainscore/data/algonauts2027/README.md) and the [benchmark README](../../brainscore/benchmarks/algonauts2027/README.md). |
| Allen2022 benchmarks (`Allen2022-fMRI-nsd-cortex-*`) | Agreement to the NSD Terms and Conditions and the NSD Data Access form. The download needs no account. | The [Allen2022 data page](../../brainscore/data/allen2022/README.md) links the form. |
| Benchmarks on data that is hosted for the Brain-Score organization only | `Yeatman2021-lexical_decision_*` and `Lahner2024-fMRI-naturalistic*` have no local build, so a user outside the organization cannot run them. `LeBel2023-UTS03-encoding*` has a local build from a source that is on no public page. `Gifford2022-EEG-things` and `Gifford2022-EEG-things-3000` build locally from the public EEG files and the THINGS images (row above). | The access of each data set is in the [table of data sets](#datasets-in-the-unified-package). |
| `LeBel2023-UTS03-encoding-languagemask` | In addition to the LeBel2023 files, the LanA language atlas (Lipkin et al. 2022), a separate download from https://osf.io/kzwbh under its own terms, read at `$BRAINSCORE_DATA_HOME/lana-atlas`. | `python -m brainscore.data lana-atlas` prints how to obtain it; see the [LeBel2023 data page](../../brainscore/data/lebel2023/README.md). |

## Package a dataset from its source

One variable places all local unified data: `BRAINSCORE_DATA_HOME`. It is an absolute path or one that starts with `~` (default `~/brainscore-data`); an empty or relative value is refused. It holds:

- `sources/<folder>`: the original source of a build.
- One folder for each local data set: `algonauts2025-prepared`, `algonauts2027-mario`, `algonauts2027-mario3`, `algonauts2027-shinobi`, `ewok-core-1.0`, `lahner2024-frames`, `lahner2024-sound`, `lana-atlas`, `sun2025-prepared`, `things-images` and `destrieux-atlas`. `python -m brainscore.data package things-images --accept-licence` shows the THINGS licence, then puts the images there. nilearn fills `destrieux-atlas` at the first use. `python -m brainscore.data` lists each folder with its place.

To keep one data set on another drive, put a link at its place. Hosted files stay in the brainio cache (`$BRAINIO_HOME`, default `~/.brainio`). The hosted THINGS EEG2 files stay in `hosted/things-eeg2`, apart from the local build in `packaged/things-eeg2`. A loader reads the file of a local build when it is there, else the hosted file. A build publishes only files that passed its check, so the loader reads such a file as it is.

`package_data` builds a plugin's files from the original source, the way Brain-Score reads them.

1. **It finds the source.** It looks in the `source` argument, else `$BRAINSCORE_DATA_HOME/sources/<folder>`, else `~/brainscore-data/sources/<folder>`. `<folder>` is the builder's `folder`, for example `ewok` for `EWoK-core-1.0`; the README block of the build names it.
2. **It builds into a private folder** beside the output.
3. **It checks the files** (see below).
4. **It moves the build into place** only when it is complete and checked, so an output that exists is complete. The place is where the plugin's benchmarks read the data: a local folder `$BRAINSCORE_DATA_HOME/<folder>` (for example `~/brainscore-data/ewok-core-1.0`), or, for a hosted file, `$BRAINIO_HOME/<sha1>/<file name>`, where the loader reads it in place of the download. The `output` argument (`--output`) writes elsewhere.
5. **It says what remains.** The success message names any step that remains before the benchmark runs. For example, the tool of [`rajalingham2018-2afc`](../../brainscore/data/rajalingham2018_2afc/README.md) reads the files in the plugin folder, so its build is a check of them.

```python
from brainscore.data import package_data

# Build the EWoK files from the native table in ~/brainscore-data/sources/ewok,
# into the folder the EWoK benchmarks read
output = package_data('EWoK-core-1.0')

# Or name the source and the output folders
output = package_data('LeBel2023-UTS03', source='/data/litcoder', output='/data/lebel-build')
```

The same from a shell:

```bash
python -m brainscore.data                        # each data identifier: its loaders or build only, its build command
python -m brainscore.data package EWoK-core-1.0  # build one
```

When the source is missing, the error says what data is needed and from where, the access it needs, the folder and the files to put in it, and the tools and disk space.

Rules for an output that exists:

- A run into an output that exists is refused. To build again, delete the folder, then run the command again.
- To add one part, run `package <data identifier> --part <part>`. The part must not be in the output's `build.json`. A file that the parts share must have the same content as the copy in the output; else the run is refused before any change.
- `build.json` is written last. A part is complete when it lists it; a part that it does not list is built again over the files of a stopped run. `build.json` is a receipt for a person; no loader reads it.

When a build fails:

- If the check fails or stops, nothing reaches the output. The built files stay in the private folder (mode 0700), and the error gives its absolute path. No command reads, publishes or deletes that folder; delete it when you no longer need it.
- A build that fails before the check, or a step after the check that fails, keeps nothing.
- A hosted file is published last, only when it is the registered file, and never over an existing entry. If a later step fails, the published hosted files stay (they are the files that the loader would download), and the error names them.

After a build, `package_data` prints the size, sha1 and counts (rows, dimension sizes, items) of the first 20 files; `build.json` lists them for every file. It then checks each file against the plugin's expected record: the registered sha1, or the `data_packaging/expected.json` that a cloud run copied from its `build.json`. The first rule that applies decides:

| Result | When |
| --- | --- |
| `identical` | The sha1 is equal. |
| `same content, bytes differ` | The registered copy is on the machine and every value agrees in type and place: text, integers, coordinates, types, dimensions, infinities and missing values exactly, and each finite float within `TOLERANCE = 1e-6` (scaled by its size when that is above 1). Or no copy is here and the exact digest of the parsed content equals the recorded one. A table is read with `keep_default_na=False`. PNG, WAV, ZIP and other kinds are compared by bytes only. |
| `agrees with the record` | No copy is here, and the file agrees with the reference record in `expected.json`: names, dimensions, types, shapes, coordinates, the places of missing values and infinities exactly; the minimum, maximum, mean and standard deviation of each float array within `TOLERANCE * max(1, its largest absolute value)`; and the values at 20,000 positions from seed 0, each within `TOLERANCE`. The command prints the largest sampled difference. A difference at a position outside the sample that moves no statistic is not seen. |
| `no expected record` | The file has no record; the command prints its counts. |
| an error | It names the file and what differs, and nothing is moved. |

- The bytes of a written file can change between builds (the LeBel netCDF assembly does), so a content result is not an error.
- A hosted file reaches `$BRAINIO_HOME/<sha1>/<file name>` only when it is `identical`: the loader accepts only the registered bytes.
- The LeBel2023 loader and the Lahner2024 time-resolved loaders read `$BRAINIO_HOME/packaged/<name>` first when it exists, with no check at use (the build checked it once); else they ask for the hosted file.
- An input that no pinned record checks (a source that you give, such as THINGS images in `--source`) is listed in `build.json` under `not verified`, and the command prints it.
- The last lines say where the data is now, whether the benchmarks read it there (or the one step that remains), and the result of the check.
- A script reads the source and never changes it, and nothing is uploaded. Each plugin README's `## Rebuild` section states the same facts.

To add a data set of your own: [Add a data plugin](add_data.md).

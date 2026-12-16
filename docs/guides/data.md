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
- `load_dataset('things-eeg2', 'sub-01', 'test')`: a participant and a split.
- `load_dataset('allen2022-nsd', 'subj01')`, also `allen2022-nsd-means` and `allen2022-nsd-noise-ceiling`: a participant.
- `load_stimulus_set('allen2022-nsd-images', 'subj01')`: a participant.

To present your own images instead, build a stimulus set from a table with `stimulus_id` and `image_path` columns ([Wrap your model](wrap_your_model.md#try-it-on-your-own-images)).

A wrapper reads a stimulus file path only from the column names that the core catalog binds to its input (`brainscore_core.io_catalog.stimulus_columns`), tried in the catalog's order: `audio_path`, `audio_file_name`, `audio_file`, `audio` for sound; `video_path`, `video_file_name`, `video` for clips; `image_file_name`, `image_path`, `filename`, `image`, `vision` for images; a table with none of them is refused with that list.

## Datasets in the unified package

| Dataset | Stimulus set | What it is | Files | Used by |
| --- | --- | --- | --- | --- |
| `Lahner2024-fMRI`, `-timeresolved`, `-timeresolved-events`, `-timeresolved-motion` | `BOLDMoments` | fMRI to 1,102 three-second videos (1,000 training-set, 102 test-set), as GLM betas and as TR time series with events and motion confounds; the hosted GLM betas and stimulus set hold 1,026 of the videos (933 and 93) | GLM betas and `BOLDMoments`: hosted, for the Brain-Score organization only, no local build; time series, events and motion: built locally from OpenNeuro (`Lahner2024-fMRI-timeresolved`, `Lahner2024-fMRI-timeresolved-motion`). The GLM betas and the time series assembly load with `BOLDMoments`: a user with no access to it cannot load these two assemblies yet | `Lahner2024-fMRI-naturalistic*` (GLM betas); the time series back the class `Lahner2024BOLDMoments_timeresolved`, which is not registered |
| `LeBel2023-UTS03` | `LeBel2023-UTS03` (one row per TR), `LeBel2023-UTS03-words` (one row per word) | whole-cortex fMRI while listening to 25 stories, one participant | hosted, for the Brain-Score organization only; a local build needs the source pickle, which is on no public page (`LeBel2023-UTS03`) | `LeBel2023-UTS03-encoding*` |
| `Algonauts2025-{friends,friends-s7,ood}-sub{01,02,03,05}` | `Algonauts2025-{friends,friends-s7,ood}` | Courtois NeuroMod fMRI while watching Friends and films, Schaefer 1,000 parcels | local: CC0, not hosted by Brain-Score | `Algonauts2025-friends-sub*`; the held-out `friends-s7` and `ood` splits have no fMRI and serve prediction export only (`brainscore.tools.algonauts2025_predictions`, see the [benchmark README](../../brainscore/benchmarks/algonauts2025/README.md)) |
| `EWoK-core-1.0` | `EWoK-core-1.0` | world-knowledge contrasts and their answer keys | local: gated text | `EWoK-core-1.0-logprobs`, `-choice` |
| `allen2022-nsd`, `-means`, `-noise-ceiling` | `allen2022-nsd` (515 shared images), `allen2022-nsd-1000`, `allen2022-nsd-images` (one participant's own images) | Natural Scenes Dataset fMRI on the cortex surface, 8 participants | local: built from the public NSD store after its data access form (`allen2022-nsd`, `allen2022-nsd-images`); the shared image sets are the hosted sets of the vision benchmarks | `Allen2022-fMRI-nsd-cortex-*` |
| `cneuromod-things`, `cneuromod-mario` | `cneuromod-things` (THINGS images), `cneuromod-mario` (the media of each TR) | Courtois NeuroMod fMRI: THINGS image trials (GLMsingle) and Super Mario play (TR time series) | local: built from the public CNeuroMod repositories (`cneuromod-things`, `cneuromod-mario`); the THINGS images from `things-images` | `StLaurent2026-fMRI-things-*`, `Paugam2025-*` |
| `Sun2025-second-order-motion` | `Sun2025-second-order-motion` | human responses to second-order motion clips (40 scenes) | local: built from the public source (`Sun2025-second-order-motion`) | `Sun2025-motion-vector-error` |
| `things-eeg2` | `things-eeg2` | EEG of 10 participants to 16,740 THINGS images (Gifford et al. 2022) | hosted, for the Brain-Score organization only; built locally from the public OSF source (`things-eeg2`), with the THINGS images from `things-images` (`python -m brainscore.data package things-images --accept-licence`) | `Gifford2022-EEG-things`, `Gifford2022-EEG-things-3000` |
| `Yeatman2021` | `Yeatman2021` | word and pseudoword images with human lexical decisions (ROAR) | hosted, for the Brain-Score organization only; no local build | `Yeatman2021-lexical_decision_answer-*`, `Yeatman2021-lexical_decision_readout-*` |

CogGym's experiments, human results and scoring code come from the authors' repository at a pinned commit. Brain-Score puts them in a folder at the first load, with CogGym's own environment ([the CogGym page](../../brainscore/data/coggym/README.md)).

A data set has one public name, its data identifier. `load_dataset` and `load_stimulus_set` take it, and `python -m brainscore.data package <data identifier>` builds it.

- A build that makes several data identifiers (the LeBel2023 recordings and their two stimulus sets) answers to each of them. It builds its whole output one time.
- A data identifier with no loader is build only: `things-images`, the atlases, the frames and sound tracks of Lahner2024, and the CNeuroMod time series that no benchmark reads yet.
- `python -m brainscore.data` lists each unified data identifier: its loaders or `build only`, its build command, and whether its source and its local files are found.
- `python -m brainscore.data <data identifier>` prints how to get its files.

## Package a dataset from its source

One variable places all local unified data: `BRAINSCORE_DATA_HOME`. It is an absolute path or one that starts with `~` (default `~/brainscore-data`); an empty or relative value is refused. It holds:

- `sources/<folder>`: the original source of a build.
- One folder for each local data set: `algonauts2025-prepared`, `ewok-core-1.0`, `lahner2024-frames`, `lahner2024-sound`, `lana-atlas`, `sun2025-prepared`, `things-images` and `destrieux-atlas`. `python -m brainscore.data package things-images --accept-licence` shows the THINGS licence, then puts the images there. nilearn fills `destrieux-atlas` at the first use. `python -m brainscore.data` lists each folder with its place.

To keep one data set on another drive, put a link at its place. Hosted files stay in the brainio cache (`$BRAINIO_HOME`, default `~/.brainio`). The hosted THINGS EEG2 files stay in `hosted/things-eeg2`, apart from the local build in `packaged/things-eeg2`. A loader reads the file of a local build when it is there, else the hosted file. A build publishes only files that passed its check, so the loader reads such a file as it is.

`package_data` builds a plugin's files from the original source, the way Brain-Score reads them.

1. **It finds the source.** It looks in the `source` argument, else `$BRAINSCORE_DATA_HOME/sources/<folder>`, else `~/brainscore-data/sources/<folder>`. `<folder>` is the builder's `folder`, for example `ewok` for `EWoK-core-1.0`; the README block of the build names it.
2. **It builds into a private folder** beside the output.
3. **It checks the files** (see below).
4. **It moves the build into place** only when it is complete and checked, so an output that exists is complete. The place is where the plugin's benchmarks read the data: a local folder `$BRAINSCORE_DATA_HOME/<folder>` (for example `~/brainscore-data/ewok-core-1.0`), or, for a hosted file, `$BRAINIO_HOME/<sha1>/<file name>`, where the loader reads it in place of the download. The `output` argument (`--output`) writes elsewhere.
5. **It says what remains.** The success message names any step that remains before the benchmark runs. For example, the tool of `rajalingham2018-2afc` reads the files in the plugin folder, so its build is a check of them.

Rules for an output that exists:

- A run into an output that exists is refused. To build again, delete the folder, then run the command again.
- To add one part, run `package <data identifier> --part <part>`. The part must not be in the output's `build.json`. A file that the parts share must have the same content as the copy in the output; else the run is refused before any change.
- `build.json` is written last. A part is complete when it lists it; a part that it does not list is built again over the files of a stopped run. `build.json` is a receipt for a person; no loader reads it.

When a build fails:

- If the check fails or stops, nothing reaches the output. The built files stay in the private folder (mode 0700), and the error gives its absolute path. No command reads, publishes or deletes that folder; delete it when you no longer need it.
- A build that fails before the check, or a step after the check that fails, keeps nothing.
- A hosted file is published last, only when it is the registered file, and never over an existing entry. If a later step fails, the published hosted files stay (they are the files that the loader would download), and the error names them.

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

## Add a data plugin

```
brainscore/data/<name>/
    __init__.py          registration: data identifiers, loader functions and local assets, no I/O until called
    README.md            where the data come from, their license, how to cite them
    data_packaging/      the script that builds the plugin's files from the source data
```

The folder registers by its presence: a subpackage of `brainscore/data/` is imported when one of its data identifiers is asked for (an identifier on no literal registry line imports nothing; a read of the local assets, `brainscore.data.local.REGISTRY`, imports every data plugin folder). One exception: a plugin whose builder states `build=` (see below) also adds a tiny made-up source to the `SOURCES` mapping in `tests/test_data/test_data_packaging.py`, so that the packaging test runs the build; `test_every_builder_has_a_made_up_source_here` fails until you add it. A plugin in another package (another repository) registers when you import that package before you load it.

Register a loader for each assembly and each stimulus set:

```python
import numpy as np
import pandas as pd
import brainscore
from brainscore import data_registry, stimulus_set_registry
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


def load_stimuli():                 # read your stimulus table here
    return StimulusSet(pd.DataFrame({'stimulus_id': ['s0', 's1'],
                                     'image_path': ['s0.png', 's1.png']}))


def load_responses():               # read your recordings here
    return NeuroidAssembly(np.zeros((2, 3)), dims=['presentation', 'neuroid'],
                           coords={'stimulus_id': ('presentation', ['s0', 's1']),
                                   'condition': ('presentation', ['a', 'a']),
                                   'neuroid_id': ('neuroid', [0, 1, 2])})


# Register both under one data identifier, then load
data_registry['MyStudy2026'] = load_responses           # returns a DataAssembly
stimulus_set_registry['MyStudy2026'] = load_stimuli     # returns a StimulusSet
print(brainscore.load_dataset('MyStudy2026').shape)      # (2, 3)
```

Behavioral data (what participants answered) is a `BehavioralAssembly` with one row per
(participant, trial): `stimulus_id` and `participant` on `presentation`, the chosen label as
the value.

**Repeated trials.** Store one row per trial: `stimulus_id` and a `repetition` number
(0, 1, ...) on `presentation`, each pair once. Keep the trials in the assembly. A
split-half ceiling such as `internal_consistency` reads them and splits them by
`repetition`. The target of the metric is the mean of the trials of each stimulus, grouped
by every `presentation` coord except `repetition`:

```python
rng = np.random.RandomState(0)
signal = rng.randn(6, 4)                          # 6 images x 4 sites
trials = np.concatenate([signal + 0.3 * rng.randn(6, 4) for repetition in range(4)])
ids = [f'image{i}' for i in range(6)]
responses = NeuroidAssembly(trials, dims=['presentation', 'neuroid'],
                            coords={'stimulus_id': ('presentation', ids * 4),
                                    'object_name': ('presentation', ['cat', 'dog'] * 12),
                                    'repetition': ('presentation', np.repeat(range(4), 6)),
                                    'neuroid_id': ('neuroid', ['n0', 'n1', 'n2', 'n3']),
                                    'region': ('neuroid', ['IT'] * 4)})
ceiling = brainscore.load_metric('internal_consistency')(responses)
target = responses.multi_groupby(['stimulus_id', 'object_name']).mean(dim='presentation')
print(target.shape, round(float(ceiling), 2))     # one row per image
# (6, 4) 0.97
```

`templates/new_data/` is a complete data plugin with loaders for stimuli, recordings and
participant choices, image files and tests. Its test is `test.py` in the plugin folder.
Run it after each change to your data: it finds a missing image file, a missing
coordinate and a NaN in the measurements, with a message that names each.

Say how your files are built from the source: register a factory of a `DataBuilder` beside the registry lines, with your `data_packaging/` script as its command. `package_data` fills in `{source}` and `{output}`, runs the script, and prints the sha1 and counts of what it wrote.

```python
from brainscore import data_builder_registry
from brainscore.data import DataBuilder

# In brainscore/data/mystudy2026/__init__.py, beside the registry lines: a factory of the facts, under each
# data identifier that the build makes, in one statement
data_builder_registry['MyStudy2026'] = lambda: DataBuilder(
    source='https://example.org/mystudy2026; licence CC-BY 4.0',
    access='public, no account',
    layout='responses.mat and the stimuli/ folder, as the download unpacks',
    needs='scipy; 2 GB of disk; minutes',
    writes='assy_MyStudy2026.nc, stimulus_MyStudy2026.csv',
    reads='brainio',      # hosted files; or the name of a local asset; or empty for no local read place
    build='python -m brainscore.data.mystudy2026.data_packaging.package --source {source} --out {output}',
    requires=('responses.mat', 'stimuli'),
    sha1={'assy_MyStudy2026.nc': '<the sha1 your loader pins>'},
)

# The README section is generated from the same facts; paste it under "## Rebuild"
print(data_builder_registry['MyStudy2026']().readme('MyStudy2026'))
```

`requires` names what the source folder must hold; a source that lacks it gets the error with the facts above. A script reads the source and never changes it: it writes into `{output}`, and downloads or intermediate files go into `{work}`, a private folder removed after the build. A dataset that cannot be rebuilt yet states `cannot=` (what is known, what a maintainer needs); one that is read as published leaves out `build`. `tests/test_data/test_data_packaging.py` fails a data plugin without a declaration or with a README that differs from it, and prints the block to paste.

Hosted files are fetched once, checked against a sha1 and cached (see `brainscore/data/lebel2023/hosted.py`). Data you may not redistribute stays local: declare it as a `LocalAsset` in your plugin's `__init__.py`, so users get instructions instead of a missing-file error, and `python -m brainscore.data` lists it. Name the command that prepares it in `prepare`. Its place follows from its name: `$BRAINSCORE_DATA_HOME/<asset name>`. Read the location with `local.path(...)` when the data is needed, not at import. A second asset with the same name is refused.

```python
from brainscore.data import local

# In brainscore/data/mystudy2026/__init__.py, beside the registry lines.
MY_FILMS = local.register(local.LocalAsset(
    name='mystudy2026-films',                  # read at $BRAINSCORE_DATA_HOME/mystudy2026-films
    kind='stimuli',
    why_local='The films are licensed to each lab; Brain-Score may not share them.',
    source='https://example.org/mystudy2026',
    obtain='The 12 film files, about 4 GB.',
    prepare='python -m brainscore.data package MyStudy2026',
))

try:
    films = local.path(MY_FILMS.name)          # the folder, when it is there
except local.LocalDataMissing as missing:
    print(missing)                             # where to get it, where to put it, the command
```

A benchmark reaches its data only through `load_dataset` / `load_stimulus_set`, or the identifiers and constants a plugin's package exports. It never imports a plugin's modules; `tests/test_package/test_data_boundaries.py` checks this.

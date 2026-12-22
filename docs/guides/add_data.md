# Add a data plugin

A data plugin lets a benchmark load the files of a study by a data identifier. To load data that is there already, and for the access each data set needs, see [Data](data.md).

## What a data plugin provides

What was shown and what was measured, each registered under a data identifier:

| | What it is | Registry |
| --- | --- | --- |
| StimulusSet | what was shown, one row per stimulus | `stimulus_set_registry` |
| DataAssembly, neural | what was measured, `(presentation, neuroid)` | `data_registry` |
| DataAssembly, behavior | what participants answered, one row per (participant, trial) | `data_registry` |

Neither scores anything. A benchmark loads both and compares a model against them.

## The folder

```
brainscore/data/<name>/
    __init__.py          registration: data identifiers, loader functions and local assets, no I/O until called
    README.md            where the data come from, their license, how to cite them
    data_packaging/      the script that builds the plugin's files from the source data
    test_source.py       a tiny made-up source for each build, read by the packaging test only
```

The folder registers by its presence: a subpackage of `brainscore/data/` is imported when one of its data identifiers is asked for (an identifier on no literal registry line imports nothing; a read of the local assets, `brainscore.data.local.REGISTRY`, imports every data plugin folder). No file outside the folder changes. A plugin in another package (another repository) registers when you import that package before you load it.

## Loaders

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

**Reserved column names.** The name of a stimulus column decides what a model receives. A column with one
of these names is an input, and its value goes to the model:

| Input | Column names |
| --- | --- |
| Picture (`vision:image`) | `image_path`, `image_file_name`, `filename`, `image`, `vision` |
| Clip (`vision:video`) | `video_path`, `video_file_name`, `video` |
| Text (`text`) | `sentence`, `text` |
| Sound (`audio`) | `audio_path`, `audio_file_name`, `audio_file`, `audio` |

Do not use these names for other information: a note in a column `text` is shown to a language model as a
sentence, and makes text one more input of the benchmark. A name that is not in the table is information for the
benchmark, such as `object_name`. A model does not get the columns of an input that it does not take. A
package can add names ([A new channel](extend.md#a-new-channel)); `brainscore_core.io_catalog.stimulus_columns()` gives all of them.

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

## How the files are built

A user must be able to build the data of each benchmark on their own computer. The steps start from the authors' public release: the user accepts the authors' terms and downloads their files, and your `data_packaging/` steps make the same packaged files that the hosted benchmark reads, checked by a checksum or a small equality test. A benchmark never depends on a file that only Brain-Score can make. This matters most for data that Brain-Score cannot host. Keep the data in the space its authors released it in: a benchmark of many brain units states that space in its table of the units ([The table of the units](../reference/scores.md#the-table-of-the-units)).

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

### The made-up source

A test runs each build that states `build=` through the public command, on a tiny made-up source and with no network. The source is in your plugin folder, in `test_source.py`: a mapping `SOURCES` from a data identifier of the build to a function that writes the source files.

```python
# In brainscore/data/mystudy2026/test_source.py
import numpy as np
import pandas as pd

def make_source(tmp_path, monkeypatch, offline):
    """Two images and three units, in the layout that the builder states."""
    from scipy.io import savemat
    source = tmp_path / 'mystudy2026'
    (source / 'stimuli').mkdir(parents=True)
    savemat(source / 'responses.mat', {'responses': np.arange(6.0).reshape(2, 3)})
    pd.DataFrame({'image': ['a.png', 'b.png']}).to_csv(source / 'stimuli' / 'images.csv', index=False)
    return source

SOURCES = {'MyStudy2026': make_source}
```

- Write the files under `tmp_path`, with made-up values only: no line of the real data. Return the folder, or nothing when the script fetches its source itself.
- One data identifier of each build is enough. Two builds may name the same function.
- `monkeypatch` is the pytest fixture; use it to replace the pinned checksums of the real files. In `offline`, `offline.objects['<key>'] = <bytes>` is a made-up S3 object, and `offline.programs['aws'] = <function of the arguments>` answers for a program that reaches the network.
- The packaging test imports the file; your `__init__.py` and your loaders never do.

`tests/test_data/test_data_packaging.py` finds the file by its name. It fails for a build with no made-up source, and says which file needs it.

## Write the packaged files

A packaged assembly is one netCDF file. Write it with `write_netcdf` of core, not with `assembly.to_netcdf`: the axes of an assembly hold several coordinates each (a MultiIndex), which `to_netcdf` refuses. Write the stimulus table as a CSV file, with the file name of each stimulus and not its full path. With the `responses` of the example above:

```python
import tempfile
from pathlib import Path
from brainscore_core.supported_data_standards.brainio.packaging import write_netcdf

output = Path(tempfile.mkdtemp())               # {output} of your build
sha1 = write_netcdf(responses, output / 'assy_MyStudy2026.nc')
print(len(sha1))                                # pin this sha1 in the loader
# 40

# The loader of a local file
again = NeuroidAssembly.from_files(output / 'assy_MyStudy2026.nc')
print(again.shape, bool((again.values == responses.values).all()))
# (24, 4) True
```

`write_netcdf` leaves out attributes that are tables, such as `stimulus_set`: the loader puts it back (`assembly.attrs['stimulus_set'] = load_stimuli()`). The bytes of a netCDF file can differ between two builds of the same values, so the sha1 is that of the one file that is hosted.

## From local files to hosted files

You do not need hosted files to develop a benchmark or to open its pull request: a loader that reads the local build is enough. To have the files hosted:

1. **Ask.** Open an [issue](https://github.com/KartikP/brainscore-unified/issues) with the title "Host data: `<data identifier>`". A maintainer uploads the files; there is no upload command for a contributor. Do not attach data to the issue.
2. **Say in the issue:** the source and its licence, with the sentence that permits a copy to be shared; the build command (`python -m brainscore.data package <data identifier>`); and the name, size and sha1 of each file that it prints. The maintainer builds the files with that command, or asks you for a place to get them.
3. **You get back,** for each file: the bucket, the version id and the sha1. Put them in the loader, which then downloads the file once and refuses other bytes: `load_assembly_from_s3(identifier=..., version_id=..., sha1=..., bucket=..., cls=NeuroidAssembly, stimulus_set_loader=...)` for the assembly and `load_stimulus_set_from_s3(...)` for the stimuli, as in `brainscore/data/lahner2024/__init__.py`.

If the licence does not permit a copy, the files stay local: the next section.

## Hosted files and data you may not share

Hosted files are fetched once, checked against a sha1 and cached (see `brainscore/data/lebel2023/hosted.py`). Data you may not redistribute stays local: declare it as a `LocalAsset` in your plugin's `__init__.py`, so users get instructions instead of a missing-file error, and `python -m brainscore.data` lists it. Name the command that makes it from the download in `prepare`; the message then sends the user to the source folder of that build, `$BRAINSCORE_DATA_HOME/sources/<folder of the build>`, and not to the place of the asset, which the command writes. The place of the asset follows from its name: `$BRAINSCORE_DATA_HOME/<asset name>`. Read the location with `local.path(...)` when the data is needed, not at import. A second asset with the same name is refused.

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

Most registered datasets in this repository pull from hosted storage with pinned checksums so everyone scores
against byte-identical data; a dataset that may not be hosted is built on each machine from its source (`LocalDataMissing`
above). See the note at the bottom of `templates/new_data/data.py`, and
`brainscore/data/lahner2024/` for a complete worked example: hosted files loaded with their
pinned sha1, and the declaration of `Lahner2024-fMRI-timeresolved-motion`, whose one packaging
command builds its file from the public OpenNeuro source with `reads='brainio'`.

Pin the checksums. An unpinned dataset can change underneath a published score.

## What a benchmark reads

A benchmark reaches its data only through `load_dataset` / `load_stimulus_set`, or the identifiers and constants a plugin's package exports. It never imports a plugin's modules; `tests/test_package/test_data_boundaries.py` checks this.

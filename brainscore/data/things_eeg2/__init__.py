"""Data plugin for THINGS EEG2 (Gifford et al. 2022, NeuroImage 264:119754): 10 participants, 17 channels.

The packaging keeps the general form: every trial (presentation x sensor x time_bin), one file per participant
and split, and the image table. Brain-Score hosts the packaged files for its organization only
(``data.py``); a user without access packages them locally from OSF, with the THINGS images at the one
``things-images`` place. See ``README.md``.

Registered, with no I/O until called: dataset ``things-eeg2`` (``load_dataset('things-eeg2', participant, split)``)
and stimulus set ``things-eeg2``.
"""
from brainscore import data_builder_registry, data_registry, stimulus_set_registry
from brainscore.data import DataBuilder
from .data import load_stimulus_set, load_trials

data_builder_registry['things-eeg2'] = lambda: DataBuilder(
    source='THINGS EEG2, the preprocessed EEG data of OSF project 3jk45 (node anp5v, https://osf.io/anp5v) and '
           'its image_metadata.npy (node y63gw, https://osf.io/y63gw); Gifford et al. 2022, NeuroImage 264:119754. '
           'The images are those of the THINGS database (https://osf.io/jum2f, Hebart et al. 2019): research use '
           'only, no redistribution.',
    access='public, no account, for the EEG files (the command downloads them). The THINGS images: research use '
           'only under their licence; `python -m brainscore.data package things-images --accept-licence` shows the '
           'licence and puts them at `$BRAINSCORE_DATA_HOME/things-images`.',
    layout='none: the command downloads the EEG files and reads the THINGS images at '
           '`$BRAINSCORE_DATA_HOME/things-images` (one folder per concept: `aardvark/aardvark_01b.jpg`), where the '
           'loader reads them too; every image that image_metadata.npy names must be there. A source folder given '
           'with `--source` is read where it is: its `object_images/` folder in place of the things-images place, and '
           'its `osf/` folder with `image_metadata.npy` and `sub-XX.zip`; files it lacks are downloaded',
    needs='numpy, xarray, netCDF4; 10.7 GB to download (1.07 GB per participant, one on the disk at a time) and '
          'about 5 GB of output.',
    writes='`stimuli.csv` (one row per image: split, image_index, stimulus_id, concept, file, bytes, sha256), '
           '`sub-XX_training.nc` and `sub-XX_test.nc` per participant (presentation x sensor x time_bin, every '
           'trial, the source values and type), `files.csv` (each source file read and its sha256). A part: '
           '`sub-XX` (one participant, sub-01 to sub-10): its two files and its own `files.csv` under `sub-XX/`, '
           'where the loader reads them.',
    build='python -m brainscore.data.things_eeg2.data_packaging.package --source {source} --out {output} '
          '--work {work} --part {part}',
    fetches=True,
)


data_registry['things-eeg2'] = load_trials
stimulus_set_registry['things-eeg2'] = load_stimulus_set

"""Data plugin for THINGS EEG2 (Gifford et al. 2022, NeuroImage 264:119754): 10 participants, 17 channels.

The packaging keeps the general form: every trial (presentation x sensor x time_bin), one file per participant
and split, and the image table. Brain-Score hosts the packaged files for its organization only (``data.py``); a user
without access packages them locally from OSF, with the THINGS images at the one ``things-images`` place. See
``README.md``.

Registered, with no I/O until called: dataset ``things-eeg2`` (``load_dataset('things-eeg2', participant, split)``)
and stimulus set ``things-eeg2``; the builders ``things-eeg2`` and ``things-images`` (the THINGS images at the
``things-images`` place, after the user accepts their licence).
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
           'with `--source` is read where it is: its `object_images/` folder in place of the things-images place (no '
           'pinned record checks these images: build.json records them as not verified), and its `osf/` folder with '
           '`image_metadata.npy` and `sub-XX.zip`, each checked against the bytes and sha256 that OSF states; files '
           'it lacks are downloaded',
    needs='numpy, xarray, netCDF4; 10.7 GB to download (1.07 GB per participant, one on the disk at a time) and '
          '11.2 GB of output (11,241,579,719 bytes: the 23 files of packaged.sha256). Measured on a cloud machine '
          'with 16 CPUs and 124 GB of memory, with no credentials: 9.0 min for the whole command, 23 files, '
          '11.24 GB.',
    writes='`stimuli.csv` (one row per image: split, image_index, stimulus_id, concept, file, bytes, sha256), '
           '`sub-XX_training.nc` and `sub-XX_test.nc` per participant (presentation x sensor x time_bin, every '
           'trial, the source values and type), `files.csv` (the source files with the bytes and sha256 that OSF '
           'states). A part: `sub-XX` (one participant, sub-01 to sub-10): its two files at the same places, which '
           '`build.json` lists for the part; each run writes `stimuli.csv` and `files.csv`, which must equal the copies '
           'in the output.',
    build='python -m brainscore.data.things_eeg2.data_packaging.package --source {source} --out {output} '
          '--work {work} --part {part}',
    fetches=True,
)

data_builder_registry['things-images'] = lambda: DataBuilder(
    source='The THINGS images (Hebart et al. 2019): `images_THINGS.zip` of OSF project jum2f (https://osf.io/jum2f, '
           'file rdxy2), 5,022,473,688 bytes, sha256 fb5a7cac28a27ff1ff8b723f072ed4a8309bc807a5f481b001da93f4213f3d24 '
           '(as OSF states it). Licence: research and non-commercial use only; the images must not be distributed '
           'or changed without the permission of their owners (the LICENSE file of the project).',
    access='public, no account. The archive has a password, which the public file `password_images.txt` of the '
           'project gives with the licence sentence; the command reads it there. The command downloads the images '
           'only with `--accept-licence`: with that flag you accept their licence.',
    layout='none: the command downloads `password_images.txt` and the archive into a private work folder, deleted '
           'after the build. A source folder given with `--source` that has them in `osf/` is read where it is, '
           'each checked against the bytes and sha256 that OSF states',
    needs='5.0 GB to download and 5 GB of output (26,107 images); the unpack of the password archive is about '
          '3.6 MB/s in Python (measured on a laptop), so about 25 minutes. Measured on a cloud machine with 16 CPUs '
          'and 124 GB of memory, with no credentials: 48.5 min for the whole command, 26,107 images, 5.12 GB.',
    writes='the THINGS `object_images` folder: one folder per concept (`aardvark/aardvark_01b.jpg`), 26,107 images, '
           'each image that the CNeuroMod THINGS checksums name checked against its sha1. Read by things-eeg2 '
           '(packaging and loader) and cneuromod-things.',
    reads='things-images',
    build='python -m brainscore.data.things_eeg2.data_packaging.things_images --source {source} --out {output} '
          '--work {work} --accept-licence {accept}',
    fetches=True,
)


data_registry['things-eeg2'] = load_trials
stimulus_set_registry['things-eeg2'] = load_stimulus_set

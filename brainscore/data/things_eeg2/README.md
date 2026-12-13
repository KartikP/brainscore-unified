# THINGS EEG2 (Gifford et al. 2022)

The EEG responses of 10 participants to THINGS images: 17 occipital and parietal channels, 100 samples from
-200 to 790 ms (100 Hz). Training: 16,540 images (1,654 concepts x 10), 4 repetitions each. Test: 200 images
(200 other concepts), 80 repetitions each.

How the benchmarks read it (`data.py`): `load_dataset('things-eeg2', participant, split)` and
`load_stimulus_set('things-eeg2')` read the local build in `$BRAINSCORE_DATA_HOME/packaged/things-eeg2/` when its
`build.json` lists the file and the file has the bytes and sha1 recorded there. Any other file is read from
`$BRAINSCORE_DATA_HOME/hosted/things-eeg2/`, where a file that is not there is fetched from
`s3://brainscore-storage/brainscore-datasets/things_eeg2/v1/` with your AWS credentials and checked against its
sha256 (`packaged.sha256`). A fetch never writes into the local build folder. The hosted copy is for the
Brain-Score organization only. Without access, package the data on your machine with the command below. The
images are read at one place, `$BRAINSCORE_DATA_HOME/things-images`, which
`python -m brainscore.data package things-images --accept-licence` fills.

The packaged form is general: every trial is kept (presentation x sensor x time_bin), one file per participant
and split, in the type of the source; no value is changed (no z-score, no average). The steps the source already
applied are in the docstring of `data_packaging/package.py` and in the attributes of each file.

The images: the THINGS database (Hebart et al. 2019), research use only, no redistribution. The `things-images`
command shows that licence and downloads the images only with `--accept-licence`. The EEG command reads the images
at the `things-images` place (or `object_images/` of a folder given with `--source`) and refuses when an image
that `image_metadata.npy` names is missing.
Row i of each EEG array is file i of `image_metadata.npy` (the authors' `save_prepr` sorts the rows by image
condition; `stimuli.csv` gives the file of each row).

`osf_source.csv` holds the bytes and the sha256 that OSF states for each source file; a download and a file of a
source folder are checked against them.

## Rebuild

### things-eeg2

- Source: THINGS EEG2, the preprocessed EEG data of OSF project 3jk45 (node anp5v, https://osf.io/anp5v) and its image_metadata.npy (node y63gw, https://osf.io/y63gw); Gifford et al. 2022, NeuroImage 264:119754. The images are those of the THINGS database (https://osf.io/jum2f, Hebart et al. 2019): research use only, no redistribution.
- Access: public, no account, for the EEG files (the command downloads them). The THINGS images: research use only under their licence; `python -m brainscore.data package things-images --accept-licence` shows the licence and puts them at `$BRAINSCORE_DATA_HOME/things-images`.
- Needs: numpy, xarray, netCDF4; 10.7 GB to download (1.07 GB per participant, one on the disk at a time) and 11.2 GB of output (11,241,579,719 bytes: the 23 files of packaged.sha256).
- Command: `python -m brainscore.data package things-eeg2`. Source folder: none: the command downloads the EEG files and reads the THINGS images at `$BRAINSCORE_DATA_HOME/things-images` (one folder per concept: `aardvark/aardvark_01b.jpg`), where the loader reads them too, each checked against the build.json of the things-images build; every image that image_metadata.npy names must be there. A source folder given with `--source` is read where it is: its `object_images/` folder in place of the things-images place (no pinned record checks these images: build.json records them as not verified), and its `osf/` folder with `image_metadata.npy` and `sub-XX.zip`, each checked against the bytes and sha256 that OSF states; files it lacks are downloaded. Output (or `--output <new folder>`): `~/brainscore-data/packaged/things-eeg2`. A new run on this output says "nothing to do" when each file that its build.json lists agrees, and else builds it again in full. One part only: add `--part <part>` (a part as Writes states); a part that is absent or does not agree is built again in full, and a part whose shared tables differ from those of the output is refused. The command without `--part` builds every part again when any part or shared table differs, so it works in every state.
- Writes: `stimuli.csv` (one row per image: split, image_index, stimulus_id, concept, file, bytes, sha256), `sub-XX_training.nc` and `sub-XX_test.nc` per participant (presentation x sensor x time_bin, every trial, the source values and type), `files.csv` (the source files with the bytes and sha256 that OSF states). A part: `sub-XX` (one participant, sub-01 to sub-10): its two files at the same places, which `build.json` lists for the part; each run writes `stimuli.csv` and `files.csv` again.
- Check: the printed counts; no sha1 is recorded for these files

### things-images

- Source: The THINGS images (Hebart et al. 2019): `images_THINGS.zip` of OSF project jum2f (https://osf.io/jum2f, file rdxy2), 5,022,473,688 bytes, sha256 fb5a7cac28a27ff1ff8b723f072ed4a8309bc807a5f481b001da93f4213f3d24 (as OSF states it). Licence: research and non-commercial use only; the images must not be distributed or changed without the permission of their owners (the LICENSE file of the project).
- Access: public, no account. The archive has a password, which the public file `password_images.txt` of the project gives with the licence sentence; the command reads it there. The command downloads the images only with `--accept-licence`: with that flag you accept their licence.
- Needs: 5.0 GB to download and 5 GB of output (26,107 images); the unpack of the password archive is about 3.6 MB/s in Python (measured on a laptop), so about 25 minutes. The download time is not measured.
- Command: `python -m brainscore.data package things-images --accept-licence`. Source folder: none: the command downloads `password_images.txt` and the archive into a private work folder, deleted after the build. A source folder given with `--source` that has them in `osf/` is read where it is, each checked against the bytes and sha256 that OSF states. Output (or `--output <new folder>`): the folder the benchmarks read, `$BRAINSCORE_DATA_HOME/things-images` (`~/brainscore-data/things-images` by default). A new run on this output says "nothing to do" when each file that its build.json lists agrees, and else builds it again in full.
- Writes: the THINGS `object_images` folder: one folder per concept (`aardvark/aardvark_01b.jpg`), 26,107 images, each image that the CNeuroMod THINGS checksums name checked against its sha1. Read by things-eeg2 (packaging and loader) and cneuromod-things.
- Check: the printed counts; no sha1 is recorded for these files

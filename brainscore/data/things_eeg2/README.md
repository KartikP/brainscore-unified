# THINGS EEG2 (Gifford et al. 2022)

The EEG responses of 10 participants to THINGS images: 17 occipital and parietal channels, 100 samples from
-200 to 790 ms (100 Hz). Training: 16,540 images (1,654 concepts x 10), 4 repetitions each. Test: 200 images
(200 other concepts), 80 repetitions each.

How the benchmarks read it (`data.py`): `load_dataset('things-eeg2', participant, split)` and
`load_stimulus_set('things-eeg2')` read `$BRAINSCORE_DATA_HOME/packaged/things-eeg2/`. A file that is not there is
fetched from `s3://brainscore-storage/brainscore-datasets/things_eeg2/v1/` with your AWS credentials and checked
against its sha256 (`packaged.sha256`). The hosted copy is for the Brain-Score organization only (the images are
licensed). Without access, package the data on your machine with the command below; for the images, put the
THINGS `object_images` folder at `$BRAINSCORE_DATA_HOME/things-images`.

The packaged form is general: every trial is kept (presentation x sensor x time_bin), one file per participant
and split, in the type of the source; no value is changed (no z-score, no average). The steps the source already
applied are in the docstring of `data_packaging/package.py` and in the attributes of each file.

The images: the THINGS database (Hebart et al. 2019), research use only, no redistribution. The command takes
the folder that holds `object_images/` and refuses when an image that `image_metadata.npy` names is missing.
Row i of each EEG array is file i of `image_metadata.npy` (the authors' `save_prepr` sorts the rows by image
condition; `stimuli.csv` gives the file of each row).

`osf_source.csv` holds the sha256 that OSF states for each source file; a download is checked against it.

## Rebuild

### things-eeg2

- Source: THINGS EEG2, the preprocessed EEG data of OSF project 3jk45 (node anp5v, https://osf.io/anp5v) and its image_metadata.npy (node y63gw, https://osf.io/y63gw); Gifford et al. 2022, NeuroImage 264:119754. The images are those of the THINGS database (https://osf.io/jum2f, Hebart et al. 2019): research use only, no redistribution.
- Access: public, no account, for the EEG files (the command downloads them). The THINGS images: the password zip of https://osf.io/jum2f under its licence, obtained by the user.
- Hosted by Brain-Score: stimulus set `things-eeg2`: private; neural data `things-eeg2`: private.
- Needs: numpy, xarray, netCDF4; 10.7 GB to download (1.07 GB per participant, one on the disk at a time) and about 5 GB of output.
- Command: `python -m brainscore.data package things-eeg2` with the source in `~/brainscore-data/sources/things-eeg2` (or `--source <folder>`): the folder that holds the THINGS `object_images/` folder (one folder per concept: `aardvark/aardvark_01b.jpg`); every image that image_metadata.npy names must be there. An `osf/` folder beside it with `image_metadata.npy` and `sub-XX.zip` is read where it is; files it lacks are downloaded. Output (or `--output <new folder>`): `~/brainscore-data/packaged/things-eeg2`. One part only: add `--part <part>` (a part as Writes states); a part is added to an existing output. A stopped run keeps its built files for the next run of the command.
- Writes: `stimuli.csv` (one row per image: split, image_index, stimulus_id, concept, file, bytes, sha256), `sub-XX_training.nc` and `sub-XX_test.nc` per participant (presentation x sensor x time_bin, every trial, the source values and type), `files.csv` (each source file read and its sha256). A part: `sub-XX` (one participant, sub-01 to sub-10).
- Check: the printed counts; no sha1 is recorded for these files

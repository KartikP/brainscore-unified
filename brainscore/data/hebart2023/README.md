# THINGS-fMRI (Hebart et al. 2023)

The single-trial fMRI responses of 3 participants to 8,740 THINGS images of 720 concepts (Hebart et al. 2023, eLife
12:e82580), 12 sessions each. Fit images: 8,640 (the first 12 exemplars of each concept), each shown once. Test
images: 100 other images, each shown once in each of the 12 sessions. Catch trials are not in the release. Space: each
participant's own T1w space on the 2 mm functional grid; every voxel of the participant's brain mask.

How the benchmarks read it (`data.py`): `load_dataset('hebart2023-things-fmri', participant)` gives every trial of
the participant (presentation x neuroid) over every voxel of the brain mask; `load_session(participant, session)`
gives one session (`ses-01` to `ses-12`), so a reader holds one session at a time. `load_voxels(participant)` gives the whole voxel
table: place, noise ceilings (`nc_testset`: the noise ceiling of the test set, 12 repeats, in percent), pRF values and every region membership column (the 28 region labels, `IT` and the
180 `glasser-` areas). `load_stimulus_set('hebart2023-things-fmri')` gives the images. A file is read from the local
build in `$BRAINSCORE_DATA_HOME/packaged/hebart2023-things-fmri/` when it is there; else from
`$BRAINSCORE_DATA_HOME/hosted/hebart2023-things-fmri/`, where a file that is not there is fetched from the public
Brain-Score storage and checked against the sha1 that `data_packaging/expected.json` records (the record of the
47 files of one build; a local build with the command below is checked against the same record).

Index and regions. `voxel_id` is the authors' voxel index, kept as it is. `layout.json` of each participant states
whether the voxel coordinates of the table are the places of the mask voxels in C order (then
`nilearn.masking.unmask(values, mask)` puts the value of each voxel at its place) and whether they map one to one onto
the mask voxels (then a map puts each value at its `voxel_x`, `voxel_y`, `voxel_z`). The regions overlap; `region` is the first label of this
order that the voxel is in, else `other`: V1, V2, V3, hV4, VO1, VO2, LO1 (prf), LO2 (prf), TO1, TO2, V3a, V3b,
lFFA, rFFA, lOFA, rOFA, lSTS, rSTS, lEBA, rEBA, lPPA, rPPA, lRSC, rRSC, lTOS, rTOS, lLOC, rLOC. sub-03 has no
lSTS and rSTS columns. For any other mask, use the membership columns of `load_voxels`.

The packaged form keeps the release: every trial and every brain-mask voxel, by session, in the type of the source;
no value is changed (no z-score, no average). The steps of the source are in the docstring of
`data_packaging/package.py` and in the attributes of each file. The build stops when the release breaks one of its
rules (for example a test image that is not shown in each session): it fills in nothing.

The images: the THINGS database (Hebart et al. 2019), research use only, no redistribution. No packaged file holds
an image or its path: the images are read at the one `things-images` place, which
`python -m brainscore.data package things-images --accept-licence` fills after it shows their licence. Each image
must have the sha1 that `brainscore/data/cneuromod/things_images_sha1.csv` (exemplars 01 to 06) or
`things_images_sha1.csv` of this folder records.

`openneuro_source.csv` holds the bytes and the checksum that OpenNeuro states for each source file (snapshot
1.0.7): the md5 of its git-annex key, or the git blob sha1 of a file kept in git. A download and a file of a source
folder are checked against them.

## Rebuild

### hebart2023-things-fmri

- Source: THINGS-fMRI, OpenNeuro ds004192 snapshot 1.0.7 (https://openneuro.org/datasets/ds004192/versions/1.0.7), licence CC0: per participant the single-trial responses, the voxel table and the trial table of `derivatives/ICA-betas/sub-XX/voxel-metadata/` and the brain mask `derivatives/fmriprep/sub-XX/anat/sub-XX_space-T1w_mask.nii.gz`; Hebart et al. 2023, eLife 12:e82580. The images are those of the THINGS database (https://osf.io/jum2f, Hebart et al. 2019): research use only, no redistribution; they are not part of this build.
- Access: public, no account (the command downloads the files). The THINGS images, for the stimulus set: `python -m brainscore.data package things-images --accept-licence` shows their licence and puts them at `$BRAINSCORE_DATA_HOME/things-images`.
- Needs: numpy, pandas, xarray, netCDF4, h5py, nibabel; 47.0 GB to download (15.7, 16.9 and 14.1 GB of responses); about 50 GB of output and 17 GB of work space for one participant at a time; under 8 GB of memory (estimates, not measured).
- Command: `python -m brainscore.data package hebart2023-things-fmri`. Source folder: none: the command downloads the four files of each participant into `$BRAINSCORE_DATA_HOME/sources/openneuro-ds004192`, kept so that a stopped download continues. A source folder given with `--source` that holds them (flat, under their OpenNeuro names) is read where it is. Each file is checked against the bytes and checksum that OpenNeuro states (`openneuro_source.csv`). Output (or `--output <new folder>`): `~/brainscore-data/packaged/hebart2023-things-fmri`. A run into an output that exists is refused: to build again, delete the folder, then run the command again. One part only: add `--part <part>` (a part as Writes states); it adds a part that the build.json of the output does not list; a run whose shared files differ from those of the output is refused. The command without `--part` on an output that exists is refused, also when the output has parts.
- Writes: `stimuli.csv` (one row per image: stimulus_id, concept, split; no path), `files.csv` (the source files with the bytes and checksum that OpenNeuro states) and per participant `sub-XX/`: `voxels.csv` (the voxel table with `region`), the brain mask, `layout.json` (what the build found) and `ses-NN/trials.nc` for each of the 12 sessions (presentation x neuroid, every trial and every brain-mask voxel, the source values and type). A part: `sub-XX` (one participant, sub-01 to sub-03); each run writes `stimuli.csv` and `files.csv`, which must equal the copies in the output.
- Check: the sha1 and exact content digest of 47 files in `data_packaging/expected.json`; each other file: its counts or byte size in `build.json`

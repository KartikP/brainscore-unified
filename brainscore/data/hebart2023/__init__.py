"""Data plugin for THINGS-fMRI (Hebart et al. 2023, eLife 12:e82580): the single-trial responses of 3 participants
to 8,740 THINGS images, every voxel of each participant's brain mask in its own T1w space.

The packaging keeps the release as it is: every non-catch trial and every brain-mask voxel, by session, with the
voxel table (noise ceilings, region membership) and the brain mask. The loader gives every brain-mask voxel; the
benchmark decides which voxels count. The loader fetches the public hosted copy of the packaged files; a local build
from OpenNeuro (CC0) is read in its place when it is there. The images are the THINGS images at the one
``things-images`` place. See ``README.md``.

Registered, with no I/O until called: dataset ``hebart2023-things-fmri`` (``load_dataset('hebart2023-things-fmri',
participant)``), stimulus set ``hebart2023-things-fmri`` and its builder.
"""
from brainscore import data_builder_registry, data_registry, stimulus_set_registry
from brainscore.data import DataBuilder
from .data import load_stimulus_set, load_trials

data_builder_registry['hebart2023-things-fmri'] = lambda: DataBuilder(
    source='THINGS-fMRI, OpenNeuro ds004192 snapshot 1.0.7 (https://openneuro.org/datasets/ds004192/versions/1.0.7), '
           'licence CC0: per participant the single-trial responses, the voxel table and the trial table of '
           '`derivatives/ICA-betas/sub-XX/voxel-metadata/` and the brain mask '
           '`derivatives/fmriprep/sub-XX/anat/sub-XX_space-T1w_mask.nii.gz`; Hebart et al. 2023, eLife 12:e82580. '
           'The images are those of the THINGS database (https://osf.io/jum2f, Hebart et al. 2019): research use '
           'only, no redistribution; they are not part of this build.',
    access='public, no account (the command downloads the files). The THINGS images, for the stimulus set: '
           '`python -m brainscore.data package things-images --accept-licence` shows their licence and puts them '
           'at `$BRAINSCORE_DATA_HOME/things-images`.',
    layout='none: the command downloads the four files of each participant into '
           '`$BRAINSCORE_DATA_HOME/sources/openneuro-ds004192`, kept so that a stopped download continues. A source '
           'folder given with `--source` that holds them (flat, under their OpenNeuro names) is read where it is. '
           'Each file is checked against the bytes and checksum that OpenNeuro states (`openneuro_source.csv`)',
    needs='numpy, pandas, xarray, netCDF4, h5py, nibabel; 47.0 GB to download (15.7, 16.9 and 14.1 GB of '
          'responses); about 50 GB of output and 17 GB of work space for one participant at a time; under 8 GB '
          'of memory (estimates, not measured).',
    writes='`stimuli.csv` (one row per image: stimulus_id, concept, split; no path), `files.csv` (the source files '
           'with the bytes and checksum that OpenNeuro states) and per participant `sub-XX/`: `voxels.csv` (the voxel '
           'table with `region`), the brain mask, `layout.json` (what the build found) and '
           '`ses-NN/trials.nc` for each of the 12 sessions (presentation x neuroid, every trial and every '
           'brain-mask voxel, the source values and type). A part: `sub-XX` (one participant, sub-01 to sub-03); '
           'each run writes `stimuli.csv` and `files.csv`, which must equal the copies in the output.',
    build='python -m brainscore.data.hebart2023.data_packaging.package --source {source} --out {output} '
          '--work {work} --part {part}',
    fetches=True,
)

data_registry['hebart2023-things-fmri'] = load_trials
stimulus_set_registry['hebart2023-things-fmri'] = load_stimulus_set

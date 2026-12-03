"""Data plugin for the Natural Scenes Dataset (Allen et al. 2022) on the cortex surface.

The packaging keeps every fsaverage vertex and every image of a participant, so region forms and
whole-cortex forms read the same files. Brain-Score hosts none of the response files: a user packages
them locally from the NSD store. The images are the hosted stimulus sets of the brainscore_vision
Allen2022 benchmarks: the 515 images of all 8 participants, or the 1,000 of participants 1, 2, 5 and 7.
See ``README.md``.
"""
from functools import partial

from brainscore import data_builder_registry, data_registry, stimulus_set_registry
from brainscore.data.packaging import DataBuilder

data_builder_registry['allen2022-nsd'] = lambda: DataBuilder(
    source='the Natural Scenes Dataset, https://naturalscenesdataset.org (Allen et al. 2022, Nature Neuroscience '
           '25:116-126): the single-trial responses of the NSD experiment on the fsaverage surface, version 3 '
           '(betas_fithrf_GLMdenoise_RR), with the noise ceiling files, the experiment design and the fsaverage '
           'atlas labels. The NSD Terms and Conditions apply.',
    access='public store, after you agree to the NSD Terms and Conditions and fill out the NSD Data Access form '
           '(https://cvnlab.slite.page/p/dC~rBTjqjb/How-to-get-the-data). No account is needed for the download.',
    layout='none: the script downloads the files it needs from the public NSD store into '
           '`$BRAINSCORE_DATA_HOME/sources/nsd`; a stopped run resumes with the files that are there, and the '
           'session files of a participant are deleted when that participant is packaged. A folder with the layout '
           'of the NSD store (`nsddata_betas/`, `nsddata/`) given as the source is read where it is, and nothing '
           'in it is deleted.',
    needs='nibabel, scipy; per participant 28 to 37 GB to download (on the disk for one participant at a time) '
          'and 17 GB of output, 279 GB to download and 127 GB of output for all 8; measured on a laptop '
          'from files on a local disk: about 3 minutes per participant, 4 GB of memory.',
    writes='`vertices.npz` (hemisphere, vertex index, atlas labels, a mask for each of V1, V2, V4, IT) and per '
           'participant `subjAA/`: `betas_mean.npy` (images x 327,684 vertices: each vertex z-scored within its '
           'session, the mean over the repetitions that have data), `shared_per_rep.npy` (the 1000 shared images by '
           'repetition), `ncsnr.npy`, `n_reps.npy`, `nsd_id.npy`, `missing.npz`, `done.json`. A part: `subjAA` '
           '(one participant, subj01 to subj08).',
    build='python -m brainscore.data.allen2022.data_packaging.package --source {source} --out {output} --part {part}',
    fetches=True,
)


def _trials(participant, noise_ceiling=0.0, root=None):
    from .data import load_trials
    return load_trials(participant, noise_ceiling, root)


def _stimuli(n_images=515):
    from .data import load_stimulus_set
    return load_stimulus_set(n_images)


def _noise_ceilings(participant, root=None):
    from .data import noise_ceilings
    return noise_ceilings(participant, root)


data_registry['allen2022-nsd'] = _trials
data_registry['allen2022-nsd-noise-ceiling'] = _noise_ceilings     # per vertex, from ncsnr.npy alone
stimulus_set_registry['allen2022-nsd'] = _stimuli
stimulus_set_registry['allen2022-nsd-1000'] = partial(_stimuli, 1000)      # every shared image (4 participants)

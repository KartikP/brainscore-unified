"""Read the packaged Natural Scenes Dataset surface responses (``load_dataset('allen2022-nsd', participant)``)
and the images of the Allen2022 benchmarks (``load_stimulus_set('allen2022-nsd')``)."""
from pathlib import Path

import numpy as np

NAME = 'allen2022-nsd'
REPETITIONS = 3     # the released noise ceiling is converted for the mean of 3 repetitions


def packaged(root=None) -> Path:
    """The folder ``package_data('allen2022-nsd')`` wrote: ``root``, or its default place."""
    from brainscore.data.local import LocalDataMissing, data_home
    folder = Path(root) if root is not None else data_home() / 'packaged' / NAME
    if not folder.is_dir():
        raise LocalDataMissing(f"{folder} does not exist. Package the data first: `brainscore.data.package_data("
                               f"'{NAME}', part='subj01')`, one call per participant (see brainscore/data/allen2022/README.md).")
    return folder


def stimulus_id(nsd_id) -> str:
    """The identifier of an NSD image in the stimulus sets: ``nsd_03049`` for the 0-indexed id 3049."""
    return f'nsd_{int(nsd_id):05d}'


def load_trials(participant: str, noise_ceiling: float = 0.0, root=None):
    """The responses of ``participant`` to the 1000 shared images, by repetition: ``presentation`` (image and
    repetition, 3 rows per image) x ``neuroid`` (vertex), float32, each vertex z-scored within its session.
    Only the vertices whose released noise ceiling (percent, for the mean of 3 repetitions) is above
    ``noise_ceiling``. NaN: the image has no such repetition, or the vertex has no data in that session."""
    import xarray as xr
    folder = packaged(root) / participant
    if not (folder / 'done.json').is_file():
        raise FileNotFoundError(f"{folder} is not a packaged participant: `package_data('{NAME}', part='{participant}')`.")
    ceiling = noise_ceilings(participant, root)
    kept = np.flatnonzero(ceiling > noise_ceiling)
    by_repetition = np.load(folder / 'shared_per_rep.npy', mmap_mode='r')
    images, repetitions = by_repetition.shape[:2]
    values = np.asarray(by_repetition[:, :, kept]).reshape(images * repetitions, len(kept))
    vertices = np.load(packaged(root) / 'vertices.npz')
    ids = [stimulus_id(i) for i in np.load(folder / 'nsd_id.npy')[:images]]
    return xr.DataArray(values, dims=['presentation', 'neuroid'], coords={
        'stimulus_id': ('presentation', np.repeat(ids, repetitions)),
        'repetition': ('presentation', np.tile(np.arange(1, repetitions + 1), images)),
        'neuroid_id': ('neuroid', [f'{participant}_{h}_{v}' for h, v in
                                   zip(vertices['hemisphere'][kept], vertices['vertex_index'][kept])]),
        'vertex': ('neuroid', kept),        # the column in the packaged files: left hemisphere, then right
        'hemisphere': ('neuroid', vertices['hemisphere'][kept]),
        'vertex_index': ('neuroid', vertices['vertex_index'][kept]),
        'noise_ceiling': ('neuroid', ceiling[kept])})


def noise_ceilings(participant: str, root=None) -> np.ndarray:
    """The released noise ceiling of each vertex of ``participant`` (percent, for the mean of 3 repetitions;
    0 for a vertex without one), from ``ncsnr.npy`` alone: no response is read."""
    ncsnr = np.load(packaged(root) / participant / 'ncsnr.npy')
    return np.nan_to_num(100 * ncsnr ** 2 / (ncsnr ** 2 + 1 / REPETITIONS))


STIMULUS_SETS = {515: 'Allen2022_fmri_stim', 1000: 'Allen2022_fmri_4subj_stim'}


def load_stimulus_set(n_images: int = 515):
    """Shared images of the NSD experiment, from the hosted stimulus sets of the brainscore_vision Allen2022
    benchmarks: ``stimulus_id``, ``nsd_id``, ``image_path`` and ``split``, the split of those benchmarks.

    ``n_images=515``: the images that all 8 participants saw three times (412 ``train``, 103 ``test``).
    ``n_images=1000``: every shared image (800 ``train``, 200 ``test``); only participants 1, 2, 5 and 7 saw each
    of them three times."""
    if n_images not in STIMULUS_SETS:
        raise ValueError(f'n_images is {n_images!r}; the hosted sets are {sorted(STIMULUS_SETS)}.')
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    from brainscore_vision import load_stimulus_set as load_vision_stimulus_set
    parts = []
    for split in ('train', 'test'):
        hosted = load_vision_stimulus_set(f'{STIMULUS_SETS[n_images]}_{split}')
        parts.append(pd.DataFrame({'stimulus_id': hosted['stimulus_id'].values, 'nsd_id': hosted['nsd_id'].values,
                                   'image_path': [str(hosted.get_stimulus(i)) for i in hosted['stimulus_id']],
                                   'split': split}))
    table = pd.concat(parts, ignore_index=True)
    stimuli = StimulusSet(table)
    stimuli.identifier = NAME if n_images == 515 else f'{NAME}-{n_images}'
    stimuli.stimulus_paths = dict(zip(table['stimulus_id'], table['image_path']))
    return stimuli

"""Read the packaged Natural Scenes Dataset surface responses (``load_dataset('allen2022-nsd', participant)``)
and the images of the Allen2022 benchmarks (``load_stimulus_set('allen2022-nsd')``)."""
from pathlib import Path

import numpy as np

NAME = 'allen2022-nsd'
REPETITIONS = 3     # the released noise ceiling is converted for the mean of 3 repetitions


def packaged(root=None, name: str = NAME) -> Path:
    """The folder ``package_data(name)`` wrote: ``root``, or its default place."""
    from brainscore.data.local import LocalDataMissing, data_home
    folder = Path(root) if root is not None else data_home() / 'packaged' / name
    if not folder.is_dir():
        raise LocalDataMissing(f"{folder} does not exist. Package the data first: `brainscore.data.package_data("
                               f"'{name}', part='subj01')`, one call per participant (see brainscore/data/allen2022/README.md).")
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
        'HCP_MMP1': ('neuroid', vertices['HCP_MMP1'][kept]),      # the cortex area; 0: none (the medial wall)
        'noise_ceiling': ('neuroid', ceiling[kept])})


def noise_ceilings(participant: str, root=None) -> np.ndarray:
    """The released noise ceiling of each vertex of ``participant`` (percent, for the mean of 3 repetitions;
    0 for a vertex without one), from ``ncsnr.npy`` alone: no response is read."""
    folder = packaged(root) / participant
    if not (folder / 'done.json').is_file():
        raise FileNotFoundError(f"{folder} is not a packaged participant: `package_data('{NAME}', part='{participant}')`.")
    ncsnr = np.load(folder / 'ncsnr.npy')
    return np.nan_to_num(100 * ncsnr ** 2 / (ncsnr ** 2 + 1 / REPETITIONS))


def load_image_means(participant: str, noise_ceiling: float = 0.0, root=None):
    """The responses of ``participant`` to each of its images (the 1,000 shared, then its own): ``presentation``
    (image, in the order of the experiment design) x ``neuroid`` (vertex), float32, the mean over the repetitions
    that have data of the responses z-scored within each session (``betas_mean.npy``). Only the vertices whose
    noise ceiling is above ``noise_ceiling``, as ``load_trials``. NaN: no data."""
    import xarray as xr
    folder = packaged(root) / participant
    if not (folder / 'done.json').is_file():
        raise FileNotFoundError(f"{folder} is not a packaged participant: `package_data('{NAME}', part='{participant}')`.")
    ceiling = noise_ceilings(participant, root)
    kept = np.flatnonzero(ceiling > noise_ceiling)
    means = np.load(folder / 'betas_mean.npy', mmap_mode='r')
    values = np.empty((means.shape[0], len(kept)), dtype=np.float32)
    for first in range(0, means.shape[0], 500):            # in blocks of rows: the file is read once, not held
        values[first:first + 500] = means[first:first + 500][:, kept]
    vertices = np.load(packaged(root) / 'vertices.npz')
    return xr.DataArray(values, dims=['presentation', 'neuroid'], coords={
        'stimulus_id': ('presentation', [stimulus_id(i) for i in np.load(folder / 'nsd_id.npy')]),
        'n_repetitions': ('presentation', np.load(folder / 'n_reps.npy')),
        'neuroid_id': ('neuroid', [f'{participant}_{h}_{v}' for h, v in
                                   zip(vertices['hemisphere'][kept], vertices['vertex_index'][kept])]),
        'vertex': ('neuroid', kept), 'hemisphere': ('neuroid', vertices['hemisphere'][kept]),
        'vertex_index': ('neuroid', vertices['vertex_index'][kept]), 'HCP_MMP1': ('neuroid', vertices['HCP_MMP1'][kept]),
        'noise_ceiling': ('neuroid', ceiling[kept])})


IMAGES = f'{NAME}-images'


def load_own_stimulus_set(participant: str, root=None):
    """``load_stimulus_set('allen2022-nsd-images', participant)``, the images of ``participant``
    (``package_data('allen2022-nsd-images', part=...)``): its own images
    (``split`` ``train``) and the 1,000 shared (``test``), in the order of the experiment design;
    ``stimulus_id``, ``nsd_id``, ``image_path``, ``split``."""
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    folder = packaged(root, IMAGES)
    if not (folder / participant / 'done.json').is_file():
        raise FileNotFoundError(f"{folder} has no images of {participant}: `package_data('{IMAGES}', part='{participant}')`.")
    table = pd.read_csv(folder / participant / 'stimuli.csv')
    table['image_path'] = [str(folder / file) for file in table.pop('image_file')]
    stimuli = StimulusSet(table.drop(columns='pixels_sha1'))
    stimuli.identifier = f'{IMAGES}-{participant}'
    stimuli.stimulus_paths = dict(zip(table['stimulus_id'], table['image_path']))
    return stimuli


STIMULUS_SETS = {515: 'Allen2022_fmri_stim', 1000: 'Allen2022_fmri_4subj_stim'}
FOLDS = Path(__file__).parent / 'folds.csv'     # made by data_packaging/folds.py


def load_stimulus_set(n_images: int = 515):
    """Shared images of the NSD experiment, from the hosted stimulus sets of the brainscore_vision Allen2022
    benchmarks: ``stimulus_id``, ``nsd_id``, ``image_path`` and ``split``, the split of those benchmarks; from
    ``folds.csv``: ``fold`` (1 to 5; fold 1 is the ``test`` images, folds 2 to 5 a fixed cut of the ``train``
    images) and ``scene_group`` (1 to 5, groups of the shared images by their COCO labels).

    ``n_images=515``: the images that all 8 participants saw three times (412 ``train``, 103 ``test``).
    ``n_images=1000``: every shared image (800 ``train``, 200 ``test``); only participants 1, 2, 5 and 7 saw each
    of them three times."""
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    table = hosted_table(n_images)
    folds = pd.read_csv(FOLDS, index_col='stimulus_id').loc[table['stimulus_id']]
    for column in (f'fold_{n_images}', 'scene_group'):      # an empty value is NaN, which is not in 1 to 5
        unknown = folds.index[~folds[column].isin(range(1, 6))]
        if len(unknown):
            raise ValueError(f'{FOLDS.name}: {column} of {len(unknown)} of the {n_images} images is empty or not 1 to '
                             f'5 (for example {unknown[0]}: {folds.loc[unknown[0], column]}).')
    table['fold'] = folds[f'fold_{n_images}'].to_numpy().astype(int)
    table['scene_group'] = folds['scene_group'].to_numpy()
    if not np.array_equal(table['fold'] == 1, table['split'] == 'test'):
        raise ValueError(f'{FOLDS.name}: fold 1 of the {n_images} images is not the test images of the hosted split.')
    stimuli = StimulusSet(table)
    stimuli.identifier = NAME if n_images == 515 else f'{NAME}-{n_images}'
    stimuli.stimulus_paths = dict(zip(table['stimulus_id'], table['image_path']))
    return stimuli


def hosted_table(n_images: int):
    """The hosted stimulus sets of ``n_images`` as one table, ``train`` then ``test`` (``load_stimulus_set``)."""
    if n_images not in STIMULUS_SETS:
        raise ValueError(f'n_images is {n_images!r}; the hosted sets are {sorted(STIMULUS_SETS)}.')
    import pandas as pd
    from brainscore_vision import load_stimulus_set as load_vision_stimulus_set
    parts = []
    for split in ('train', 'test'):
        hosted = load_vision_stimulus_set(f'{STIMULUS_SETS[n_images]}_{split}')
        parts.append(pd.DataFrame({'stimulus_id': hosted['stimulus_id'].values, 'nsd_id': hosted['nsd_id'].values,
                                   'image_path': [str(hosted.get_stimulus(i)) for i in hosted['stimulus_id']],
                                   'split': split}))
    return pd.concat(parts, ignore_index=True)

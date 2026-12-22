"""A made-up THINGS-fMRI release in the layout of OpenNeuro ds004192 (no download): per participant the trial table,
the voxel table (both comma-separated, as the release), the response table in the pandas 'fixed' layout and the brain
mask, with their record (bytes and checksum) in ``PINNED``."""
import pickle

import numpy as np
import pandas as pd

from brainscore.data.hebart2023.data_packaging.source import PARTICIPANTS, checksum, file_name

SESSIONS = 12
TEST_IMAGES = ['candelabra_14s', 'mango_13s']
CONCEPTS = ['candelabra', 'mango', 'dog']
MASK_SHAPE = (3, 4, 5)
TRIAL_COLUMNS = ['trial_type', 'session', 'run', 'subject_id', 'trial_id', 'stimulus', 'concept']
LABELS = ['V1', 'V2', 'V3', 'hV4', 'VO1', 'VO2', 'LO1 (prf)', 'LO2 (prf)', 'TO1', 'TO2', 'V3b', 'V3a', 'lEBA', 'rEBA',
          'lFFA', 'rFFA', 'lOFA', 'rOFA', 'lSTS', 'rSTS', 'lPPA', 'rPPA', 'lRSC', 'rRSC', 'lTOS', 'rTOS', 'lLOC',
          'rLOC', 'IT', 'glasser-V1', 'glasser-p9-\n46v']       # the column order of the release, with a line break
PINNED = {}     # the OpenNeuro record of the made-up source files: file name to its row


def trials(participant: str, rng) -> pd.DataFrame:
    """Per session: 2 fit images shown once and the 2 test images, in a shuffled order."""
    rows = []
    for session in range(1, SESSIONS + 1):
        fit = [f'{CONCEPTS[(session + i) % 3]}_{session:02d}{"bs"[i]}' for i in range(2)]
        shown = [('train', image) for image in fit] + [('test', image) for image in TEST_IMAGES]
        for place in rng.permutation(len(shown)):
            kind, image = shown[place]
            rows.append({'trial_type': kind, 'session': session, 'run': 1 + len(rows) % 2,
                         'subject_id': int(participant[-1]), 'trial_id': len(rows), 'stimulus': f'{image}.jpg',
                         'concept': image.rsplit('_', 1)[0]})
    return pd.DataFrame(rows)[TRIAL_COLUMNS]


def voxels(mask: np.ndarray, rng) -> pd.DataFrame:
    places = np.argwhere(mask)
    n = len(places)
    table = pd.DataFrame({'voxel_id': np.arange(n), 'subject_id': 1, 'voxel_x': places[:, 0],
                          'voxel_y': places[:, 1], 'voxel_z': places[:, 2],
                          'nc_singletrial': rng.uniform(0, 5, n), 'nc_testset': np.linspace(0, 40, n)})
    table.loc[3, 'nc_testset'] = 10.0          # exactly at the limit: a row that does not count
    for label in LABELS:
        table[label] = 0
    table.loc[[5, 6], 'V1'] = 1
    table.loc[[6, 7], 'lFFA'] = 1         # voxel 6 is in V1 and lFFA: its region is V1, the first of the order
    table.loc[[7, 8], 'V3b'] = 1          # voxel 7 is in lFFA and V3b: V3b comes first in the order
    table.loc[[7, 9], 'IT'] = 1
    return table


def _pickled(group, name: str, labels: list) -> None:
    """Labels of mixed type as PyTables writes them for pandas: one pickled object array (a VLArray of ObjectAtom)."""
    import h5py
    data = np.frombuffer(pickle.dumps(np.array(labels, dtype=object), pickle.HIGHEST_PROTOCOL), dtype=np.uint8)
    dataset = group.create_dataset(name, shape=(1,), dtype=h5py.vlen_dtype(np.uint8))
    dataset[0] = data
    dataset.attrs.update({'CLASS': b'VLARRAY', 'PSEUDOATOM': b'object'})


def write_responses(path, values: np.ndarray, order: np.ndarray, voxels_first: bool = True, labels: str = 'text',
                    one_block: bool = False) -> None:
    """The pandas 'fixed' layout of a frame of ``voxel_id`` and one column per trial, the trial columns in ``order``.
    ``labels='pickled'``: integer trial ids, so the mixed labels are pickled (the layout of the release);
    ``one_block``: ``voxel_id`` is a float column of the one block of the trials."""
    import h5py
    n_voxels, n_trials = values.shape
    with h5py.File(path, 'w') as handle:
        group = handle.create_group('ResponseData')
        group.attrs.update({'pandas_type': b'frame', 'pandas_version': b'0.15.2', 'ndim': 2,
                            'nblocks': 1 if one_block else 2})
        trial_labels = [int(t) for t in order] if labels == 'pickled' else [str(t) for t in order]
        if labels == 'pickled':
            _pickled(group, 'axis0', ['voxel_id'] + trial_labels)
        else:
            group['axis0'] = np.array([b'voxel_id'] + [t.encode() for t in trial_labels])
        group['axis1'] = np.arange(n_voxels)
        block = values[:, order]
        items = trial_labels
        if one_block:
            block, items = np.hstack([block[:, :1], np.arange(n_voxels)[:, None], block[:, 1:]]), \
                trial_labels[:1] + ['voxel_id'] + trial_labels[1:]
        if labels == 'pickled':
            _pickled(group, 'block0_items', items)
        else:
            group['block0_items'] = np.array([str(t).encode() for t in items])
        group['block0_values'] = block if voxels_first else block.T
        group['block0_values'].attrs['transposed'] = 1
        if not one_block:
            group['block1_items'] = np.array([b'voxel_id'])
            group['block1_values'] = np.arange(n_voxels)[:, None]


def write_mask(path, mask: np.ndarray) -> None:
    import nibabel
    nibabel.save(nibabel.Nifti1Image(mask.astype(np.uint8), np.eye(4)), str(path))


def pin(path) -> None:
    kind = 'git-blob-sha1' if path.name.endswith('stimulus-metadata.tsv') else 'md5'
    PINNED[path.name] = {'participant': path.name[:6], 'url': path.as_uri(), 'bytes': str(path.stat().st_size),
                         'checksum': f'{kind}:{checksum(path, kind)}'}


def make_source(folder, participants=PARTICIPANTS, change=None, voxels_first=True, labels='pickled') -> dict:
    """The four files of each participant, flat, and their record in ``PINNED``; returns the responses of each
    participant (voxels x trials in trial id order). The response labels are pickled, as in the release. ``change(participant, kind, table)`` may change a table in place
    before it is written."""
    folder.mkdir(parents=True, exist_ok=True)
    responses = {}
    for index, participant in enumerate(participants):
        rng = np.random.default_rng(index)
        mask = np.zeros(MASK_SHAPE, bool)
        mask.flat[rng.choice(mask.size, 20, replace=False)] = True
        trial_table, voxel_table = trials(participant, rng), voxels(mask, rng)
        if change is not None:
            change(participant, 'trials', trial_table)
            change(participant, 'voxels', voxel_table)
        values = rng.standard_normal((len(voxel_table), len(trial_table)))
        trial_table.to_csv(folder / file_name(participant, 'trials'), index=False)
        voxel_table.to_csv(folder / file_name(participant, 'voxels'), index=False)
        write_responses(folder / file_name(participant, 'responses'), values,
                        rng.permutation(len(trial_table)), voxels_first, labels)
        write_mask(folder / file_name(participant, 'mask'), mask)
        responses[participant] = values
    for path in sorted(folder.iterdir()):
        pin(path)
    return responses


def three_participants(tmp_path, monkeypatch, offline):
    from brainscore.data.hebart2023.data_packaging import source
    PINNED.clear()
    make_source(tmp_path / 'hebart2023', participants=('sub-01', 'sub-02', 'sub-03'))
    monkeypatch.setattr(source, 'openneuro_record', lambda: dict(PINNED))
    return tmp_path / 'hebart2023'


SOURCES = {'hebart2023-things-fmri': three_participants}

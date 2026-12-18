"""Package the THINGS-fMRI single-trial responses (Hebart et al. 2023, eLife 12:e82580);
``package_data('hebart2023-things-fmri', part='sub-01')`` runs this.

    python -m brainscore.data.hebart2023.data_packaging.package --source <folder> --out <new folder>
        --work <folder> [--part sub-01]

The source is OpenNeuro ``ds004192`` snapshot 1.0.7 (CC0), four files of each participant (``openneuro_source.csv``):
the single-trial responses ``derivatives/ICA-betas/sub-XX/voxel-metadata/sub-XX_task-things_voxel-wise-responses.h5``
(a pandas table: one row per voxel of the brain mask, ``voxel_id`` and one column per trial; catch trials are not in
it), the voxel table ``..._voxel-metadata.tsv`` (place, noise ceilings, pRF values, region membership), the trial
table ``..._stimulus-metadata.tsv`` (both are comma-separated despite their name) and the brain mask
``derivatives/fmriprep/sub-XX/anat/sub-XX_space-T1w_mask.nii.gz``. A file is read from the source folder when it is
there (flat, under its OpenNeuro name), else downloaded into ``$BRAINSCORE_DATA_HOME/sources/openneuro-ds004192``
(kept, so that a stopped download continues and a rebuild downloads nothing). A file read or downloaded is checked
against the bytes and the checksum that OpenNeuro states (the md5 of its git-annex key, or the git blob sha1 of a
file kept in git) before it is used: a file that differs stops the build.

Checks that stop the build: a trial type other than ``train`` and ``test``; sessions other than 1 to 12 (a whole
absent session stops the build); a trial id that is not 0..n-1 or that the responses do not have; a ``train`` image shown more than once; a ``test`` image that is not shown once in each
session (the message names the image and its sessions: an absent repeat stops the build, nothing is filled in); an
image that is both ``train`` and ``test``; an image whose name does not start with its concept; a voxel table whose
``voxel_id`` is not 0..n-1 in its row order or differs from the voxel ids of the responses; a brain mask whose voxel
count differs from the voxel table; a region column whose values are not 0 and 1; a response layout other than the
one expected (the message names what was found).

The source values are not changed: no z-score, no average. Two column names of the voxel table hold a line break
(``glasser-p9-\\n46v``, ``glasser-a9-\\n46v``); it is removed in ``voxels.csv``.

Output (``--out``):

- ``stimuli.csv``: one row per image (8,740 for the release): ``stimulus_id`` (the file stem, ``aardvark_01b``),
  ``concept`` and ``split`` (``fit``: the images shown once; ``test``: the images shown in each session). No path:
  the images are read at the ``things-images`` place. Shared by the parts: each part writes it from its own trial
  table, and the build refuses a part whose images differ.
- ``files.csv``: the source files of every participant with the bytes and checksum that OpenNeuro states.
- per participant ``sub-XX/``: ``voxels.csv`` (the voxel table, one row per voxel of the brain mask in ``voxel_id``
  order, with ``region``, the first region of ``REGIONS`` that the voxel is in, else ``other``, and ``stored``,
  ``nc_testset`` strictly above 10 percent); ``sub-XX_space-T1w_mask.nii.gz`` (the brain mask,
  unchanged); ``layout.json`` (what the build found: the layout and type of the responses, the counts, whether the
  voxel coordinates of the table are the places of the mask voxels in C order, the order in which
  ``nilearn.masking.unmask(values, mask)`` puts the values, and whether they map one to one onto the mask voxels); and ``ses-NN/trials.nc`` for each session:
  ``presentation`` x ``neuroid``, every trial of the session in ``trial_id`` order and every voxel of the brain mask,
  the source values in their source type. ``presentation``: ``stimulus_id``, ``concept``, ``trial_id``,
  ``trial_type``, ``split``, ``session``, ``run``, ``repetition`` (a test image: its place among its 12 trials, by
  session; a fit image: 1); ``neuroid``: ``voxel_id``.

Memory: the responses are read in blocks of ``--rows`` voxels (default 16,384: 1.3 GB of float64 for 9,840 trials)
and put, through a file of ``--work`` (trials x voxels, about 16 GB, deleted after the build), into one session at
a time (1.4 GB): under 8 GB in all.
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from brainscore.data.hebart2023.data_packaging.source import (KINDS, PARTICIPANTS, Responses, by_trial, fetch,
                                                              file_name)

# The region labels of the voxel table, in the order of the approved design: a voxel's ``region`` is the first
# label it is in. The labels overlap; voxels.csv keeps every membership column.
REGIONS = ('V1', 'V2', 'V3', 'hV4', 'VO1', 'VO2', 'LO1 (prf)', 'LO2 (prf)', 'TO1', 'TO2', 'V3a', 'V3b',
           'lFFA', 'rFFA', 'lOFA', 'rOFA', 'lSTS', 'rSTS', 'lEBA', 'rEBA', 'lPPA', 'rPPA', 'lRSC', 'rRSC',
           'lTOS', 'rTOS', 'lLOC', 'rLOC')
MEMBERSHIP_PREFIXES = ('glasser-',)       # with REGIONS and IT: the membership columns checked to be 0 and 1
STORED_ABOVE = 10.0     # percent: a voxel is stored (benchmark rows) when its released nc_testset is above this
TRIAL_COLUMNS = ('trial_type', 'session', 'run', 'subject_id', 'trial_id', 'stimulus', 'concept')
SPLITS = {'train': 'fit', 'test': 'test'}
SESSIONS = tuple(range(1, 13))     # every participant has these 12 sessions; each test image is shown once in each
SOURCE_STEPS = ('OpenNeuro ds004192 1.0.7, derivatives/ICA-betas: single-trial betas of the authors (Hebart et al. '
                '2023, Methods "fMRI data preprocessing" and "Single-trial response estimation": fMRIPrep, ICA '
                'denoising, a GLM with one regressor per trial and a voxel-wise HRF, catch trials left out). '
                'Packaging changed no value.')


# --- the tables ----------------------------------------------------------------------------------------

def trial_table(path: Path, participant: str) -> pd.DataFrame:
    """The trial table in ``trial_id`` order, checked, with ``stimulus_id``, ``split`` and ``repetition``."""
    table = pd.read_csv(path)
    if tuple(table.columns) != TRIAL_COLUMNS:
        raise ValueError(f'{path.name}: columns {list(table.columns)}, not the expected {list(TRIAL_COLUMNS)}')
    kinds = set(table['trial_type'])
    if not kinds <= set(SPLITS):
        raise ValueError(f'{path.name}: trial types {sorted(kinds)}; only {sorted(SPLITS)} are expected (catch '
                         'trials are not in the table of the release)')
    table = table.sort_values('trial_id', kind='stable').reset_index(drop=True)
    if not np.array_equal(table['trial_id'].to_numpy(), np.arange(len(table))):
        raise ValueError(f'{path.name}: the trial ids are not 0..{len(table) - 1}')
    table['stimulus_id'] = [Path(str(name)).stem for name in table['stimulus']]
    wrong = [name for name, concept in zip(table['stimulus_id'], table['concept'])
             if name.rsplit('_', 1)[0] != concept]
    if wrong:
        raise ValueError(f'{path.name}: {len(wrong)} images whose name does not start with their concept '
                         f'(for example {wrong[0]})')
    train, test = table[table['trial_type'] == 'train'], table[table['trial_type'] == 'test']
    shown = train['stimulus_id'].value_counts()
    if (shown > 1).any():
        raise ValueError(f'{participant}: {int((shown > 1).sum())} fit images are shown more than once '
                         f'(for example {shown[shown > 1].index[0]})')
    both = sorted(set(train['stimulus_id']) & set(test['stimulus_id']))
    if both:
        raise ValueError(f'{participant}: {len(both)} images are both fit and test images (for example {both[0]})')
    sessions = sorted(int(session) for session in table['session'].unique())
    if sessions != list(SESSIONS):
        raise ValueError(f'{participant}: the trial table has the sessions {sessions}, not the 12 sessions '
                         f'{list(SESSIONS)}: the build stops, it fills in no session')
    for image, rows in test.groupby('stimulus_id'):
        if sorted(rows['session']) != sessions:
            raise ValueError(f'{participant}: test image {image} is shown in sessions {sorted(rows["session"])}, '
                             f'not once in each of the {len(sessions)} sessions {sessions}: the build stops, it '
                             'fills in no repeat')
    table['split'] = table['trial_type'].map(SPLITS)
    table['repetition'] = 1
    order = test.sort_values(['session', 'trial_id']).groupby('stimulus_id').cumcount() + 1
    table.loc[order.index, 'repetition'] = order.to_numpy()
    return table


def stimuli(table: pd.DataFrame) -> pd.DataFrame:
    """One row per image: ``stimulus_id``, ``concept``, ``split``; identifiers only, no path."""
    images = table.drop_duplicates('stimulus_id')[['stimulus_id', 'concept', 'split']]
    return images.sort_values('stimulus_id').reset_index(drop=True)


def voxel_table(path: Path) -> pd.DataFrame:
    """The voxel table in ``voxel_id`` order, checked, with ``region`` and ``stored``."""
    table = pd.read_csv(path)
    table.columns = [str(column).replace('\n', '') for column in table.columns]
    if not np.array_equal(table['voxel_id'].to_numpy(), np.arange(len(table))):
        raise ValueError(f'{path.name}: voxel_id is not 0..{len(table) - 1} in the row order')
    members = [c for c in table.columns if c in REGIONS or c == 'IT' or c.startswith(MEMBERSHIP_PREFIXES)]
    values = table[members].to_numpy()
    if not np.isin(values, (0, 1)).all():
        bad = [c for c in members if not table[c].isin((0, 1)).all()]
        raise ValueError(f'{path.name}: the region columns {bad[:5]} hold values other than 0 and 1')
    region = np.full(len(table), 'other', dtype=object)
    for label in reversed([label for label in REGIONS if label in table.columns]):
        region[table[label].to_numpy() == 1] = label
    table['region'] = region
    table['stored'] = table['nc_testset'].to_numpy() > STORED_ABOVE
    return table


# --- the mask ----------------------------------------------------------------------------------------

def mask_facts(path: Path, voxels: pd.DataFrame) -> dict:
    """The voxel count of the mask (it must equal the table); whether the coordinates of the table are the places of
    the mask voxels in C order (the order of ``nilearn.masking.unmask``); and whether they are a one-to-one map onto
    the mask voxels (distinct, inside the mask), the map to use when the order differs. Neither stops the build:
    ``layout.json`` records them, and a map of values reads them."""
    import nibabel
    mask = np.asarray(nibabel.load(str(path)).dataobj) > 0
    places = np.argwhere(mask)
    if len(places) != len(voxels):
        raise ValueError(f'{path.name}: {len(places)} brain-mask voxels, {len(voxels)} rows in the voxel table')
    table = voxels[['voxel_x', 'voxel_y', 'voxel_z']].to_numpy()
    same = np.all(places == table, axis=1)
    inside = np.all((table >= 0) & (table < mask.shape), axis=1)
    one_to_one = bool(inside.all() and mask[tuple(table.T)].all() and len(np.unique(table, axis=0)) == len(table))
    return {'mask voxels': int(len(places)), 'mask shape': list(mask.shape),
            'coordinates are the mask places in C order': bool(same.all()),
            'first voxel that differs': None if same.all() else int(np.argmin(same)),
            'coordinates map one to one onto the mask voxels': one_to_one}


# --- the output --------------------------------------------------------------------------------------

def session_assembly(values: np.ndarray, rows: pd.DataFrame, voxel_ids: np.ndarray, participant: str,
                     source: dict):
    import xarray as xr
    return xr.DataArray(
        values, dims=('presentation', 'neuroid'),
        coords={'stimulus_id': ('presentation', rows['stimulus_id'].astype(str).to_numpy()),
                'concept': ('presentation', rows['concept'].astype(str).to_numpy()),
                'trial_id': ('presentation', rows['trial_id'].to_numpy()),
                'trial_type': ('presentation', rows['trial_type'].astype(str).to_numpy()),
                'split': ('presentation', rows['split'].astype(str).to_numpy()),
                'session': ('presentation', rows['session'].to_numpy()),
                'run': ('presentation', rows['run'].to_numpy()),
                'repetition': ('presentation', rows['repetition'].to_numpy()),
                'voxel_id': ('neuroid', voxel_ids)},
        attrs={'participant': participant, 'space': 'native-T1w', 'source_file': source['file'],
               'source_checksum': source['checksum'], 'source_steps': SOURCE_STEPS,
               'dataset': 'THINGS-fMRI (Hebart et al. 2023, eLife 12:e82580), OpenNeuro ds004192 1.0.7, CC0'})


def _csv(path: Path, header: list, lines: list) -> None:
    with path.open('w', newline='') as handle:
        csv.writer(handle).writerows([header, *lines])


def package_participant(participant: str, source: Path, output: Path, work: Path, rows: int, read: list) -> pd.DataFrame:
    paths = {kind: fetch(file_name(participant, kind), source, read) for kind in KINDS}
    sources = {kind: next(r for r in read if r['file'] == file_name(participant, kind)) for kind in KINDS}
    trials = trial_table(paths['trials'], participant)
    voxels = voxel_table(paths['voxels'])
    folder = output / participant
    folder.mkdir(parents=True, exist_ok=True)
    layout = {'participant': participant, 'trials': len(trials), 'voxels': len(voxels),
              'fit trials': int((trials['split'] == 'fit').sum()), 'test trials': int((trials['split'] == 'test').sum()),
              'sessions': int(trials['session'].nunique()), 'stored voxels': int(voxels['stored'].sum()),
              **mask_facts(paths['mask'], voxels)}
    responses = Responses(paths['responses'], len(voxels), len(trials))
    table = by_trial(responses, work, rows)
    layout['responses'] = {key: (list(value) if isinstance(value, tuple) else value)
                           for key, value in responses.layout.items()}
    for session, rows_of in trials.groupby('session', sort=True):
        target = folder / f'ses-{int(session):02d}' / 'trials.nc'
        target.parent.mkdir(parents=True, exist_ok=True)
        data = session_assembly(np.asarray(table[rows_of['trial_id'].to_numpy()]), rows_of,
                                voxels['voxel_id'].to_numpy(), participant, sources['responses'])
        data.to_netcdf(target)
        print(f'{participant} ses-{int(session):02d}: {dict(data.sizes)} {data.dtype} -> {target.relative_to(output)}',
              flush=True)
        del data
    del table
    (work / f'{responses.path.stem}.trials-by-voxels.npy').unlink()
    voxels.to_csv(folder / 'voxels.csv', index=False)
    shutil.copyfile(paths['mask'], folder / paths['mask'].name)
    (folder / 'layout.json').write_text(json.dumps(layout, indent=2, default=str) + '\n')
    return trials


def package(source: Path, output: Path, work: Path, part: str = '', rows: int = 16384) -> None:
    if part and part not in PARTICIPANTS:
        raise ValueError(f'unknown part {part!r}; one of {", ".join(PARTICIPANTS)}')
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    from brainscore.data.hebart2023.data_packaging import source as record_of
    record, read, images = record_of.openneuro_record(), [], None
    _csv(output / 'files.csv', ['participant', 'file', 'bytes', 'checksum'],
         [[row['participant'], name, row['bytes'], row['checksum']] for name, row in record.items()])
    for participant in (part,) if part else PARTICIPANTS:
        table = stimuli(package_participant(participant, source, output, work, rows, read))
        if images is not None and not images.equals(table):
            raise ValueError(f'{participant} saw other images than the participants before it')
        images = table
    images.to_csv(output / 'stimuli.csv', index=False)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--part', default='')
    parser.add_argument('--rows', default=16384, type=int, help='voxels read at a time')
    args = parser.parse_args(argv)
    package(args.source, args.out, args.work, args.part, args.rows)


if __name__ == '__main__':
    main(sys.argv[1:])

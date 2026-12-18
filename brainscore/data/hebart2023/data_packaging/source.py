"""Read the THINGS-fMRI source files of OpenNeuro ds004192 snapshot 1.0.7: the record of each file, the checked
download, and the single-trial responses by blocks of voxels.

``openneuro_record()`` reads ``openneuro_source.csv``: the participant, path, address, bytes and checksum that
OpenNeuro states for each file (the md5 of its git-annex key, or the git blob sha1 of a file kept in git). ``fetch``
gives a file from a source folder (flat, its OpenNeuro name) or downloads it into the kept downloads folder
(``$BRAINSCORE_DATA_HOME/sources/openneuro-ds004192``, so that a cut download continues and a rebuild downloads
nothing); either is checked before it is used, and a file that differs stops the build. ``Responses`` reads the
response table (a pandas table: one row per voxel, ``voxel_id`` and one column per trial) by rows with h5py, and
``by_trial`` turns it into trials x voxels in a file of the work folder.
"""
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

PARTICIPANTS = ('sub-01', 'sub-02', 'sub-03')
KINDS = {'trials': 'task-things_stimulus-metadata.tsv', 'voxels': 'task-things_voxel-metadata.tsv',
         'responses': 'task-things_voxel-wise-responses.h5', 'mask': 'space-T1w_mask.nii.gz'}
DOWNLOADS = 'openneuro-ds004192'      # the folder under $BRAINSCORE_DATA_HOME/sources that keeps the downloads
RECORD = Path(__file__).parents[1] / 'openneuro_source.csv'


def openneuro_record() -> dict:
    """``{file: row}`` of ``openneuro_source.csv``: the participant, path, address, bytes and checksum that OpenNeuro
    states for each source file (snapshot 1.0.7)."""
    with RECORD.open() as handle:
        return {row['file']: row for row in csv.DictReader(handle)}


def file_name(participant: str, kind: str) -> str:
    return f'{participant}_{KINDS[kind]}'


def checksum(path: Path, kind: str) -> str:
    """``md5`` of the bytes, or ``git-blob-sha1``: the sha1 of ``blob <bytes>\\0`` and the bytes, as git names a
    file it keeps (OpenNeuro states it for a file that is not in git-annex)."""
    digest = hashlib.md5() if kind == 'md5' else hashlib.sha1()
    if kind == 'git-blob-sha1':
        digest.update(f'blob {Path(path).stat().st_size}\0'.encode())
    elif kind != 'md5':
        raise ValueError(f'unknown checksum kind {kind!r}')
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def _checked(path: Path, row: dict, shown: Path | None = None) -> str:
    kind, expected = row['checksum'].split(':', 1)
    size = path.stat().st_size
    if size != int(row['bytes']):
        raise RuntimeError(f'{shown or path}: {size} bytes, not the {row["bytes"]} bytes that OpenNeuro states '
                           f'(openneuro_source.csv): use the file of {row["url"]} unchanged.')
    have = checksum(path, kind)
    if have != expected:
        raise RuntimeError(f'{shown or path}: {kind} {have}, not the {expected} that OpenNeuro states '
                           f'(openneuro_source.csv): use the file of {row["url"]} unchanged.')
    return row['checksum']


def downloads_folder() -> Path:
    from brainscore.data.local import data_home
    return data_home() / 'sources' / DOWNLOADS


def fetch(name: str, source: Path, read: list) -> Path:
    """The source file ``name``: from ``source`` when there (flat, its OpenNeuro name), else downloaded into the kept
    downloads folder (a cut download continues from its last byte); either is checked against its recorded bytes
    and checksum before it is used. Each file read is added to ``read``."""
    from brainscore.model_helpers.downloads import download
    row = openneuro_record()[name]
    given = source / name
    if given.is_file():
        read.append({'file': name, 'from': 'source folder', 'checksum': _checked(given, row)})
        return given
    path = downloads_folder() / name
    if path.is_file():
        read.append({'file': name, 'from': 'kept download', 'checksum': _checked(path, row)})
        return path
    download(row['url'], path, name=name, expected_bytes=int(row['bytes']), resume=True,
             check=lambda part: _checked(part, row, path))
    read.append({'file': name, 'from': row['url'], 'checksum': row['checksum']})
    return path


# --- the responses -----------------------------------------------------------------------------------

def _text(values) -> list:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in np.asarray(values).ravel()]


class Responses:
    """The single-trial responses of the release, a pandas table of one row per voxel (``voxel_id`` and one column
    per trial, labelled by its trial id), read by rows with h5py: the pandas 'fixed' layout (``block<i>_items``,
    ``block<i>_values``), with pandas (and PyTables) as the reader of any other pandas layout. Another layout stops
    with what was found."""

    def __init__(self, path: Path, n_voxels: int, n_trials: int):
        import h5py
        self.path, self.n_voxels, self.n_trials = Path(path), n_voxels, n_trials
        with h5py.File(self.path, 'r') as handle:
            found = {}
            handle.visititems(lambda name, item: found.__setitem__(name, (
                getattr(item, 'shape', None), str(getattr(item, 'dtype', '')),
                {k: _text(v)[0] if np.size(v) == 1 else len(np.atleast_1d(v)) for k, v in item.attrs.items()})))
            self.found = found
            groups = [name for name in handle if isinstance(handle[name], h5py.Group)]
            if len(groups) != 1:
                raise ValueError(f'{self.path.name}: {len(groups)} top-level groups, not the one table of pandas; '
                                 f'found {found}')
            self.key, group = groups[0], handle[groups[0]]
            self.pandas_type = _text(group.attrs.get('pandas_type', b''))[0]
            if self.pandas_type == 'frame':
                self._fixed(group)
            elif 'table' in group:
                self.layout = {'format': 'pandas table', 'pandas_type': self.pandas_type}
                self.block = None
            else:
                raise ValueError(f'{self.path.name}: the group {self.key!r} is no pandas table '
                                 f'(pandas_type {self.pandas_type!r}); found {found}')

    def _fixed(self, group) -> None:
        trial, voxel_ids = None, None
        for i in range(int(_text(group.attrs['nblocks'])[0])):
            items, values = _text(group[f'block{i}_items'][()]), group[f'block{i}_values']
            if items == ['voxel_id']:
                voxel_ids = f'block{i}_values'
            elif all(item.lstrip('-').isdigit() for item in items):
                if trial is not None:
                    raise ValueError(f'{self.path.name}: the trial columns are in two blocks; found {self.found}')
                trial = (f'block{i}_values', [int(item) for item in items], values.shape, str(values.dtype))
        if trial is None:
            raise ValueError(f'{self.path.name}: no block of trial columns; found {self.found}')
        name, labels, shape, dtype = trial
        if sorted(labels) != list(range(self.n_trials)):
            raise ValueError(f'{self.path.name}: {len(labels)} trial columns, not the trial ids 0..{self.n_trials - 1} '
                             'of the trial table')
        if shape == (self.n_voxels, len(labels)):
            voxels_first = True
        elif shape == (len(labels), self.n_voxels):
            voxels_first = False
        else:
            raise ValueError(f'{self.path.name}: {name} has the shape {shape}; expected {self.n_voxels} voxels x '
                             f'{len(labels)} trials')
        self.block, self.voxel_ids, self.voxels_first = name, voxel_ids, voxels_first
        self.order = np.argsort(labels)     # trial id t is column order[t] of the block
        values = group[name]
        self.layout = {'format': 'pandas fixed', 'dtype': dtype, 'shape': list(shape),
                       'rows': 'voxels' if voxels_first else 'trials', 'chunks': values.chunks,
                       'compression': values.compression, 'voxel_id': 'column' if voxel_ids else 'index'}
        self.dtype = np.dtype(dtype)

    def blocks(self, rows: int):
        """``(start, stop, values, voxel_ids)`` for each block of ``rows`` voxels: values voxels x trials in trial id
        order, in the source type."""
        if self.block is None:
            yield from self._pandas_blocks(rows)
            return
        import h5py
        with h5py.File(self.path, 'r') as handle:
            group = handle[self.key]
            values = group[self.block]
            for start in range(0, self.n_voxels, rows):
                stop = min(start + rows, self.n_voxels)
                try:
                    block = values[start:stop] if self.voxels_first else values[:, start:stop].T
                except OSError as error:
                    raise OSError(f'{self.path.name}: h5py cannot read {self.block} ({error}); its compression is '
                                  f'{values.compression!r}: install the filter it needs (hdf5plugin) or PyTables') from error
                ids = (group[self.voxel_ids][start:stop].ravel() if self.voxel_ids
                       else group['axis1'][start:stop].ravel())
                yield start, stop, np.ascontiguousarray(block[:, self.order]), np.asarray(ids)

    def _pandas_blocks(self, rows: int):
        for start in range(0, self.n_voxels, rows):
            stop = min(start + rows, self.n_voxels)
            frame = pd.read_hdf(self.path, self.key, start=start, stop=stop)
            ids = frame.pop('voxel_id').to_numpy() if 'voxel_id' in frame else frame.index.to_numpy()
            frame.columns = [int(column) for column in frame.columns]
            if sorted(frame.columns) != list(range(self.n_trials)):
                raise ValueError(f'{self.path.name}: {frame.shape[1]} trial columns, not the trial ids '
                                 f'0..{self.n_trials - 1}')
            if start == 0:
                self.dtype = frame.dtypes.iloc[0]
                self.layout.update(dtype=str(self.dtype), shape=[self.n_voxels, self.n_trials], rows='voxels')
            yield start, stop, frame[list(range(self.n_trials))].to_numpy(), ids


def by_trial(responses: Responses, work: Path, rows: int) -> np.memmap:
    """The responses as trials x voxels in a file of ``work``, filled block by block."""
    blocks = responses.blocks(rows)
    start, stop, values, ids = next(blocks)
    path = work / f'{responses.path.stem}.trials-by-voxels.npy'
    table = np.lib.format.open_memmap(path, mode='w+', dtype=values.dtype,
                                      shape=(responses.n_trials, responses.n_voxels))
    while True:
        if not np.array_equal(np.asarray(ids).astype(np.int64), np.arange(start, stop)):
            raise ValueError(f'{responses.path.name}: the voxel ids of rows {start}..{stop - 1} are not those of the '
                             'voxel table in its order')
        table[:, start:stop] = values.T
        print(f'  responses: voxels {start}..{stop - 1} of {responses.n_voxels}', flush=True)
        try:
            start, stop, values, ids = next(blocks)
        except StopIteration:
            break
    table.flush()
    return table

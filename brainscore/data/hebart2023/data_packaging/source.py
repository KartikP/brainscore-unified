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
import io
import pickle
import re
from pathlib import Path

import numpy as np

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


def _latin1(text, encoding):
    """The one call that pickle protocol 2 makes for a bytes value (``_codecs.encode(<str>, 'latin1')``), done here:
    any other argument stops. The real ``_codecs.encode`` is never loaded."""
    if type(text) is not str or encoding != 'latin1':
        raise pickle.UnpicklingError('the pickled labels call _codecs.encode with other arguments than a text and '
                                     "'latin1': not read")
    return text.encode('latin1')


class _NumpyOnly(pickle.Unpickler):
    """Unpickles a numpy array and nothing else: only the numpy names that an array of labels needs are loaded; any
    other global stops the read."""
    NUMPY = {(module, name) for module in ('numpy.core.multiarray', 'numpy._core.multiarray')
             for name in ('_reconstruct', 'scalar')} | {('numpy', 'ndarray'), ('numpy', 'dtype')}

    def find_class(self, module, name):
        if (module, name) in self.NUMPY:
            return super().find_class(module, name)
        if (module, name) == ('_codecs', 'encode'):
            return _latin1
        raise pickle.UnpicklingError(f'the pickled labels hold {module}.{name}, not only a numpy array: not read')


LABEL_TYPES = (str, int, float, np.integer, np.floating)


def _unpickled_labels(name: str, data: bytes) -> np.ndarray:
    """The pickled labels: a one-dimensional numpy array whose elements are text or numbers, else the read stops."""
    found = _NumpyOnly(io.BytesIO(data)).load()
    if type(found) is not np.ndarray or found.ndim != 1:
        raise ValueError(f'{name}: the pickled labels are {type(found).__name__}, not a one-dimensional numpy array')
    wrong = [value for value in found if isinstance(value, (bool, np.bool_)) or not isinstance(value, LABEL_TYPES)]
    if wrong:
        raise ValueError(f'{name}: the pickled labels hold {type(wrong[0]).__name__} values, not text or numbers')
    return found


def labels(dataset) -> list:
    """The labels of a pandas axis or block (``axis<i>``, ``block<i>_items``) as text. pandas writes labels of mixed
    type (``voxel_id`` and integer trial ids) as one pickled object array (a PyTables VLArray of ObjectAtom); it is
    read here with an unpickler that loads only the numpy names of an array, and the result must be an array of
    text or numbers."""
    if _text(dataset.attrs.get('PSEUDOATOM', b''))[0] == 'object' or dataset.dtype.kind == 'O':
        if dataset.shape != (1,):
            raise ValueError(f'{dataset.name}: {dataset.shape[0]} pickled rows, not the one array of pandas')
        return _text(_unpickled_labels(dataset.name, np.asarray(dataset[0], dtype=np.uint8).tobytes()))
    return _text(dataset[()])


def _load_filters() -> bool:
    """Registers the HDF5 filters of ``hdf5plugin`` (blosc, lz4, zstd and others) with h5py, when it is installed."""
    try:
        import hdf5plugin  # noqa: F401
        return True
    except ImportError:
        return False


def _trial_id(label: str):
    return int(float(label)) if re.fullmatch(r'-?\d+(\.0+)?', label) else None


class Responses:
    """The single-trial responses of the release, a pandas table of one row per voxel (``voxel_id`` and one column
    per trial, labelled by its integer trial id: ``responses[test_indices]`` in the authors' ``fmri_usage.ipynb``),
    read by rows with h5py: the pandas 'fixed' layout of a frame (``block<i>_items``, ``block<i>_values``; labels of
    mixed type are one pickled numpy array). Any other layout stops with what was found, before any value is read;
    pandas is never asked to read the file."""

    def __init__(self, path: Path, n_voxels: int, n_trials: int):
        import h5py
        self.filters = _load_filters()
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
            if self.pandas_type != 'frame' or 'table' in group:
                raise ValueError(f'{self.path.name}: the group {self.key!r} is not the pandas fixed layout of a frame '
                                 f'(pandas_type {self.pandas_type!r}); found {found}')
            self._fixed(group)

    def _fixed(self, group) -> None:
        """The block of the trial columns (labelled by trial id) and the place of ``voxel_id``: its own block, a
        column of the trial block, or (absent) the row index ``axis1``. Any other column label stops."""
        trial, self.voxel_ids, pickled = None, None, []
        for i in range(int(_text(group.attrs['nblocks'])[0])):
            dataset = group[f'block{i}_items']
            items, values = labels(dataset), group[f'block{i}_values']
            if dataset.dtype.kind == 'O' or _text(dataset.attrs.get('PSEUDOATOM', b''))[0] == 'object':
                pickled.append(f'block{i}_items')
            ids = [_trial_id(item) for item in items]
            other = [item for item, t in zip(items, ids) if t is None and item != 'voxel_id']
            if other:
                raise ValueError(f'{self.path.name}: block{i} has columns that are neither voxel_id nor a trial id '
                                 f'(for example {other[:3]}; first labels {items[:5]})')
            if 'voxel_id' in items:
                self.voxel_ids = (f'block{i}_values', items.index('voxel_id'), len(items))
            places = [j for j, t in enumerate(ids) if t is not None]
            if places:
                if trial is not None:
                    raise ValueError(f'{self.path.name}: the trial columns are in two blocks (block{i} too)')
                trial = (f'block{i}_values', np.array(places), [ids[j] for j in places], values.shape,
                         str(values.dtype), len(items))
        if trial is None:
            raise ValueError(f'{self.path.name}: no block of trial columns; found {self.found}')
        name, places, trial_ids, shape, dtype, width = trial
        if sorted(trial_ids) != list(range(self.n_trials)):
            raise ValueError(f'{self.path.name}: {len(trial_ids)} trial columns, not the trial ids '
                             f'0..{self.n_trials - 1} of the trial table')
        if shape == (self.n_voxels, width):
            voxels_first = True
        elif shape == (width, self.n_voxels):
            voxels_first = False
        else:
            raise ValueError(f'{self.path.name}: {name} has the shape {shape}; expected {self.n_voxels} voxels x '
                             f'{width} columns')
        self.block, self.voxels_first = name, voxels_first
        self.order = places[np.argsort(trial_ids)]     # trial id t is column order[t] of the block
        values = group[name]
        self.layout = {'format': 'pandas fixed', 'dtype': dtype, 'shape': list(shape),
                       'rows': 'voxels' if voxels_first else 'trials', 'chunks': values.chunks,
                       'compression': values.compression, 'filters': sorted(str(f) for f in values._filters),
                       'voxel_id': ('column of the trial block' if self.voxel_ids and self.voxel_ids[0] == name else
                                    'own block' if self.voxel_ids else 'index'),
                       'pickled labels': pickled, 'hdf5plugin': self.filters}
        self.dtype = np.dtype(dtype)

    def _ids(self, group, block: np.ndarray, start: int, stop: int) -> np.ndarray:
        if self.voxel_ids is None:
            return group['axis1'][start:stop].ravel()
        name, place, width = self.voxel_ids
        if name == self.block:
            ids = block[:, place]
        else:
            values = group[name]
            ids = values[start:stop, place] if values.shape == (self.n_voxels, width) else values[place, start:stop]
        if not np.all(np.mod(ids, 1) == 0):
            raise ValueError(f'{self.path.name}: voxel_id values that are not whole numbers in rows {start}..{stop}')
        return np.asarray(ids).astype(np.int64)

    def blocks(self, rows: int):
        """``(start, stop, values, voxel_ids)`` for each block of ``rows`` voxels: values voxels x trials in trial id
        order, in the source type."""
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
                                  f'{values.compression!r}: install the filter it needs (hdf5plugin)') from error
                yield start, stop, np.ascontiguousarray(block[:, self.order]), self._ids(group, block, start, stop)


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

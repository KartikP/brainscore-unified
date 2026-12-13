"""Read the packaged THINGS EEG2 files: the trials of one participant and split
(``load_dataset('things-eeg2', participant, split)``) and the images (``load_stimulus_set('things-eeg2')``).

The files are read from ``$BRAINSCORE_DATA_HOME/packaged/things-eeg2`` (where ``package_data('things-eeg2')``
writes them). A file that is not there is fetched from the hosted copy of Brain-Score with the AWS credentials of
the user (an unsigned request when there are none) and checked
against its sha256 (``packaged.sha256``, the list of the hosted files). These hosted files are for the Brain-Score
organization only. Without access, package the data on this machine with the one command of ``README.md``.

The images: the THINGS images at the one ``things-images`` place (``$BRAINSCORE_DATA_HOME/things-images``, the
THINGS ``object_images`` folder), which ``python -m brainscore.data package things-images --accept-licence`` fills.
Each image must have the sha256 that ``stimuli.csv`` records.
"""
import hashlib
import os
import time
from pathlib import Path

import pandas as pd

NAME = 'things-eeg2'
BUCKET = 'brainscore-storage'
HOSTED = 'brainscore-datasets/things_eeg2/v1'
CHECKSUMS = Path(__file__).parent / 'packaged.sha256'       # sha256, bytes, file: the 23 hosted packaged files
PARTICIPANTS = tuple(f'sub-{index:02d}' for index in range(1, 11))
SPLITS = ('training', 'test')


def folder(root=None) -> Path:
    """The packaged folder: ``root``, or the place ``package_data('things-eeg2')`` writes."""
    from brainscore.data.local import data_home
    return Path(root) if root is not None else data_home() / 'packaged' / NAME


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _hosted_sha256() -> dict:
    rows = (line.split() for line in CHECKSUMS.read_text().splitlines() if line.strip())
    return {name: digest for digest, _, name in rows}


def osf_record() -> dict:
    """``{file: row}`` of ``osf_source.csv``: the address, bytes and sha256 that OSF states for each source file."""
    import csv
    with (Path(__file__).parent / 'osf_source.csv').open() as handle:
        return {row['file']: row for row in csv.DictReader(handle)}


def _client(unsigned: bool = False):
    import boto3
    if not unsigned:
        return boto3.client('s3')
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client('s3', config=Config(signature_version=UNSIGNED))


def _fetch(key: str, path: Path, expected: str, client=None) -> Path:
    """``key`` of the hosted folder into ``path``, checked against its sha256. A read that fails keeps its
    error: ``brainscore.load_dataset`` and ``load_stimulus_set`` turn a private file into the load error that
    names the local packaging."""
    made = [place for place in (path.parent, *path.parent.parents) if not place.exists()]   # deepest first
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    try:
        try:
            (client or _client()).download_file(BUCKET, f'{HOSTED}/{key}', str(part))
        except Exception as signed:
            if client is not None or type(signed).__name__ != 'NoCredentialsError':
                raise
            # No credentials: an unsigned request, as core makes; a private file refuses it (403).
            _client(unsigned=True).download_file(BUCKET, f'{HOSTED}/{key}', str(part))
        have = sha256(part)
        if have != expected:
            raise ValueError(f's3://{BUCKET}/{HOSTED}/{key}: sha256 {have}, not the recorded {expected}.')
    except Exception:
        part.unlink(missing_ok=True)
        for place in made:          # a refused read leaves no folder: the package command then writes there
            try:
                place.rmdir()
            except OSError:
                break
        raise
    part.rename(path)
    return path


_UNCHANGED: dict = {}   # (device, inode, size, mtime, change time, digest): whether the file has that digest


def _has(path: Path, digest: str, hash_file) -> bool:
    """Whether ``path`` has ``digest``. It is read once while the file stays: an overwrite in place changes the
    change time (POSIX); elsewhere, and within 2 s of the last change (a coarse clock), it is read at each load."""
    stat = path.stat()
    key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, digest)
    if key in _UNCHANGED:
        return _UNCHANGED[key]
    same = hash_file(path) == digest
    if os.name == 'posix' and time.time_ns() - stat.st_ctime_ns > 2 * 10 ** 9:
        _UNCHANGED[key] = same
    return same


def _part(name: str):
    """The participant (a part of the build) whose file ``name`` is, else None."""
    return next((participant for participant in PARTICIPANTS if name.startswith(participant + '_')), None)


def _as_built(path: Path, root, name: str) -> Path:
    """``path`` when it is the file that the build wrote (the bytes and sha1 that ``build.json`` records for it) or,
    in the packaged folder itself, the hosted file (the sha256 of ``packaged.sha256``). Else it is refused."""
    import json
    from brainscore_core.supported_data_standards import sha1_hash
    record = folder(root) / 'build.json'
    try:
        entry = json.loads(record.read_text())['files'][path.relative_to(folder(root)).as_posix()]
        built = path.stat().st_size == entry['bytes'] and _has(path, entry['sha1'], sha1_hash)
    except (OSError, ValueError, KeyError, TypeError):
        entry, built = None, False
    hosted = _hosted_sha256().get(name) if path.parent == folder(root) else None
    if built or (hosted is not None and _has(path, hosted, sha256)):
        return path
    if entry is not None:
        why = f'it is not the file that the build wrote (its sha1 is not the one {record} records)'
    elif hosted is not None:
        why = (f'{record} does not list it, and it is not the hosted file (its sha256 is not the one '
               f'{CHECKSUMS.name} records)')
    else:
        why = f'{record} does not list it, so it is not a file of the build'
    command = 'python -m brainscore.data package things-eeg2' + (f' --part {_part(name)}' if _part(name) else '')
    move = 'it' if _part(name) else f'the folder {folder(root)}'
    raise ValueError(f'{path} is not read: {why}. Move {move} away, then run `{command}`.')


def packaged_file(name: str, root=None) -> Path:
    """One packaged file: in the folder of its part (``sub-XX/``, a build of one participant), else in the packaged
    folder, where it is fetched from the hosted copy when it is not there. A file in the folder of its part is read
    when it is the file that the build wrote; a file in the packaged folder, when it is that file or the hosted one."""
    in_part = folder(root) / name.split('_', 1)[0] / name
    if name.startswith('sub-') and in_part.is_file():
        return _as_built(in_part, root, name)
    path = folder(root) / name
    if path.is_file():
        return _as_built(path, root, name)
    try:
        return _fetch(f'packaged/{name}', path, _hosted_sha256()[name])
    except Exception as error:
        error.part = _part(name)    # a refused read names the packaging command of this part
        raise


def load_trials(participant: str, split: str, root=None):
    """Every trial of ``participant`` in ``split`` (``training``: 16,540 images x 4 repetitions; ``test``: 200
    images x 80): ``presentation`` x ``sensor`` x ``time_bin``, the source values (``package.assembly``). The file
    is opened, not read: its values are read when they are used, so its sizes cost no read."""
    import xarray as xr
    if participant not in PARTICIPANTS or split not in SPLITS:
        raise ValueError(f'a participant of {PARTICIPANTS} and a split of {SPLITS}; got {participant!r}, {split!r}')
    path = packaged_file(f'{participant}_{split}.nc', root)
    trials = xr.open_dataarray(path)
    if trials.attrs.get('participant') != participant:
        trials.close()
        raise ValueError(f'{path} holds the trials of {trials.attrs.get("participant")!r}, not of {participant}: '
                         'move it away, then package it again.')
    return trials


def load_stimulus_set(root=None):
    """The 16,740 images, training then test, each in ``image_index`` order (the row order of the EEG arrays):
    ``stimulus_id``, ``split``, ``image_index``, ``concept``, ``image_path``."""
    from brainscore.data import local
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    table = pd.read_csv(packaged_file('stimuli.csv', root))
    table = pd.concat([table[table['split'] == split].sort_values('image_index') for split in SPLITS],
                      ignore_index=True)
    images = local.data_home() / 'things-images'
    paths = [images / file for file in table['file']]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        move = f'move the folder {images} away (it lacks images), then ' if images.exists() else ''
        raise local.LocalDataMissing(f'{len(missing)} of {len(paths)} images are not in the THINGS images at {images} '
                                     f'(for example {missing[0]}): {move}run `python -m brainscore.data package '
                                     'things-images --accept-licence` (it shows the licence of the images and puts '
                                     'them there).')
    wrong = [str(path) for path, digest in zip(paths, table['sha256']) if sha256(path) != digest]
    if wrong:
        raise ValueError(f'{len(wrong)} of {len(paths)} images differ from the bytes stimuli.csv records (for '
                         f'example {wrong[0]}): use the THINGS files (https://osf.io/jum2f) unchanged.')
    stimuli = StimulusSet(pd.DataFrame({
        'stimulus_id': table['stimulus_id'].astype(str), 'split': table['split'],
        'image_index': table['image_index'], 'concept': table['concept'].astype(str),
        'image_path': [str(path) for path in paths]}))
    stimuli.identifier = NAME
    stimuli.stimulus_paths = dict(zip(stimuli['stimulus_id'], stimuli['image_path']))
    return stimuli

"""Read the packaged THINGS EEG2 files: the trials of one participant and split
(``load_dataset('things-eeg2', participant, split)``) and the images (``load_stimulus_set('things-eeg2')``).

One folder has one origin. ``$BRAINSCORE_DATA_HOME/packaged/things-eeg2`` holds only a local build
(``package_data('things-eeg2')``): a file there is read when its ``build.json`` lists it and the file has the bytes
and sha1 recorded there; a listed file that differs is refused with the command that builds it again. Any other file
is read from ``$BRAINSCORE_DATA_HOME/hosted/things-eeg2``, where a file that is not there is fetched from the
Brain-Score storage (``s3://brainscore-storage/brainscore-datasets/things_eeg2/v1/``) with the AWS credentials of
the user (an unsigned request when there are none) and checked against its sha256 (``packaged.sha256``, the list of
the hosted files). A fetch never writes into the local build folder. A hosted file of an older version in the local
build folder (not listed, with its pinned sha256) is moved to the hosted folder at its first use. These hosted files
are for the Brain-Score organization only. Without access, package the data on this machine with the one command of
``README.md``. A folder given as ``root`` is read as it is.

The images: the THINGS images at the ``things-images`` place (``$BRAINSCORE_DATA_HOME/things-images``, the THINGS
``object_images`` folder) when it is there, else ``images/`` of the hosted folder, where a missing image is
fetched from the hosted copy. Each image must have the sha256 that ``stimuli.csv`` records.
"""
import hashlib
import json
import os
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


def hosted_folder() -> Path:
    """Where the hosted files that a load fetches are kept, apart from any local build."""
    from brainscore.data.local import data_home
    return data_home() / 'hosted' / NAME


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _hosted_sha256() -> dict:
    rows = (line.split() for line in CHECKSUMS.read_text().splitlines() if line.strip())
    return {name: digest for digest, _, name in rows}


def _client(unsigned: bool = False):
    import boto3
    if not unsigned:
        return boto3.client('s3')
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client('s3', config=Config(signature_version=UNSIGNED))


def _refused(error) -> bool:
    """Whether S3 refused a request (403, as for a private file); a missing credential or network is no refusal."""
    while error is not None:
        response = getattr(error, 'response', None)
        if isinstance(response, dict) and (response.get('Error', {}).get('Code') in ('403', 'AccessDenied') or
                                           response.get('ResponseMetadata', {}).get('HTTPStatusCode') == 403):
            return True
        error = error.__cause__ or error.__context__
    return False


def _fetch(key: str, path: Path, expected: str, client=None, unsigned=None) -> Path:
    """``key`` of the hosted folder into ``path``, checked against its sha256. A read that fails keeps its
    error: ``brainscore.load_dataset`` and ``load_stimulus_set`` turn a private file into the load error that
    names the local packaging."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    try:
        try:
            (client or _client()).download_file(BUCKET, f'{HOSTED}/{key}', str(part))
        except Exception as signed:
            if type(signed).__name__ != 'NoCredentialsError':
                raise
            # No credentials: an unsigned request, as core makes; a private file refuses it (403).
            (unsigned or _client(unsigned=True)).download_file(BUCKET, f'{HOSTED}/{key}', str(part))
        have = sha256(part)
        if have != expected:
            raise ValueError(f's3://{BUCKET}/{HOSTED}/{key}: sha256 {have}, not the recorded {expected}.')
    except Exception:
        part.unlink(missing_ok=True)
        raise
    part.rename(path)
    return path


def _command(name: str) -> str:
    """The packaging command that builds ``name`` again: its part for the file of a participant."""
    part = next((participant for participant in PARTICIPANTS if name.startswith(participant + '_')), None)
    return 'python -m brainscore.data package things-eeg2' + (f' --part {part}' if part else '')


def _listed(name: str, root) -> dict | None:
    """The entry of ``name`` in the ``build.json`` of the local build folder, or None."""
    try:
        entry = json.loads((folder(root) / 'build.json').read_text())['files'][name]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return entry if isinstance(entry, dict) else None


def packaged_file(name: str, root=None) -> Path:
    """One packaged file: the local build when its ``build.json`` lists the file and the file agrees, else the hosted
    file (moved from an older place, or fetched)."""
    from brainscore.data._local_build import has, intact
    local, entry = folder(root) / name, _listed(name, root)
    if entry is not None and local.is_file():
        if intact(local, entry):
            return local
        raise ValueError(f'{local} is not read: it is not the file that its build wrote (its bytes or sha1 differ '
                         f'from {folder(root) / "build.json"}). Run `{_command(name)}`: it builds it again.')
    if entry is None and root is not None and local.is_file():
        return local
    hosted, pinned = hosted_folder() / name, _hosted_sha256()[name]
    if entry is None and local.is_file() and not hosted.exists() and has(local, pinned, sha256):
        hosted.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(local, hosted)       # the hosted file in the place of an older version: moved, not fetched
        except FileNotFoundError:
            pass                            # another process moved it
    if hosted.is_file() and has(hosted, pinned, sha256):
        return hosted
    return _fetch(f'packaged/{name}', hosted, pinned)


def load_trials(participant: str, split: str, root=None):
    """Every trial of ``participant`` in ``split`` (``training``: 16,540 images x 4 repetitions; ``test``: 200
    images x 80): ``presentation`` x ``sensor`` x ``time_bin``, the source values (``package.assembly``). The file
    is opened, not read: its values are read when they are used, so its sizes cost no read."""
    import xarray as xr
    if participant not in PARTICIPANTS or split not in SPLITS:
        raise ValueError(f'a participant of {PARTICIPANTS} and a split of {SPLITS}; got {participant!r}, {split!r}')
    return xr.open_dataarray(packaged_file(f'{participant}_{split}.nc', root))


def load_stimulus_set(root=None):
    """The 16,740 images, training then test, each in ``image_index`` order (the row order of the EEG arrays):
    ``stimulus_id``, ``split``, ``image_index``, ``concept``, ``image_path``."""
    from brainscore.data import local
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    table = pd.read_csv(packaged_file('stimuli.csv', root))
    table = pd.concat([table[table['split'] == split].sort_values('image_index') for split in SPLITS],
                      ignore_index=True)
    things = local.data_home() / 'things-images'
    images = things if things.exists() else hosted_folder() / 'images'
    paths = [images / file for file in table['file']]
    missing = [(f'images/{file}', path, digest) for path, file, digest in zip(paths, table['file'], table['sha256'])
               if not path.is_file()]
    if missing and images == things:
        raise local.LocalDataMissing(f'{len(missing)} images are not in the THINGS images at {things} (for example '
                                     f'{missing[0][1]}): put the whole THINGS object_images folder there '
                                     '(images_THINGS.zip, https://osf.io/jum2f).')
    if missing:
        from concurrent.futures import ThreadPoolExecutor
        client, unsigned = _client(), _client(unsigned=True)

        def fetch(item):
            try:
                _fetch(*item, client=client, unsigned=unsigned)
            except Exception as error:
                return error
        with ThreadPoolExecutor(16) as pool:
            errors = [error for error in pool.map(fetch, missing) if error is not None]
        refused = [error for error in errors if _refused(error)]
        if refused:         # no package command writes the images: the asset instructions say where to get them
            raise local.LocalDataMissing(
                f'{len(refused)} of {len(missing)} images were refused by the hosted copy ({type(refused[0]).__name__}: '
                f'{str(refused[0]).splitlines()[0][:200]}), so they are private. Put the THINGS images at {things}: '
                '`python -m brainscore.data things-images` says where to get them.')
        if errors:
            raise errors[0]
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

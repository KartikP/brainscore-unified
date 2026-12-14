"""Read the packaged THINGS EEG2 files: the trials of one participant and split
(``load_dataset('things-eeg2', participant, split)``) and the images (``load_stimulus_set('things-eeg2')``).

A file is read from ``$BRAINSCORE_DATA_HOME/packaged/things-eeg2`` when it is there: the local build
(``package_data('things-eeg2')``), which publishes only files that passed its check. Else it is read from
``$BRAINSCORE_DATA_HOME/hosted/things-eeg2``, where a file that is not there is fetched from the Brain-Score storage
(``s3://brainscore-storage/brainscore-datasets/things_eeg2/v1/``) with the AWS credentials of the user (an unsigned
request when there are none) and checked against its sha256 (``packaged.sha256``, the list of the hosted files). A
fetch writes only into the hosted folder. These hosted files are for the Brain-Score organization only. Without
access, package the data on this machine with the one command of ``README.md``. A folder given as ``root`` is read
in place of the local build folder.

The images: the THINGS images at the one ``things-images`` place (``$BRAINSCORE_DATA_HOME/things-images``, the
THINGS ``object_images`` folder), which ``python -m brainscore.data package things-images --accept-licence`` fills.
Each image must have the sha256 that ``stimuli.csv`` records.
"""
import hashlib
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


def _fetch(key: str, path: Path, expected: str, client=None, unsigned=None) -> Path:
    """``key`` of the hosted folder into ``path``, checked against its sha256. A read that fails keeps its
    error: ``brainscore.load_dataset`` and ``load_stimulus_set`` turn a private file into the load error that
    names the local packaging."""
    from brainscore.data._local_build import write_new
    path.parent.mkdir(parents=True, exist_ok=True)

    def download(part: Path) -> None:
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
    return write_new(path, download)


def _command(name: str) -> str:
    """The packaging command that builds ``name`` again: its part for the file of a participant."""
    part = next((participant for participant in PARTICIPANTS if name.startswith(participant + '_')), None)
    return 'python -m brainscore.data package things-eeg2' + (f' --part {part}' if part else '')


def packaged_file(name: str, root=None) -> Path:
    """One packaged file: the file of the local build when it is there, else the hosted file (fetched when it is not
    there)."""
    local, hosted = folder(root) / name, hosted_folder() / name
    if local.is_file():
        return local
    if hosted.is_file():
        return hosted
    try:
        return _fetch(f'packaged/{name}', hosted, _hosted_sha256()[name])
    except Exception as error:
        error.command = _command(name)      # a refused read names the command that builds this file
        raise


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
    images = local.data_home() / 'things-images'
    paths = [images / file for file in table['file']]
    missing = [path for path in paths if not path.is_file()]
    command = 'python -m brainscore.data package things-images --accept-licence'
    if missing:
        raise local.LocalDataMissing(f'{len(missing)} of {len(paths)} images are not in the THINGS images at {images} '
                                     f'(for example {missing[0]}): run `{command}` (it shows the licence of the '
                                     'images and puts them there).')
    wrong = [str(path) for path, digest in zip(paths, table['sha256']) if sha256(path) != digest]
    if wrong:
        raise ValueError(f'{len(wrong)} of {len(paths)} images differ from the bytes stimuli.csv records (for '
                         f'example {wrong[0]}): use the THINGS images of `{command}` unchanged.')
    stimuli = StimulusSet(pd.DataFrame({
        'stimulus_id': table['stimulus_id'].astype(str), 'split': table['split'],
        'image_index': table['image_index'], 'concept': table['concept'].astype(str),
        'image_path': [str(path) for path in paths]}))
    stimuli.identifier = NAME
    stimuli.stimulus_paths = dict(zip(stimuli['stimulus_id'], stimuli['image_path']))
    return stimuli

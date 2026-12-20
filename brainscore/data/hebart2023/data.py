"""Read the packaged THINGS-fMRI files: the trials of one participant (``load_dataset('hebart2023-things-fmri',
participant)``), its voxel table with the full region membership (``load_voxels``) and the images
(``load_stimulus_set('hebart2023-things-fmri')``).

A file is read from ``$BRAINSCORE_DATA_HOME/packaged/hebart2023-things-fmri`` when it is there: the local build
(``package_data('hebart2023-things-fmri', part='sub-01')``), which publishes only files that passed its check. Else
it is read from ``$BRAINSCORE_DATA_HOME/hosted/hebart2023-things-fmri``, where a file that is not there is fetched
from the public Brain-Score storage and checked against the sha1 that ``data_packaging/expected.json`` records for
it (the record of the build; the command checks a local build against the same record). A file with no record
cannot be fetched: package it locally. A folder given as ``root`` is read in place of the local build folder.

The images: the THINGS images at the one ``things-images`` place, which ``python -m brainscore.data package
things-images --accept-licence`` fills. No packaged file names a path; each image must have the sha1 that the
image lists record (``brainscore/data/cneuromod/things_images_sha1.csv`` and this plugin's
``things_images_sha1.csv``).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

NAME = 'hebart2023-things-fmri'
PARTICIPANTS = ('sub-01', 'sub-02', 'sub-03')
SESSIONS = tuple(f'ses-{index:02d}' for index in range(1, 13))
HOSTED_URL = 'https://brainscore-storage.s3.amazonaws.com/brainscore-datasets/hebart2023_things_fmri/v1/'
HERE = Path(__file__).parent
EXPECTED = HERE / 'data_packaging' / 'expected.json'
# The sha1 of the THINGS images: CNeuroMod's list (exemplars 01 to 06 of the 720 concepts) and this plugin's list
# of the other images of the sessions.
OWN_IMAGE_CHECKSUMS = HERE / 'things_images_sha1.csv'
IMAGE_CHECKSUMS = (HERE.parent / 'cneuromod' / 'things_images_sha1.csv', OWN_IMAGE_CHECKSUMS)


def folder(root=None) -> Path:
    """The packaged folder: ``root``, or the place ``package_data('hebart2023-things-fmri')`` writes."""
    from brainscore.data.local import data_home
    return Path(root) if root is not None else data_home() / 'packaged' / NAME


def hosted_folder() -> Path:
    from brainscore.data.local import data_home
    return data_home() / 'hosted' / NAME


def expected() -> dict:
    """``{file: entry}`` of the build record (bytes, sha1, content digest), empty before a recorded build."""
    return json.loads(EXPECTED.read_text()).get(NAME, {}) if EXPECTED.is_file() else {}


def _sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _command(name: str) -> str:
    part = name.split('/', 1)[0]
    return f'python -m brainscore.data package {NAME}' + (f' --part {part}' if part in PARTICIPANTS else '')


def packaged_file(name: str, root=None) -> Path:
    """One packaged file: the file of the local build when it is there, else the hosted file (fetched and checked
    when it is not there)."""
    from brainscore.data.local import LocalDataMissing
    local, hosted = folder(root) / name, hosted_folder() / name
    if local.is_file():
        return local
    record = expected().get(name)
    if record is None:
        raise LocalDataMissing(f'{local} does not exist, and no hosted copy of {name} is recorded. Package it on this '
                               f'machine: `{_command(name)}` (brainscore/data/hebart2023/README.md, section Rebuild).')
    if hosted.is_file() and _sha1(hosted) == record['sha1']:
        return hosted
    from brainscore.model_helpers.downloads import download

    def check(part: Path) -> None:
        have = _sha1(part)
        if have != record['sha1']:
            raise ValueError(f'{HOSTED_URL}{name}: sha1 {have}, not the recorded {record["sha1"]}.')
    try:
        return download(HOSTED_URL + name, hosted, name=name, expected_bytes=int(record['bytes']), check=check)
    except Exception as error:
        error.command = _command(name)      # a refused read names the command that builds this file
        raise


def load_voxels(participant: str, root=None) -> pd.DataFrame:
    """The voxel table of ``participant``: one row per voxel of the brain mask in ``voxel_id`` order, the columns of
    the release (place, noise ceilings, pRF values, every region membership column, ``IT``, the ``glasser-`` areas)
    with ``region`` (the first label of the design's order, else ``other``)."""
    _participant(participant)
    return pd.read_csv(packaged_file(f'{participant}/voxels.csv', root), keep_default_na=False,
                       na_values=[''])


def _participant(participant: str) -> None:
    if participant not in PARTICIPANTS:
        raise ValueError(f'a participant of {PARTICIPANTS}; got {participant!r}')


def load_session(participant: str, session: str, root=None, voxels: pd.DataFrame = None):
    """The trials of one session of ``participant`` (``ses-01`` to ``ses-12``) in ``trial_id`` order, over every voxel
    of the brain mask: ``presentation`` x ``neuroid``, the source values (coordinates as ``load_trials``). The voxels
    must be those of ``voxels.csv`` (``voxels``: the table, when the caller has read it)."""
    import xarray as xr
    if session not in SESSIONS:
        raise ValueError(f'a session of ses-01 to ses-12; got {session!r}')
    voxels = load_voxels(participant, root) if voxels is None else voxels
    with xr.open_dataarray(packaged_file(f'{participant}/{session}/trials.nc', root)) as data:
        if not np.array_equal(data['voxel_id'].values, voxels['voxel_id'].to_numpy()):
            raise ValueError(f'{participant} {session}: the voxels of trials.nc are not those of voxels.csv')
        return data.load()


def load_trials(participant: str, root=None):
    """Every trial of ``participant``, the 12 sessions in order and the trials of a session in ``trial_id`` order:
    ``presentation`` x ``neuroid`` over every voxel of the brain mask, the source values. ``presentation``:
    ``stimulus_id``, ``concept``, ``trial_id``, ``trial_type``, ``split`` (``fit``, ``test``), ``session``, ``run``,
    ``repetition``; ``neuroid``: ``voxel_id`` (the place in the brain-mask order), ``region``, ``nc_testset``. All
    sessions of a participant hold about 9 GB (227,000 voxels); ``load_session`` reads one."""
    import xarray as xr
    voxels = load_voxels(participant, root)
    trials = xr.concat([load_session(participant, session, root, voxels) for session in SESSIONS], dim='presentation',
                       coords='different', compat='equals', join='outer')
    return trials.assign_coords(region=('neuroid', voxels['region'].to_numpy().astype(str)),
                                nc_testset=('neuroid', voxels['nc_testset'].to_numpy().astype(float)))


def image_checksums() -> pd.Series:
    """``stimulus_id`` to the recorded sha1 of its THINGS image."""
    tables = [pd.read_csv(path) for path in IMAGE_CHECKSUMS if path.is_file()]
    table = pd.concat(tables).drop_duplicates() if tables else pd.DataFrame(columns=['stimulus_id', 'sha1'])
    twice = table['stimulus_id'][table['stimulus_id'].duplicated()]
    if len(twice):
        raise ValueError(f'the image lists {IMAGE_CHECKSUMS} record two sha1 for {twice.iloc[0]}')
    return table.set_index('stimulus_id')['sha1']


def load_stimulus_set(root=None):
    """The 8,740 images, by ``stimulus_id``: ``stimulus_id``, ``concept``, ``split`` (``fit``, ``test``) and
    ``image_path`` at the ``things-images`` place. A missing image, an image with no recorded sha1 and an image whose
    bytes differ are refused by name."""
    from brainscore.data import local
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    table = pd.read_csv(packaged_file('stimuli.csv', root))
    images = local.path('things-images')
    paths = [images / concept / f'{image}.jpg' for image, concept in zip(table['stimulus_id'], table['concept'])]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise local.LocalDataMissing(f'{len(missing)} of {len(paths)} THINGS images are not in {images} (for example '
                                     f'{missing[0]}). {local.REGISTRY["things-images"].instructions()}')
    recorded = image_checksums()
    unknown = sorted(set(table['stimulus_id']) - set(recorded.index))
    if unknown:
        raise ValueError(f'{len(unknown)} images have no recorded sha1 (for example {unknown[0]}): record them in '
                         f'{OWN_IMAGE_CHECKSUMS} from the files of images_THINGS.zip (https://osf.io/jum2f).')
    wrong = [str(path) for image, path in zip(table['stimulus_id'], paths) if _sha1(path) != recorded[image]]
    if wrong:
        raise ValueError(f'{len(wrong)} of {len(paths)} images in {images} differ from the THINGS database bytes (for '
                         f'example {wrong[0]}): use the files of images_THINGS.zip (https://osf.io/jum2f) unchanged.')
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': table['stimulus_id'].astype(str),
                                        'concept': table['concept'].astype(str), 'split': table['split'].astype(str),
                                        'image_path': [str(path) for path in paths]}))
    stimuli.identifier = NAME
    stimuli.stimulus_paths = dict(zip(stimuli['stimulus_id'], stimuli['image_path']))
    return stimuli

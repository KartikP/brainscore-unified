"""Package the THINGS EEG2 data (Gifford et al. 2022); ``package_data('things-eeg2')`` runs this.

    python -m brainscore.data.things_eeg2.data_packaging.package --source <folder> --out <new folder>
        --work <folder> [--part sub-01]

The images are those of the THINGS database (one folder per concept: ``aardvark/aardvark_01b.jpg``; licensed),
read at the one ``things-images`` place, ``$BRAINSCORE_DATA_HOME/things-images`` (``python -m brainscore.data
package things-images --accept-licence`` puts them there), or at ``object_images/`` of a source folder that the user
gives with ``--source`` (also the default source folder; when the user gives no ``--source``, no source folder is
read for images). The images of a given folder have no pinned record, and the build records them as not verified.
Every image that ``image_metadata.npy`` names must be there: the script refuses before it reads any EEG file and
lists the missing images. The EEG files come from the source folder when it has them (``osf/image_metadata.npy``, ``osf/sub-XX.zip``,
read where they are), else from OSF into ``--work`` (deleted after the build). A download and a file of the source
folder are checked against the bytes and the sha256 in ``osf_source.csv`` (as OSF states them) before they are
read; a download that ends short of those bytes is continued from its last byte. The EEG files are NumPy
pickles (``allow_pickle``): read only files you trust.

The source (OSF 3jk45, "Preprocessed EEG data", node anp5v) already applied these steps (Gifford et al. 2022,
section 2.4, and the authors' ``02_eeg_preprocessing`` code, github.com/gifale95/eeg_encoding): epochs from
-200 to 800 ms around the image onset; baseline correction (the mean of the pre-stimulus interval of each trial
and channel subtracted); downsampling to 100 Hz; the 17 occipital and parietal channels; multivariate noise
normalization (whitening by the covariance of each session, averaged over the time points, image conditions and
both partitions); the repetitions of each image shuffled over the sessions (seed 20200220); the rows sorted by
image condition. This script changes no value: no z-score, no average, no filter.

Output (``--out``):

- ``stimuli.csv``: one row per image: ``split`` (``training``, ``test``), ``image_index`` (the row of the EEG
  arrays: file i of ``image_metadata.npy``), ``stimulus_id`` (the file stem), ``concept`` (with its index, as
  the metadata), ``things_concept``, ``file`` (``<concept>/<file>`` under ``object_images``), ``bytes`` and
  ``sha256`` of the image file used.
- per participant and split, ``sub-XX_training.nc`` and ``sub-XX_test.nc``: the source values in their source
  type, dims ``presentation`` x ``sensor`` x ``time_bin``. ``presentation``: one row per trial, image by image in
  ``image_index`` order and the repetitions of an image in the source order (``stimulus_id``, ``image_index``,
  ``repetition`` from 0); ``sensor``: the channel name; ``time_bin``: ``time_ms``, the time of each sample
  relative to the image onset, and ``time_s``, the source value. Attributes: participant, the source file and
  its sha256, the steps above.
- ``files.csv``: the source files of the data (``image_metadata.npy`` and the ten ``sub-XX.zip``) with the bytes
  and the sha256 that OSF states, against which each file read is checked.
- A part ``sub-XX`` writes the two files of one participant at the same flat places. ``stimuli.csv`` and
  ``files.csv`` are shared by the parts: each run writes them again from the metadata and the record, and they must
  be equal to the copies that an earlier run wrote.
"""
import argparse
import csv
import http.client
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from brainscore.data.things_eeg2.data import sha256

PARTICIPANTS = tuple(f'sub-{index:02d}' for index in range(1, 11))
IMAGES_COMMAND = 'python -m brainscore.data package things-images --accept-licence'
RETRY_WAITS = (5, 20)        # seconds before the attempt after the first and the second attempt with no new byte
NOT_VERIFIED = '.not-verified'      # the lines of this file of the output: inputs that no pinned record checks
SPLITS = {'training': 'preprocessed_eeg_training.npy', 'test': 'preprocessed_eeg_test.npy'}
SOURCE_STEPS = (
    'OSF 3jk45 preprocessed (Gifford et al. 2022, section 2.4; github.com/gifale95/eeg_encoding '
    '02_eeg_preprocessing): epochs -200 to 800 ms; baseline correction by the pre-stimulus mean of each trial and '
    'channel; downsampled to 100 Hz; 17 occipital and parietal channels; multivariate noise normalization per '
    'session; repetitions shuffled over sessions (seed 20200220); rows sorted by image condition. Packaging '
    'changed no value.')


def _record() -> dict:
    from brainscore.data.things_eeg2 import data       # read there: a test gives its made-up record in its place
    return data.osf_record()


def _checked(path: Path, row: dict) -> str:
    """The sha256 of ``path`` when it and the byte count are those that ``osf_source.csv`` records for its file."""
    have, size = sha256(path), path.stat().st_size
    if have != row['sha256'] or size != int(row['bytes']):
        raise RuntimeError(f'{path}: sha256 {have} and {size} bytes, not the recorded {row["sha256"]} and '
                           f'{row["bytes"]} bytes of osf_source.csv: use the file of OSF ({row["url"]}) unchanged.')
    return have


def fetch(name: str, source: Path, work: Path, read: list) -> Path:
    """The source file ``name``: from ``source/osf/`` when there, else downloaded from OSF into ``work``; either is
    checked against its recorded sha256 and bytes. A download that ends short is continued from its last byte;
    3 attempts in a row that pass no byte beyond the largest size reached stop it, with ``RETRY_WAITS`` between
    them. Each file read is added to ``read`` (name, place, bytes, sha256)."""
    row = _record()[name]
    given = source / 'osf' / name
    if given.is_file():
        read.append((name, 'source folder', given.stat().st_size, _checked(given, row)))
        return given
    path = work / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)        # no byte of an earlier run is trusted
    expected, size, reached, idle = int(row['bytes']), 0, 0, 0
    while True:
        # A download that ended short of the recorded bytes is continued from its last byte: 206 appends, 200 (a
        # server that ignores the range) starts the file again, 416 leaves it to the checksum.
        start, error = size, None
        request = urllib.request.Request(row['url'], headers={'Range': f'bytes={start}-'} if start else {})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                appends = start > 0 and response.status == 206
                if start:
                    print(f'{name}: the download ended at {start} of {expected} bytes; ' + (
                        f'it continues from byte {start}' if appends else
                        'the server ignored the range, so the file starts again from byte 0'), flush=True)
                with path.open('ab' if appends else 'wb') as handle:
                    shutil.copyfileobj(response, handle, 1 << 22)
        except urllib.error.HTTPError as refused:
            if start and refused.code == 416:
                break
            error = refused
        except (OSError, http.client.HTTPException) as failed:
            error = failed
        size = path.stat().st_size if path.is_file() else 0
        idle = idle + 1 if size <= reached else 0       # progress: a size past the largest one reached so far
        reached = max(reached, size)
        if size >= expected:
            break
        if idle == 3:
            raise RuntimeError(f'download of {name} from {row["url"]} into {path} stopped at {size} of {expected} '
                               f'bytes: 3 attempts in a row added no byte'
                               + (f' (last error: {error})' if error else '') + '. Run the command again.')
        if idle:
            print(f'{name}: no new byte at {size} of {expected} bytes; next attempt in {RETRY_WAITS[idle - 1]} s',
                  flush=True)
            time.sleep(RETRY_WAITS[idle - 1])
    read.append((name, row['url'], path.stat().st_size, _checked(path, row)))
    return path


def stimuli(metadata: dict, images: Path) -> list:
    """One row per image of the metadata; an error that lists every image missing under ``images``."""
    rows, missing = [], []
    for split, key in (('training', 'train'), ('test', 'test')):
        for index, (name, concept, things) in enumerate(zip(metadata[f'{key}_img_files'],
                                                             metadata[f'{key}_img_concepts'],
                                                             metadata[f'{key}_img_concepts_THINGS'])):
            relative = f'{str(name).rsplit("_", 1)[0]}/{name}'
            path = images / relative
            if not path.is_file():
                missing.append(relative)
                continue
            rows.append({'split': split, 'image_index': index, 'stimulus_id': Path(str(name)).stem,
                         'concept': str(concept), 'things_concept': str(things), 'file': relative,
                         'bytes': path.stat().st_size, 'sha256': sha256(path)})
    if missing:
        raise FileNotFoundError(f'{len(missing)} images of image_metadata.npy are not under {images}: '
                                + ', '.join(missing[:20]) + (' ...' if len(missing) > 20 else ''))
    return rows


def _eeg(archive: Path, file_name: str, work: Path) -> dict:
    """The dictionary of ``file_name`` in a participant's zip (its one member with that name)."""
    with zipfile.ZipFile(archive) as opened:
        members = [m for m in opened.namelist() if m.rsplit('/', 1)[-1] == file_name]
        if len(members) != 1:
            raise ValueError(f'{archive.name}: {len(members)} members named {file_name}, not 1')
        target = work / 'unzipped' / archive.stem
        target.mkdir(parents=True, exist_ok=True)
        path = Path(opened.extract(members[0], target))
    try:
        return np.load(path, allow_pickle=True).item()
    finally:
        path.unlink()


def _csv(path: Path, header: list, lines: list) -> None:
    with path.open('w', newline='') as handle:
        csv.writer(handle).writerows([header, *lines])


def assembly(eeg: dict, rows: list, participant: str, source_file: str, digest: str):
    """The general form of one participant and split: presentation x sensor x time_bin, every trial kept."""
    import xarray as xr
    values = np.asarray(eeg['preprocessed_eeg_data'])
    n_images, n_repetitions, n_sensors, n_times = values.shape
    if n_images != len(rows):
        raise ValueError(f'{participant}: {n_images} image rows in the EEG, {len(rows)} images in the metadata')
    times = np.asarray(eeg['times'], dtype=np.float64)
    return xr.DataArray(
        values.reshape(n_images * n_repetitions, n_sensors, n_times),
        dims=('presentation', 'sensor', 'time_bin'),
        coords={'stimulus_id': ('presentation', np.repeat([r['stimulus_id'] for r in rows], n_repetitions)),
                'image_index': ('presentation', np.repeat(np.arange(n_images), n_repetitions)),
                'repetition': ('presentation', np.tile(np.arange(n_repetitions), n_images)),
                'sensor': ('sensor', [str(name) for name in eeg['ch_names']]),
                'time_ms': ('time_bin', np.round(times * 1000).astype(int)),
                'time_s': ('time_bin', times)},
        attrs={'participant': participant, 'source_file': source_file, 'source_sha256': digest,
               'source_steps': SOURCE_STEPS, 'dataset': 'THINGS EEG2 (Gifford et al. 2022, NeuroImage 264:119754)'})


def images_folder(source: Path) -> tuple:
    """``(folder, given)`` of the THINGS images: ``object_images/`` of a source folder that the user gives
    (``given``: no pinned record checks it), else the ``things-images`` place, where the loader reads them."""
    from brainscore.data import packaging
    from brainscore.data.local import data_home
    given = source / 'object_images'
    if given.is_dir() and packaging._source_given:     # the default source folder too, when the user gives it
        return given, True
    images = data_home() / 'things-images'
    if not images.is_dir():
        raise FileNotFoundError(f'the THINGS images are not at {images}: run `{IMAGES_COMMAND}` (it shows the '
                                'licence of the images), then run this command again.')
    return images, False


def package(source: Path, output: Path, work: Path, part: str = '') -> None:
    images, given = images_folder(source)
    participants = PARTICIPANTS if not part else (part,)
    if part and part not in PARTICIPANTS:
        raise ValueError(f'unknown part {part!r}; one of {", ".join(PARTICIPANTS)}')
    read = []
    metadata = np.load(fetch('image_metadata.npy', source, work, read), allow_pickle=True).item()
    rows = stimuli(metadata, images)          # refuses before any EEG file is read
    output.mkdir(parents=True, exist_ok=True)
    if given:
        (output / NOT_VERIFIED).write_text(f'the images of {images}: a source given by the user; no pinned record '
                                           'checks them, so stimuli.csv records their sha256 as they are\n')
    record = _record()
    files = [[file, record[file]['bytes'], record[file]['sha256']]
             for file in ('image_metadata.npy', *(f'{p}.zip' for p in PARTICIPANTS))]
    _csv(output / 'stimuli.csv', list(rows[0]), [list(row.values()) for row in rows])     # written by each run
    _csv(output / 'files.csv', ['file', 'bytes', 'sha256'], files)
    of_split = {split: [r for r in rows if r['split'] == split] for split in SPLITS}
    for participant in participants:
        archive = fetch(f'{participant}.zip', source, work, read)
        for split, file_name in SPLITS.items():
            eeg = _eeg(archive, file_name, work)
            data = assembly(eeg, of_split[split], participant, f'{archive.name}/{file_name}', read[-1][3])
            del eeg
            target = output / f'{participant}_{split}.nc'
            data.to_netcdf(target)
            print(f'{participant} {split}: {dict(data.sizes)} {data.dtype} -> {target.name}', flush=True)
            del data
        if archive.parent == work:
            archive.unlink()        # one participant's download on the disk at a time


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--part', default='')
    args = parser.parse_args(argv)
    package(args.source, args.out, args.work, args.part)


if __name__ == '__main__':
    main(sys.argv[1:])

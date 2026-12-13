"""Package the THINGS EEG2 data (Gifford et al. 2022); ``package_data('things-eeg2')`` runs this.

    python -m brainscore.data.things_eeg2.data_packaging.package --source <folder> --out <new folder>
        --work <folder> [--part sub-01]

The images are those of the THINGS database (one folder per concept: ``aardvark/aardvark_01b.jpg``; licensed),
read at the one ``things-images`` place, ``$BRAINSCORE_DATA_HOME/things-images`` (``python -m brainscore.data
package things-images --accept-licence`` puts them there), or at ``object_images/`` of a source folder that the user
gives with ``--source`` (the default source folder is not read for images). An image of the ``things-images``
place is checked against the ``build.json`` of its build; the images of a given folder have no pinned record, and
the build records them as not verified. Every image that
``image_metadata.npy`` names must be there: the script refuses before it reads any EEG file and lists the missing
images. The EEG files come from the source folder when it has them (``osf/image_metadata.npy``, ``osf/sub-XX.zip``,
read where they are), else from OSF into ``--work`` (deleted after the build). A download and a file of the source
folder are checked against the bytes and the sha256 in ``osf_source.csv`` (as OSF states them) before they are
read. The EEG files are NumPy pickles (``allow_pickle``): read only files
you trust.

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
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from brainscore.data._local_build import write_new
from brainscore.data.things_eeg2.data import sha256

PARTICIPANTS = tuple(f'sub-{index:02d}' for index in range(1, 11))
IMAGES_COMMAND = 'python -m brainscore.data package things-images --accept-licence'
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
    checked against its recorded sha256 and bytes. Each file read is added to ``read`` (name, place, bytes, sha256)."""
    row = _record()[name]
    given = source / 'osf' / name
    if given.is_file():
        read.append((name, 'source folder', given.stat().st_size, _checked(given, row)))
        return given
    path = work / name
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = []

    def download(part: Path) -> None:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(row['url'], timeout=120) as response, part.open('wb') as handle:
                    shutil.copyfileobj(response, handle, 1 << 22)
                break
            except OSError as error:
                if attempt == 2:
                    raise RuntimeError(f'download of {name} from {row["url"]} failed: {error}') from None
        digest.append(_checked(part, row))
    write_new(path, download)
    read.append((name, row['url'], path.stat().st_size, digest[0]))
    return path


def stimuli(metadata: dict, images: Path, built: dict | None = None) -> list:
    """One row per image of the metadata; an error that lists every image missing under ``images``. ``built``: the
    files of the ``build.json`` of the ``things-images`` build, against which each image read is checked."""
    from brainscore.data._local_build import intact
    rows, missing, changed = [], [], []
    for split, key in (('training', 'train'), ('test', 'test')):
        for index, (name, concept, things) in enumerate(zip(metadata[f'{key}_img_files'],
                                                             metadata[f'{key}_img_concepts'],
                                                             metadata[f'{key}_img_concepts_THINGS'])):
            relative = f'{str(name).rsplit("_", 1)[0]}/{name}'
            path = images / relative
            if not path.is_file():
                missing.append(relative)
                continue
            if built is not None and not intact(path, built.get(relative)):
                changed.append(relative)
            rows.append({'split': split, 'image_index': index, 'stimulus_id': Path(str(name)).stem,
                         'concept': str(concept), 'things_concept': str(things), 'file': relative,
                         'bytes': path.stat().st_size, 'sha256': sha256(path)})
    if missing:
        raise FileNotFoundError(f'{len(missing)} images of image_metadata.npy are not under {images}: '
                                + ', '.join(missing[:20]) + (' ...' if len(missing) > 20 else ''))
    if changed:
        raise ValueError(f'{len(changed)} images under {images} are not the files that its build.json records (for '
                         f'example {changed[0]}): run `{IMAGES_COMMAND}`; it builds them again.')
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
    with path.open('w', newline='') as handle:      # a new file of this run (write_new)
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
    """``(folder, files of its build.json)`` of the THINGS images: ``object_images/`` of a source folder that the
    user gives (no build.json: no pinned record checks it), else the ``things-images`` place, where the loader reads
    them, with the files of the ``build.json`` of its build."""
    import json
    from brainscore.data.local import data_home
    from brainscore.data.packaging import source_folder
    given = source / 'object_images'
    if given.is_dir() and source.absolute() != source_folder('things-eeg2').absolute():
        return given, None
    images = data_home() / 'things-images'
    if not images.is_dir():
        raise FileNotFoundError(f'the THINGS images are not at {images}: run `{IMAGES_COMMAND}` (it shows the '
                                'licence of the images), then run this command again.')
    try:
        record = json.loads((images / 'build.json').read_text())
        files = record['files'] if record.get('name') == 'things-images' and isinstance(record['files'], dict) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        files = None
    if files is None:
        raise FileNotFoundError(f'the THINGS images at {images} have no build.json of the things-images build, so '
                                f'no record checks them: run `{IMAGES_COMMAND}`, then run this command again.')
    return images, files


def package(source: Path, output: Path, work: Path, part: str = '') -> None:
    images, built = images_folder(source)
    participants = PARTICIPANTS if not part else (part,)
    if part and part not in PARTICIPANTS:
        raise ValueError(f'unknown part {part!r}; one of {", ".join(PARTICIPANTS)}')
    read = []
    metadata = np.load(fetch('image_metadata.npy', source, work, read), allow_pickle=True).item()
    rows = stimuli(metadata, images, built)   # refuses before any EEG file is read
    output.mkdir(parents=True, exist_ok=True)
    (output / NOT_VERIFIED).unlink(missing_ok=True)
    if built is None:
        write_new(output / NOT_VERIFIED, lambda path: path.write_text(
            f'the images of {images}: a source given by the user; no pinned record checks them, so stimuli.csv '
            'records their sha256 as they are\n'))
    record = _record()
    files = [[file, record[file]['bytes'], record[file]['sha256']]
             for file in ('image_metadata.npy', *(f'{p}.zip' for p in PARTICIPANTS))]
    # Written again by each run, each into a new file.
    write_new(output / 'stimuli.csv', lambda path: _csv(path, list(rows[0]), [list(row.values()) for row in rows]))
    write_new(output / 'files.csv', lambda path: _csv(path, ['file', 'bytes', 'sha256'], files))
    of_split = {split: [r for r in rows if r['split'] == split] for split in SPLITS}
    for participant in participants:
        archive = fetch(f'{participant}.zip', source, work, read)
        for split, file_name in SPLITS.items():
            eeg = _eeg(archive, file_name, work)
            data = assembly(eeg, of_split[split], participant, f'{archive.name}/{file_name}', read[-1][3])
            del eeg
            target = output / f'{participant}_{split}.nc'
            write_new(target, data.to_netcdf)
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

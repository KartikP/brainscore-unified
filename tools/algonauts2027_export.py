"""Build and check an Algonauts 2027 All-Stars submission ZIP from local prediction files.

    python tools/algonauts2027_export.py --template submission_template.tsv \\
        --predictions <folder> --output <new.zip>

The template is the tab-separated ``submission_template.tsv`` of the development kit, with the
columns ``recording_id``, ``subject``, ``game`` and ``n_rows``. The folder holds exactly one
``<recording_id>.npy`` for each template row and nothing else: a real numeric array of shape
``(n_rows, 1134)``, rows in time order and columns in the official parcel order. Each array is
written as float32, with every row and column kept: no padding, no cut, no reorder.

The ZIP holds only ``predictions.npz`` at its root, with one key for each ``recording_id``. The
ZIP is built in a temporary folder beside ``--output``, opened again and compared with the
predictions value for value, and only then linked to ``--output``. An existing ``--output`` is
never replaced; on any failure no output is left. Files are read without pickle. The command
prints the recordings and rows of each participant. Exit status: 0 on success, 2 on a failure.
"""
import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

GAME = 'mariostars'
PARTICIPANTS = ('sub-01', 'sub-02', 'sub-03', 'sub-05', 'sub-06')
PARCELS = 1134
COLUMNS = ('recording_id', 'subject', 'game', 'n_rows')
INNER = 'predictions.npz'
_SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,199}')
_PARTICIPANT = re.compile(r'(sub-[A-Za-z0-9]+)_')
_TASK = re.compile(r'_task-([A-Za-z0-9]+)(?:_|$)')
_COUNT = re.compile(r'[1-9][0-9]*')
_SUFFIX = '_recording'
_TEMPORARY_PREFIX = '.algonauts2027-export-'


class ExportError(Exception):
    """A template, a prediction file or the archive does not meet the submission format."""


def read_template(path: Path) -> Dict[str, dict]:
    """The template rows by ``recording_id``, in template order, after all identity checks."""
    try:
        with open(path, newline='', encoding='utf-8-sig') as handle:
            lines = list(csv.reader(handle, delimiter='\t', quoting=csv.QUOTE_NONE, strict=True))
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise ExportError(f'cannot read template {path}: {error}') from error
    if not lines or len(lines[0]) != len(COLUMNS) or set(lines[0]) != set(COLUMNS):
        raise ExportError(f'template {path}: the header must have exactly the columns '
                          f'{", ".join(COLUMNS)} (tab-separated); found {lines[0] if lines else "nothing"}')
    header = lines[0]
    rows = []
    for number, fields in enumerate(lines[1:], start=2):
        if len(fields) != len(COLUMNS):
            raise ExportError(f'template line {number}: expected 4 fields separated by tabs, found {len(fields)}')
        row = dict(zip(header, fields))
        if not _SAFE_ID.fullmatch(row['recording_id']):
            raise ExportError(f'template line {number}: unsafe recording_id {row["recording_id"]!r}; use only '
                              f'letters, digits, "_", "." and "-", starting with a letter or digit')
        rows.append((number, row))
    if not rows:
        raise ExportError(f'template {path} has no recordings')
    seen, folded = {}, {}
    for number, row in rows:
        identifier = row['recording_id']
        if identifier in seen:
            raise ExportError(f'template lines {seen[identifier]} and {number}: duplicate recording_id {identifier}')
        if identifier.casefold() in folded:
            raise ExportError(f'template lines {folded[identifier.casefold()]} and {number}: recording_ids differ '
                              f'only in case, so their files cannot be told apart: {identifier}')
        seen[identifier] = folded[identifier.casefold()] = number
    recordings = {}
    for number, row in rows:
        identifier = row['recording_id']
        participant = _PARTICIPANT.match(identifier)
        if not participant or row['subject'] not in (participant.group(1), participant.group(1)[len('sub-'):]):
            raise ExportError(f'template line {number}: subject {row["subject"]!r} does not match the participant '
                              f'at the start of recording_id {identifier}')
        task = _TASK.search(identifier)
        if row['game'] != GAME or not task or task.group(1) != GAME:
            raise ExportError(f'template line {number}: game {row["game"]!r} and the task of recording_id '
                              f'{identifier} must both be {GAME}')
        if not identifier.endswith(_SUFFIX):
            raise ExportError(f'template line {number}: recording_id {identifier} must end with {_SUFFIX}, '
                              f'the video ID without .mp4')
        if not _COUNT.fullmatch(row['n_rows']):
            raise ExportError(f'template line {number}: n_rows {row["n_rows"]!r} must be a positive integer')
        recordings[identifier] = {'participant': participant.group(1), 'n_rows': int(row['n_rows'])}
    found = {recording['participant'] for recording in recordings.values()}
    if found - set(PARTICIPANTS):
        raise ExportError(f'template {path}: unknown participant {", ".join(sorted(found - set(PARTICIPANTS)))}; '
                          f'expected only {", ".join(PARTICIPANTS)}')
    if set(PARTICIPANTS) - found:
        raise ExportError(f'template {path}: missing participant '
                          f'{", ".join(sorted(set(PARTICIPANTS) - found))}; use the full template')
    return recordings


def check_folder(predictions: Path, recordings: Dict[str, dict]) -> None:
    """The folder holds exactly one regular ``<recording_id>.npy`` file for each recording."""
    try:
        entries = {entry.name: entry for entry in os.scandir(predictions)}
    except OSError as error:
        raise ExportError(f'cannot list predictions folder {predictions}: {error}') from error
    wanted = {f'{identifier}.npy' for identifier in recordings}
    missing, extra = sorted(wanted - set(entries)), sorted(set(entries) - wanted)
    if missing or extra:
        raise ExportError(f'predictions folder {predictions} does not match the template: '
                          f'{len(missing)} missing prediction file(s) {missing[:5]}, '
                          f'{len(extra)} extra file(s) {extra[:5]}; give one <recording_id>.npy for each '
                          f'template row and nothing else')
    for name in sorted(wanted):
        if not entries[name].is_file(follow_symlinks=False):
            raise ExportError(f'{predictions / name}: must be a regular file, not a link or a folder')


def load_prediction(path: Path, n_rows: int) -> np.ndarray:
    """The array of one file as float32, after the format, shape and value checks."""
    name = path.name[:-len('.npy')]
    try:
        array = np.load(path, mmap_mode='r', allow_pickle=False)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ExportError(f'{name}: cannot read as a .npy file without pickle: {error}') from error
    if not isinstance(array, np.ndarray):
        if hasattr(array, 'close'):
            array.close()
        raise ExportError(f'{name}: the file is not one array saved with numpy.save')
    if array.dtype.kind not in 'iuf':
        raise ExportError(f'{name}: dtype {array.dtype} is not a real integer or float type; save a float array')
    if array.shape != (n_rows, PARCELS):
        raise ExportError(f'{name}: shape {array.shape}, the template requires ({n_rows}, {PARCELS}) '
                          f'(n_rows time points by parcels); do not pad or cut rows')
    if array.dtype.kind == 'f' and not np.isfinite(array).all():
        raise ExportError(f'{name}: the predictions are not all finite (NaN or infinity)')
    with np.errstate(over='ignore'):
        converted = np.array(array, dtype=np.float32, order='C', copy=True)
    del array
    if not np.isfinite(converted).all():
        raise ExportError(f'{name}: values exceed the float32 range; float32 conversion gives infinity')
    return converted


def write_archive(archive: Path, recordings: Dict[str, dict], predictions: Path) -> None:
    """Write ``predictions.npz`` beside ``archive``, then the ZIP that holds only it."""
    inner = archive.with_name(INNER)
    with zipfile.ZipFile(inner, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as npz:
        for identifier, recording in recordings.items():
            array = load_prediction(predictions / f'{identifier}.npy', recording['n_rows'])
            with npz.open(f'{identifier}.npy', 'w', force_zip64=True) as member:
                np.lib.format.write_array(member, array, allow_pickle=False)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as outer:
        outer.write(inner, INNER)
    inner.unlink()


def verify_archive(archive: Path, recordings: Dict[str, dict], predictions: Path) -> None:
    """Open ``archive`` again and compare membership, dtype, shape and every value with the predictions."""
    with tempfile.TemporaryDirectory(prefix=_TEMPORARY_PREFIX, dir=archive.parent) as folder:
        inner = Path(folder) / INNER
        try:
            with zipfile.ZipFile(archive) as outer:
                names = outer.namelist()
                if names != [INNER]:
                    raise ExportError(f'archive check failed: the ZIP must hold only {INNER} at its root, '
                                      f'found {names[:5]}')
                with outer.open(INNER) as source, open(inner, 'wb') as target:
                    shutil.copyfileobj(source, target, 1 << 20)
            with zipfile.ZipFile(inner) as npz_zip:
                members = npz_zip.namelist()
            wanted = {f'{identifier}.npy' for identifier in recordings}
            if len(members) != len(set(members)) or set(members) != wanted:
                missing, extra = sorted(wanted - set(members)), sorted(set(members) - wanted)
                raise ExportError(f'archive check failed: {INNER} keys differ from the template: '
                                  f'missing {missing[:5]}, extra {extra[:5]}, {len(members)} members')
            with np.load(inner, allow_pickle=False) as npz:
                for identifier, recording in recordings.items():
                    stored = npz[identifier]
                    if stored.dtype != np.float32:
                        raise ExportError(f'archive check failed: {identifier} has dtype {stored.dtype}, not float32')
                    if stored.shape != (recording['n_rows'], PARCELS):
                        raise ExportError(f'archive check failed: {identifier} has shape {stored.shape}')
                    expected = load_prediction(predictions / f'{identifier}.npy', recording['n_rows'])
                    if not np.array_equal(stored, expected):
                        raise ExportError(f'archive check failed: {identifier} values differ from the prediction file')
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            raise ExportError(f'archive check failed: {error}') from error


def export(template: Path, predictions: Path, output: Path) -> Dict[str, List[int]]:
    """Build, check and publish the ZIP; the recordings and rows of each participant."""
    output = output.absolute()
    if output.suffix != '.zip':
        raise ExportError(f'--output {output} must end with .zip')
    if os.path.lexists(output):
        raise ExportError(f'--output {output} exists; give a new path, the existing file is kept')
    if not output.parent.is_dir():
        raise ExportError(f'--output folder {output.parent} does not exist; create it first')
    if predictions.resolve() in (output.parent.resolve(), *output.parent.resolve().parents):
        raise ExportError(f'--output {output} must be outside the predictions folder {predictions}')
    recordings = read_template(template)
    check_folder(predictions, recordings)
    folder = Path(tempfile.mkdtemp(prefix=_TEMPORARY_PREFIX, dir=output.parent))
    try:
        archive = folder / output.name
        write_archive(archive, recordings, predictions)
        verify_archive(archive, recordings, predictions)
        try:
            os.link(archive, output)
        except FileExistsError as error:
            raise ExportError(f'--output {output} appeared during the export; the existing file is kept') from error
        except OSError as error:
            raise ExportError(f'cannot publish {output}: {error}') from error
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    totals = {participant: [0, 0] for participant in PARTICIPANTS}
    for recording in recordings.values():
        totals[recording['participant']][0] += 1
        totals[recording['participant']][1] += recording['n_rows']
    return totals


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__.split('\n\n', 2)[2])
    parser.add_argument('--template', type=Path, required=True, help='the submission_template.tsv of the kit')
    parser.add_argument('--predictions', type=Path, required=True, help='folder of <recording_id>.npy files')
    parser.add_argument('--output', type=Path, required=True, help='new ZIP path; must not exist')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        totals = export(arguments.template, arguments.predictions, arguments.output)
    except ExportError as error:
        print(f'error: {error}', file=sys.stderr)
        return 2
    print(f'wrote and checked {arguments.output.absolute()}')
    for participant, (count, rows) in totals.items():
        print(f'{participant}\t{count} recordings\t{rows} rows')
    print(f'total\t{sum(count for count, _ in totals.values())} recordings\t'
          f'{sum(rows for _, rows in totals.values())} rows')
    return 0


if __name__ == '__main__':
    sys.exit(main())

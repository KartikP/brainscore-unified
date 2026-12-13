"""The hosted LeBel2023-UTS03 files: one responses assembly shared by two stimulus sets.

Built with the registered default settings by ``data_packaging/package_hosted.py``.
Each file is fetched once, checked against its sha1 and cached locally. A local build in the default
output of ``package_data('lebel2023')`` is read first when its ``build.json`` states that it passed its check
and the file still has the sha1 that ``build.json`` records.
"""
import os
import time
from typing import Optional

BUCKET = 'brainscore-storage'
FOLDER = 'brainscore-language/data/LeBel2023-UTS03'   # datasets live under <domain>/data/, not benchmarks/
ASSEMBLY_ID = 'LeBel2023-UTS03'
TR_STIMULI_ID = 'LeBel2023-UTS03'
WORD_STIMULI_ID = 'LeBel2023-UTS03-words'

# From package_hosted.py's output for the upload of 2026-11-04.
SHA1: dict[str, Optional[str]] = {
    'assembly': 'e03fd25503004d82ea932e272dbbdcb867d99a92',
    'TR stimuli': '9ddf67c7f3f9702473248eb15a877377d11732e6',
    'word stimuli': 'ce3d1ba0dc7457d189547ca8cda2c87ebcc8d5c8',
}
VERSION_ID: dict[str, Optional[str]] = {
    'assembly': 'sqH77RYfzyxn4KGU7TKNgmxg23E4iH0B',
    'TR stimuli': 'dcla2zdqjR08vrjBUeqWoEUCrBniO_2k',
    'word stimuli': 'MfKR5NqpBCCHkYW.CBfAQMVcvGDFeUCB',
}


def available() -> bool:
    return all(SHA1.values()) and all(VERSION_ID.values())


_READ = ('identical', 'same content, bytes differ', 'agrees with the record')   # checks that passed
_UNCHANGED: dict = {}   # (device, inode, size, mtime, change time, sha1): whether the file has the sha1 of its
# build; read once while these stay. An overwrite in place changes the change time (POSIX): elsewhere, and
# within 2 s of the last change (a coarse clock), the sha1 is read at each load.


def _built(name: str, file: str):
    """``file`` in ``$BRAINIO_HOME/packaged/<name>`` when build.json states its passed check and the file still has
    the sha1 that build.json records, else None. A file that changed after its check is not read, with a warning."""
    import json
    import warnings
    from brainscore.data.packaging import brainio_home
    from brainscore_core.supported_data_standards import sha1_hash
    folder = brainio_home() / 'packaged' / name
    try:
        entry = json.loads((folder / 'build.json').read_text())['files'][file]
        stat = (folder / file).stat()
        if entry['check'] not in _READ:
            return None
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, entry['sha1'])
        same = _UNCHANGED.get(key)
        if same is None:
            same = stat.st_size == entry['bytes'] and sha1_hash(folder / file) == entry['sha1']
            if os.name == 'posix' and time.time_ns() - stat.st_ctime_ns > 2 * 10 ** 9:
                _UNCHANGED[key] = same
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if same:
        return folder / file
    warnings.warn(f'{folder / file} is not read: it changed after the check of its build (its sha1 is not the one '
                  f'{folder / "build.json"} records), so the hosted file is asked for.')
    return None


def _fetch(kind: str, identifier: str, extension: str, prefix: str):
    """A local build that passed its check (``package_data('lebel2023')``), else the hosted file."""
    from brainscore_core.supported_data_standards.brainio.s3 import get_path
    built = _built('lebel2023', f'{prefix}{identifier}.{extension}')
    if built is not None:
        return built
    return get_path(identifier, extension, BUCKET, VERSION_ID[kind], SHA1[kind],
                    filename_prefix=prefix, folder_name=FOLDER)


def _stimulus_set(kind: str, identifier: str, name: str):
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    # A context such as "NA" or "null" is text, not a missing value, and word onset
    # times must read back exactly as written.
    stimuli = StimulusSet(pd.read_csv(_fetch(kind, identifier, 'csv', 'stimulus_'),
                                      keep_default_na=False, float_precision='round_trip'))
    stimuli.identifier = name
    stimuli.stimulus_paths = {}          # text only; no files to resolve
    return stimuli


def tr_stimulus_set():
    from .data import DEFAULT_CONTEXT_TR, IDENTIFIER
    return _stimulus_set('TR stimuli', TR_STIMULI_ID, f'{IDENTIFIER}-context{DEFAULT_CONTEXT_TR}tr')


def word_stimulus_set():
    from .data import DEFAULT_CONTEXT_WORDS, IDENTIFIER
    return _stimulus_set('word stimuli', WORD_STIMULI_ID, f'{IDENTIFIER}-words{DEFAULT_CONTEXT_WORDS}')


def assembly():
    import xarray as xr
    from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
    from .data import IDENTIFIER, TR_SEC
    responses = NeuroidAssembly(xr.open_dataarray(_fetch('assembly', ASSEMBLY_ID, 'nc', 'assy_')).load())
    responses.name = IDENTIFIER
    responses.attrs['tr_sec'] = TR_SEC
    return responses

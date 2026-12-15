"""A cache folder that the user set on a drive that is not there.

A cache variable that is set to a folder on an external drive (``/Volumes/<name>``, ``/mnt/<name>``,
``/media/<user>/<name>``) when that drive is absent would make the cache on the system disk. This check reads only
the variables that are set, follows a symbolic link in the path, and makes no folder. Limit: an empty mount folder
on Linux looks like a normal folder.
"""
import os
from pathlib import Path

CACHE_VARIABLES = ('RESULTCACHING_HOME', 'BRAINIO_HOME', 'BRAINSCORE_DATA_HOME', 'HF_HOME', 'TORCH_HOME')
MOUNT_ROOTS = {'/Volumes': 1, '/mnt': 1, '/media': 2}       # root: the levels of folders below it that name a drive


def _drive(path: str, roots: dict) -> Path | None:
    """The mount folder of a drive that ``path`` is on, when ``path`` is below one of ``roots`` and that root is
    not itself a mount."""
    for root, levels in roots.items():
        root = Path(os.path.realpath(root))
        if os.path.ismount(root):       # the root is the drive (/mnt on many cloud machines): a new folder is right
            continue
        if Path(path).is_relative_to(root) and len(Path(path).relative_to(root).parts) >= levels:
            return root.joinpath(*Path(path).relative_to(root).parts[:levels])
    return None


def check_cache_drives() -> None:
    """Raise ``OSError`` with each problem of ``absent_drive_problems`` (``score()`` runs it first)."""
    if absent := absent_drive_problems():
        raise OSError('\n'.join(absent.values()))


def absent_drive_problems(environ=None, roots=None) -> dict:
    """``{variable: problem text}`` for each cache variable that is set to a folder on a drive that is not there.
    ``RESULTCACHING_HOME`` is not checked when the result cache is disabled."""
    environ = os.environ if environ is None else environ
    roots = MOUNT_ROOTS if roots is None else roots
    problems = {}
    for variable in CACHE_VARIABLES:
        value = environ.get(variable)
        if not value:
            continue
        if variable == 'RESULTCACHING_HOME':
            from brainscore_core.extraction_cache import store_enabled
            if not store_enabled(''):
                continue
        drive = _drive(os.path.realpath(os.path.expanduser(value)), roots)
        if drive is not None and not drive.is_dir():
            problems[variable] = (f'{variable}={value}: the drive {drive} is not there (not mounted). Connect the '
                                  f'drive, or set {variable} to a folder on a drive that is there before you start '
                                  f'Python. If {drive} is a normal folder and not a drive, make it first '
                                  f'(mkdir -p {drive}). No folder is made, so that the cache does not fill the '
                                  f'system disk.')
    return problems

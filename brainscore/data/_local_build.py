"""The check at the time of use of a local build, which the data plugins and ``packaging`` share.

A file of a local build is read only when it is the file that its build wrote: the bytes and the sha1 that the
``build.json`` of its build records for it.
"""
import json
import os
import tempfile
import time
from pathlib import Path

from brainscore_core.supported_data_standards import sha1_hash

__all__ = ['READABLE', 'build_lock', 'built_file', 'has', 'intact', 'take_lock', 'writable_place', 'write_new']

READABLE = ('identical', 'same content, bytes differ', 'agrees with the record')    # checks that passed

_UNCHANGED: dict = {}   # (device, inode, size, mtime, change time, digest) of a file: whether it has that digest


def has(path: Path, digest: str, hash_file=None) -> bool:
    """Whether the file ``path`` has ``digest`` now. The answer is kept in the process while the file keeps its
    device, inode, size and both times (an overwrite in place changes the change time on POSIX); elsewhere, and
    within 2 s of the last change (a coarse clock), the file is read at each call."""
    info = Path(path).stat()
    key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, digest)
    if key in _UNCHANGED:
        return _UNCHANGED[key]
    same = (hash_file or sha1_hash)(path) == digest
    if os.name == 'posix' and time.time_ns() - info.st_ctime_ns > 2 * 10 ** 9:
        _UNCHANGED[key] = same
    return same


def intact(path: Path, entry) -> bool:
    """Whether ``path`` is the file that its ``build.json`` entry states: its bytes and its sha1."""
    try:
        return Path(path).is_file() and Path(path).stat().st_size == entry['bytes'] and has(path, entry['sha1'])
    except (OSError, KeyError, TypeError):
        return False


def built_file(folder: Path, file: str, command: str) -> Path | None:
    """``folder/file`` when the ``build.json`` of ``folder`` lists it with a check of ``READABLE`` and the file is the
    one that it records; None when the folder has no such file (the hosted file is read then). A listed file that
    changed after its check is refused with ``command``, which builds it again: it is never replaced in silence by
    the hosted file."""
    path = Path(folder) / file
    try:
        entry = json.loads((Path(folder) / 'build.json').read_text())['files'][file]
        readable = entry['check'] in READABLE
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not readable or not os.path.lexists(path):
        return None
    if intact(path, entry):
        return path
    raise ValueError(f'{path} is not read: it is not the file that its build wrote (its bytes or sha1 differ from '
                     f'{Path(folder) / "build.json"}). Run `{command}`: it builds it again.')


def writable_place(root: Path, relative, apart: Path | None = None) -> Path:
    """``root/relative``, where a write, a move or a removal may go: refused (``FileExistsError``) when a folder
    between ``root`` and the file is a link or not a folder (nothing is written through a link), when the place is a
    folder, or when ``root`` and ``apart`` (the hosted folder and the local build folder) are one real folder."""
    root = Path(root)
    if apart is not None and root.resolve() == Path(apart).resolve():
        raise FileExistsError(f'{root} and {apart} are the same folder (through a link): hosted files and a local '
                              'build are kept apart, so nothing is written. Make them two folders (remove the link), '
                              'then run again.')
    folder = root
    for step in Path(relative).parts[:-1]:
        folder = folder / step
        if folder.is_symlink() or (os.path.lexists(folder) and not folder.is_dir()):
            raise FileExistsError(f'{folder} is a link or not a folder: nothing is written through it. Move it '
                                  'away, then run again.')
    if os.path.isdir(root / relative) and not os.path.islink(root / relative):
        raise FileExistsError(f'{root / relative} is a folder, not a file: it is kept. Move it away, then run again.')
    return root / relative


def write_new(destination: Path, write) -> Path:
    """Write ``destination`` with ``write(path)`` into a new file that this call creates (an exclusive create) in its
    folder, then put that file in its place with ``os.replace``: no existing file or link there is opened."""
    handle, name = tempfile.mkstemp(prefix=f'.{Path(destination).name}.', suffix='.part', dir=Path(destination).parent)
    os.close(handle)
    try:
        write(Path(name))
        os.replace(name, destination)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(destination)


def build_lock(destination: Path) -> Path:
    """The lock file of one output: a build into it takes it."""
    return Path(destination).with_name(f'.brainscore-build-{Path(destination).name}.lock')


def take_lock(lock: Path, place: Path) -> Path:
    """Take the lock file ``lock`` of ``place``: a second run that needs it is refused while one runs."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        raise FileExistsError(f'another run packages into {place} now, or a run was killed: when no other '
                              f'run is active, delete {lock} and run again') from None
    return lock

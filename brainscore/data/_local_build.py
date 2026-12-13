"""The file helpers of a local build, which the data plugins and ``packaging`` share.

A build publishes only files that passed its check (``packaging``), so a file of a local build is read as it is, as
a file of ``~/.brainio`` is after its download check.
"""
import os
import tempfile
from pathlib import Path

__all__ = ['build_lock', 'built_file', 'intact', 'take_lock', 'writable_place', 'write_new']


def intact(path: Path, entry) -> bool:
    """Whether ``path`` is the file that its ``build.json`` entry states: its bytes and its sha1."""
    from brainscore_core.supported_data_standards import sha1_hash
    try:
        return Path(path).is_file() and Path(path).stat().st_size == entry['bytes'] and sha1_hash(path) == entry['sha1']
    except (OSError, KeyError, TypeError):
        return False


def built_file(folder: Path, file: str) -> Path | None:
    """``folder/file`` when the local build in ``folder`` has it, else None (the hosted file is read then)."""
    path = Path(folder) / file
    return path if path.is_file() else None


def writable_place(root: Path, relative) -> Path:
    """``root/relative``, where a write, a move or a removal may go: refused (``FileExistsError``) when a folder
    between ``root`` (the data home, or an output) and the file is a link or not a folder, so that nothing is written
    through a link, or when the place is a folder."""
    folder = Path(root)
    for step in Path(relative).parts[:-1]:
        folder = folder / step
        if folder.is_symlink() or (os.path.lexists(folder) and not folder.is_dir()):
            raise FileExistsError(f'{folder} is a link or not a folder: nothing is written through it. To keep the '
                                  'data on another disk, set BRAINSCORE_DATA_HOME (or BRAINIO_HOME) to a folder there.')
    if os.path.isdir(Path(root) / relative) and not os.path.islink(Path(root) / relative):
        raise FileExistsError(f'{Path(root) / relative} is a folder, not a file: it is kept. Move it away, then run '
                              'again.')
    return Path(root) / relative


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

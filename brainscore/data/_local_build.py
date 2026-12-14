"""The file helpers of a local build, which the data plugins and ``packaging`` share.

A build publishes only files that passed its check (``packaging``), so a file of a local build is read as it is, as
a file of ``~/.brainio`` is after its download check.
"""
import os
import tempfile
from pathlib import Path

__all__ = ['built_file', 'write_new']


def built_file(folder: Path, file: str) -> Path | None:
    """``folder/file`` when the local build in ``folder`` has it, else None (the hosted file is read then)."""
    path = Path(folder) / file
    return path if path.is_file() else None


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

"""The check at the time of use of a local build, which the data plugins and ``packaging`` share.

A file of a local build is read only when it is the file that its build wrote: the bytes and the sha1 that the
``build.json`` of its build records for it.
"""
import os
import time
from pathlib import Path

from brainscore_core.supported_data_standards import sha1_hash

__all__ = ['has', 'intact']

_UNCHANGED: dict = {}   # (device, inode, size, mtime, change time, digest) of a file: whether it has that digest


def has(path: Path, digest: str, hash_file=sha1_hash) -> bool:
    """Whether the file ``path`` has ``digest`` now. The answer is kept in the process while the file keeps its
    device, inode, size and both times (an overwrite in place changes the change time on POSIX); elsewhere, and
    within 2 s of the last change (a coarse clock), the file is read at each call."""
    info = Path(path).stat()
    key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, digest)
    if key in _UNCHANGED:
        return _UNCHANGED[key]
    same = hash_file(path) == digest
    if os.name == 'posix' and time.time_ns() - info.st_ctime_ns > 2 * 10 ** 9:
        _UNCHANGED[key] = same
    return same


def intact(path: Path, entry) -> bool:
    """Whether ``path`` is the file that its ``build.json`` entry states: its bytes and its sha1."""
    try:
        return Path(path).is_file() and Path(path).stat().st_size == entry['bytes'] and has(path, entry['sha1'])
    except (OSError, KeyError, TypeError):
        return False

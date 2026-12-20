"""Local pre-flight for the shipped multi-gigabyte model checkpoints.

No network requests or prompts. Like ``brainscore.data.local``, a missing asset
raises instructions naming the source, destination, and next step. Managed
CI/EC2 runs can opt out with ``BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1``.

Each pre-flight also compares the stated checkpoint size with the memory of the
machine, also for a checkpoint that is cached (``_check_checkpoint_memory``).

``download`` fetches one file: it continues a cut download, retries, checks the
file and gives it its final name only when it is complete.
"""

import contextlib
import errno
import http.client
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time
import urllib.error
import urllib.request
import warnings
from brainscore_core.memory import MemoryError as CheckpointMemoryError

from brainscore import LoadError


__all__ = ['ModelDownloadRequired', 'hf_preflight', 'file_preflight', 'download']

SKIP_ENV = 'BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK'


class ModelDownloadRequired(LoadError):
    """A large checkpoint needs downloading; the message explains how. A ``LoadError``, so a ``RuntimeError``."""


def _present(filename) -> bool:
    return isinstance(filename, (str, Path)) and Path(filename).is_file() \
        and Path(filename).stat().st_size > 0


def _memory(size: float = 0) -> tuple:
    """``(total, free)`` bytes of host and GPU memory together; each CUDA device counts. Apple GPUs share the host
    memory: one pool, counted once. torch is read when it is loaded, and imported when ``size`` is larger than the
    free host memory (the load needs torch then anyway); no torch means no GPU."""
    import psutil
    from brainscore_core.memory import get_host_available_memory
    total, free = psutil.virtual_memory().total, get_host_available_memory()
    torch = sys.modules.get('torch')
    if torch is None and size > free:
        try:
            import torch
        except ImportError:
            torch = None
    if torch is not None and torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            device_free, device_total = torch.cuda.mem_get_info(device)
            total, free = total + device_total, free + device_free
    return total, free


def _check_checkpoint_memory(identifier: str, approximate_gb: float, *, loaded_as_stored: bool = False) -> None:
    """Compare the stated checkpoint size with the memory of the machine. Larger than the memory of host and GPU
    together is a warning: the size of a download is not the memory of the loaded model when the model converts
    its weights (another precision), loads a part, or places a part on the disk.

    ``loaded_as_stored=True`` states that the model's code loads the complete checkpoint at its stored precision,
    with no conversion and no offload to the disk: only then is a size larger than the total memory a refusal,
    ``brainscore_core.memory.MemoryError``. Larger than the free memory is always a warning, never a stop."""
    size = approximate_gb * 1e9
    total, free = _memory(size)
    stated = f'{identifier}: the checkpoint is about {approximate_gb:.1f} GB'
    if size > total and loaded_as_stored:
        raise CheckpointMemoryError(
            f'{stated}, more than the total memory of this machine ({total / 1e9:.1f} GB of host and GPU memory '
            'together), and the model loads it as stored, so it cannot load here. Run it on a machine with more '
            'memory.')
    if size > total:
        warnings.warn(f'{stated}, more than the total memory of this machine ({total / 1e9:.1f} GB of host and GPU '
                      'memory together). The model can still load if it converts or offloads its weights; else the '
                      'load stops.', stacklevel=3)
    elif size > free:
        warnings.warn(f'{stated}, more than the free memory now ({free / 1e9:.1f} GB of host and GPU memory '
                      'together). The load can be slow or stop: close other programs first.', stacklevel=3)


def _require_download(identifier, source, destination, approximate_gb, relocate):
    if os.environ.get(SKIP_ENV) == '1':
        return
    destination = Path(destination).expanduser().absolute()
    # The cache may not exist yet. Check its filesystem without creating it.
    existing = destination.parent
    while not existing.exists():
        existing = existing.parent
    required_gb = approximate_gb * 1.1 + 1  # staging/metadata headroom
    try:
        free_gb = shutil.disk_usage(existing).free / 1e9
        disk_status = f'{free_gb:.1f} GB free; budget about {required_gb:.1f} GB.'
        if free_gb < required_gb:
            disk_status += ' Insufficient free disk for this estimate.'
    except OSError as error:
        disk_status = f'Could not check free disk: {error}.'
    raise ModelDownloadRequired('\n'.join([
        f'{identifier} (model weights) requires a download to',
        f'    {destination}',
        '',
        'Why you have to fetch it: pretrained weights are not shipped with Brain-Score.',
        f'Get it from: {source}',
        f'What to download: approximately {approximate_gb:.1f} GB of checkpoint files.',
        f'Free disk: {disk_status}',
        '',
        f'Then either populate the cache yourself, or set {SKIP_ENV}=1 and retry',
        'to allow the download without this check (including in CI/EC2).',
        f'To change the destination: {relocate}',
        'This is a disk estimate; the memory check compares the size with the memory of this machine.',
    ]))


def hf_preflight(identifier: str, repo_id: str, approximate_gb: float, *, revision: str | None = None,
                 loaded_as_stored: bool = False) -> dict:
    """Check local weights and return kwargs for every checkpoint loader.

    Fully cached weights load with ``local_files_only=True``: a new upstream
    revision cannot trigger an unannounced download. Config alone or a partial
    shard set does not count as cached. Sizes budget a full checkpoint, even
    when some shards are present; they are approximate, not remaining bytes.
    The opt-out restores the loaders' normal online behaviour and skips disk
    checks. It does not override Hugging Face's own offline settings.
    A pinned revision checks that snapshot rather than the cache's main ref,
    and is returned unchanged in the loader kwargs. The memory check
    (``_check_checkpoint_memory``) runs first, also with the opt-out.
    """
    _check_checkpoint_memory(identifier, approximate_gb, loaded_as_stored=loaded_as_stored)
    from huggingface_hub import constants, try_to_load_from_cache
    from transformers.utils import hub

    # Transformers 4 honours legacy overrides; 5 uses the Hub cache directly.
    cache = Path(getattr(hub, 'TRANSFORMERS_CACHE', constants.HF_HUB_CACHE))
    cache = cache.expanduser().absolute()
    kwargs = {'cache_dir': str(cache)}
    if revision is not None:
        kwargs['revision'] = revision
    if os.environ.get(SKIP_ENV) == '1':
        return kwargs

    def cached(filename):
        selection = {} if revision is None else {'revision': revision}
        return try_to_load_from_cache(repo_id, filename, cache_dir=cache, **selection)

    complete = False
    if _present(cached('config.json')):
        for weights in ('model.safetensors', 'pytorch_model.bin'):
            if _present(cached(weights)):
                complete = True
                break
            index = cached(weights + '.index.json')
            if not _present(index):
                continue
            try:
                shards = set(json.loads(Path(index).read_text())['weight_map'].values())
                complete = bool(shards) and all(_present(cached(s)) for s in shards)
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                complete = False
            if complete:
                break
    if complete:
        return {**kwargs, 'local_files_only': True}
    _require_download(
        identifier, f'https://huggingface.co/{repo_id}' + (f'/tree/{revision}' if revision else ''),
        cache / ('models--' + repo_id.replace('/', '--')), approximate_gb,
        'set HF_HUB_CACHE before starting Python (or TRANSFORMERS_CACHE if already set).',
    )
    return kwargs


def file_preflight(identifier: str, source: str, destination: Path,
                   approximate_gb: float, *, loaded_as_stored: bool = False) -> None:
    """Same guard for a checkpoint downloaded directly to a file."""
    _check_checkpoint_memory(identifier, approximate_gb, loaded_as_stored=loaded_as_stored)
    if not _present(destination):
        _require_download(
            identifier, source, destination, approximate_gb,
            'set HF_HOME or XDG_CACHE_HOME before starting Python.',
        )


# --- download ---

_RETRY_WAITS = (5, 20)        # seconds before the attempt after the first and the second attempt with no new byte
_IDLE_ATTEMPTS = 3            # attempts in a row with no new byte that stop the download
_FINAL_REFUSALS = {401, 403, 404, 410}       # HTTP refusals that are raised at once, with no retry


def _headers(answer) -> dict:
    return getattr(answer, 'headers', None) or {}


def _strong(tag) -> bool:
    return bool(tag) and not tag.startswith('W/')


def _stated_total(answer, status: int) -> int | None:
    """The size of the whole file that an answer states: the total of ``Content-Range`` (``.../<total>``), or the
    ``Content-Length`` of a 200. The length of a 206 is only the length of its range, never the total."""
    headers = _headers(answer)
    total = (headers.get('Content-Range') or '').rpartition('/')[2]
    if total.isdigit():
        return int(total)
    length = headers.get('Content-Length') or ''
    return int(length) if status != 206 and length.isdigit() else None


def _range_start(answer) -> int | None:
    """The first byte of a 206 answer (``Content-Range: bytes <first>-<last>/<total>``), or None."""
    value = (_headers(answer).get('Content-Range') or '').strip()
    first = value[len('bytes '):].partition('-')[0] if value.startswith('bytes ') else ''
    return int(first) if first.isdigit() else None


class _Part:
    """The part file and what this run knows of it.

    ``tag``: the strong ETag of the server's file that the bytes of the part belong to (None: not known).
    ``proved``: the bytes are of one version of the file, shown in this run: written by answers of this run under one
    ETag (or by one answer), or a part of an earlier run whose ETag an answer of this run confirmed.
    ``total``: the size of the whole file that the server stated in this run (None: not stated)."""

    def __init__(self, part: Path, tag_file: Path, resume):
        self.file, self.tag_file, self.resume = part, tag_file, resume
        stored = tag_file.read_text().strip() if resume == 'etag' and tag_file.is_file() else None
        if not resume or (resume == 'etag' and not _strong(stored)):
            self.clear()
        else:
            self.tag = stored if resume == 'etag' else None
            self.proved, self.total = self.size == 0, None

    @property
    def size(self) -> int:
        return self.file.stat().st_size if self.file.is_file() else 0

    def clear(self) -> None:
        self.file.unlink(missing_ok=True)
        self.tag_file.unlink(missing_ok=True)
        self.tag, self.proved, self.total = None, True, None

    def restart(self, tag, total) -> None:
        """A new version from byte 0: an answer with the whole file."""
        self.clear()
        self.tag, self.total = tag, total
        if self.resume == 'etag' and tag:
            self.tag_file.write_text(tag)


def _continues(part: _Part, check) -> bool:
    """Whether a cut part can be continued: an ETag ties the bytes to one version, or a ``check`` decides at the end.
    Else the next request asks for the whole file again."""
    return part.size > 0 and (part.tag is not None or check is not None)


def _appends(answer, status: int, start: int, part: _Part, tag) -> bool:
    """Whether a 206 answer continues the part: it starts at the byte asked for, has the ETag of the part (when the
    part has one), and states no other total than the one known."""
    total = _stated_total(answer, status)
    return (status == 206 and _range_start(answer) == start and (part.tag is None or tag == part.tag)
            and (total is None or part.total is None or total == part.total))


def _proves_end(refused, part: _Part, known, check) -> bool:
    """Whether a 416 answer (nothing past the part) proves that the part is the whole file: its size is the known
    total (``expected_bytes``, or the one stated in this run) or the total of ``bytes */N``, the totals agree, and
    the version is shown: the part's ETag again (a part of an earlier run needs it), or a ``check``."""
    total = (_headers(refused).get('Content-Range') or '').rpartition('/')[2]
    total = int(total) if total.isdigit() else None
    tag = _headers(refused).get('ETag')
    if total is not None and known is not None and total != known:
        return False
    if part.size != (known if known is not None else total):
        return False
    if part.tag is not None and tag is not None and tag != part.tag:
        return False                                    # the file of the server changed
    if not part.proved:                                 # a part of an earlier run
        return tag is not None and tag == part.tag if part.resume == 'etag' else check is not None
    return True


class _OtherSize(OSError):
    """The server states another size of the whole file than the recorded one (``expected_bytes``)."""


def _refuse_other_size(part: _Part, expected_bytes, check, url: str) -> None:
    """Stop when the server states another total than ``expected_bytes`` and no ``check`` decides: no file is
    published. With a ``check``, the whole file of the server is transferred, so that the check gives its own error,
    and the size test after it names both sizes."""
    if check is None and None not in (expected_bytes, part.total) and part.total != expected_bytes:
        stated = part.total
        part.clear()
        raise _OtherSize(f'{url}: the server states {stated} bytes, but the recorded size is {expected_bytes} '
                         'bytes. Nothing is published; correct the recorded size or the address.')


_NO_LOCKS = {errno.ENOLCK, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}   # errors of flock: no locks here


@contextlib.contextmanager
def _one_writer(path: Path, name: str):
    """One writer for ``path`` at a time, across threads and processes: the kernel lock (``flock``) of the file
    ``<name>.lock`` beside it, held from the first look at the part file to the rename. Yields whether this caller
    waited for another one. The lock ends with its process, also a killed one, so a lock file that stays on the disk
    blocks nothing; the holder removes the file before it releases the lock (a caller that then holds a removed file
    tries again). A folder that cannot be locked (some network drives) gives a warning, and the download continues
    without the lock."""
    try:
        import fcntl
    except ImportError:                 # no flock on this system
        fcntl = None
    lock, waited = path.with_name(path.name + '.lock'), False
    while True:
        handle = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(handle).st_mode):
                raise OSError(errno.EEXIST, 'the lock is not a regular file', str(lock))
            try:
                if fcntl is None:
                    raise OSError(errno.ENOSYS, 'this system has no flock')
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if not waited:
                        try:
                            print(f'{name}: another download writes {path} now; this one waits for it', flush=True)
                        except (OSError, ValueError):       # a closed output; the wait goes on with the lock
                            pass
                    waited = True
                    fcntl.flock(handle, fcntl.LOCK_EX)
            except OSError as error:
                if error.errno not in _NO_LOCKS:            # any other error: the lock file stays
                    raise
                warnings.warn(f'{name}: the folder {path.parent} cannot be locked ({error}); the download continues '
                              f'without the lock, so two downloads of {path} at one time can mix their bytes',
                              stacklevel=4)
                lock.unlink(missing_ok=True)
                yield waited
                return
            try:
                held = os.fstat(handle).st_ino == os.stat(lock).st_ino
            except FileNotFoundError:
                held = False
            if held:                    # the file of the name, not one that its holder removed
                try:
                    yield waited
                finally:
                    lock.unlink(missing_ok=True)
                return
        finally:
            os.close(handle)


def _verified(path: Path, url: str, expected_bytes, check) -> Path:
    """The file that another caller published while this one waited: returned after this caller's tests."""
    if check is not None:
        check(path)
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        raise OSError(f'{url}: {path} has {path.stat().st_size} bytes, not the recorded {expected_bytes} bytes.')
    return path


def download(url: str, path: Path, *, name: str | None = None, expected_bytes: int | None = None,
             check=None, resume=False) -> Path:
    """Download ``url`` to ``path`` and return ``path``: the one file download of Brain-Score, for a plugin that
    fetches its data or weights.

    Arguments:
        url: the address of the file (HTTP or HTTPS).
        path: the final place of the file. Its folder is made when absent.
        name: the name of the file in the messages; default: the file name of ``path``.
        expected_bytes: the recorded size of the whole file.
        check: a function that gets the complete part file (a ``Path``) before the rename; it raises to refuse the
            file (for example a checksum that differs). The part file is then deleted.
        resume: what happens to a part file that an earlier run left: ``False`` deletes it; ``True`` continues it
            and needs a ``check``; ``'etag'`` continues it only after an answer of this run states again the strong
            ETag (not ``W/``) under which it was written (kept in ``<name>.part.etag``).

    Guarantees: without a ``check`` that passes, the file gets its final name only when all its bytes are of one
    version of the server's file and its whole size is proved. It is written as ``<name>.part`` beside ``path``. A
    cut download continues from its last byte (HTTP ``Range``, with ``If-Range`` when the server gave a strong ETag)
    when an ETag or a ``check`` can show the version; a 206 answer is appended only when it starts at the byte asked
    for and has the same ETag; a 206 that was not asked for is never written. The whole size is ``expected_bytes``,
    the total of a ``Content-Range``, or the ``Content-Length`` of a 200; when no total is known, an answer 416
    (``bytes */N``) proves the end. When the server states another total than ``expected_bytes``, no file is
    published: without a ``check`` the download stops at once; with one, the whole file of the server is transferred,
    the check gives its own error, then the size test. One writer for each ``path``: a lock (``<name>.lock``,
    removed at the end, and blocking nothing when its process is killed) is held from the first look at the part
    file to the rename; a second caller waits, says so one time, and returns the file that appeared while it waited
    after its own ``check`` and size test, with no request. A folder that cannot be locked gives a warning. A server that
    states neither a size nor an ETag gives a file that only a ``check`` can prove. An attempt that adds no byte is
    retried after a wait of 5 s, then 20 s. A state that the run cannot prove (a 206 of other bytes, another total, an
    unproved 416) starts the file again from byte 0, one time.

    Errors: ``ValueError`` for ``resume=True`` with no ``check``, before any request; ``urllib.error.HTTPError`` at
    once for HTTP 401, 403, 404 and 410 (a retry cannot change them); ``RuntimeError`` after 3 attempts in a row with
    no new byte (raised from the last error; the part file and its ETag stay for a later run) or after a second
    state that cannot be proved; ``OSError`` that names both sizes when the server states another total than
    ``expected_bytes``, and when the complete file has not the size of ``expected_bytes`` (or, without it, the size
    that the server states), and the part file is deleted; the error of ``check``, which runs
    before the test of ``expected_bytes``."""
    if resume not in (False, True, 'etag'):
        raise ValueError(f"resume is False, True or 'etag', not {resume!r}")
    if resume is True and check is None:
        raise ValueError('resume=True continues a part file of an earlier run, which only a check can prove: give '
                         "check, or use resume='etag'")
    path = Path(path)
    name = name or path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    with _one_writer(path, name) as waited:
        if waited and path.is_file():
            return _verified(path, url, expected_bytes, check)
        return _transfer(url, path, name, expected_bytes, check, resume)


def _transfer(url: str, path: Path, name: str, expected_bytes, check, resume) -> Path:
    """The download itself, under the lock of ``path``."""
    part = _Part(path.with_name(path.name + '.part'), path.with_name(path.name + '.part.etag'), resume)
    reached, idle, last, restarted = part.size, 0, None, False

    def start_again(reason: str, error=None) -> None:
        nonlocal restarted
        part.clear()
        if restarted:
            raise RuntimeError(f'download of {name} from {url}: {reason}, also after a new start from byte 0. '
                               'The part is removed; run the command again.') from error
        print(f'{name}: {reason}; the file starts again from byte 0', flush=True)
        restarted = True

    while True:
        start = part.size if _continues(part, check) else 0
        headers = {'Range': f'bytes={start}-', **({'If-Range': part.tag} if part.tag else {})} if start else {}
        error, finished = None, False
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as answer:
                status, tag = answer.status, _headers(answer).get('ETag')
                tag = tag if _strong(tag) else None
                if start and _appends(answer, status, start, part, tag):
                    known = part.total if part.total is not None else expected_bytes
                    print(f'{name}: the download ended at {start} of {known} bytes; it continues from byte {start}',
                          flush=True)
                    part.proved = part.proved or (tag is not None and tag == part.tag)
                    part.total = part.total or _stated_total(answer, status)
                    mode = 'ab'
                elif status == 206:             # a range not asked for, or one from another byte
                    start_again(f'the server sent a range from byte {_range_start(answer)}, '
                                + (f'not from byte {start}' if start else 'which was not asked for'))
                    mode = None
                else:                       # the whole file (a 200, or a server that ignores the range)
                    if start:
                        print(f'{name}: ' + ('the file of the server is not the same (ETag), so the file starts '
                                             'again from byte 0' if part.tag and tag != part.tag else
                                             'the server ignored the range, so the file starts again from byte 0'),
                              flush=True)
                    part.restart(tag, _stated_total(answer, status))
                    mode = 'wb'
                if mode:
                    _refuse_other_size(part, expected_bytes, check, url)
                    with part.file.open(mode) as handle:
                        shutil.copyfileobj(answer, handle, 1 << 22)
                    finished = status != 206          # ended with no error: a 200 that a check can prove
        except _OtherSize:
            raise
        except urllib.error.HTTPError as refused:
            if start and refused.code == 416:
                stated = (_headers(refused).get('Content-Range') or '').rpartition('/')[2]
                if stated.isdigit() and part.total is None:
                    part.total = int(stated)
                _refuse_other_size(part, expected_bytes, check, url)
                if _proves_end(refused, part, part.total if part.total is not None else expected_bytes, check):
                    part.proved = True
                    break
                start_again(f'the server answers 416 (nothing past byte {start}) and the part is not proved',
                            refused)
            elif refused.code in _FINAL_REFUSALS:        # a retry cannot change it
                raise
            else:
                error = refused
        except (OSError, http.client.HTTPException) as failed:
            error = failed
        last = error or last
        size = part.size
        idle = idle + 1 if size <= reached else 0       # progress: a size past the largest one reached so far
        reached = max(reached, size)
        total = part.total if part.total is not None else expected_bytes
        shown = part.proved or (check is not None and resume != 'etag')
        if shown and ((total is not None and size >= total) or (total is None and finished and check is not None)):
            break
        if idle == _IDLE_ATTEMPTS:
            raise RuntimeError(f'download of {name} from {url} into {path} stopped at {size} of {total} '
                               f'bytes: {_IDLE_ATTEMPTS} attempts in a row added no byte'
                               + (f' (last error: {last})' if last else '') + '. Run the command again.'
                               ) from last
        if idle:
            print(f'{name}: no new byte at {size} of {total} bytes; next attempt in {_RETRY_WAITS[idle - 1]} s',
                  flush=True)
            time.sleep(_RETRY_WAITS[idle - 1])
    return _published(part, path, url, expected_bytes, check)


def _published(part, path: Path, url: str, expected_bytes, check) -> Path:
    """The finished part, checked and renamed to ``path``; a part that fails a check is removed.

    The checks, in order: the size that the server states, the caller's ``check``, the recorded size."""
    try:
        size = part.size
        if part.total is not None and size != part.total:
            raise OSError(f'{url}: the download has {size} bytes, not the {part.total} bytes that the server '
                          'states. The download is removed; run the command again.')
        if check is not None:       # before the recorded size, so that a caller's check gives its own error
            check(part.file)
        if expected_bytes is not None and size != expected_bytes:
            raise OSError(f'{url}: the download has {size} bytes, not the recorded {expected_bytes} bytes'
                          + (f' (the server states {part.total} bytes)' if part.total not in (None, expected_bytes)
                             else '') + '. The download is removed; run the command again.')
    except BaseException:
        part.clear()
        raise
    part.file.rename(path)
    part.tag_file.unlink(missing_ok=True)
    return path

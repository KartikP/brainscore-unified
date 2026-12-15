"""Local pre-flight for the shipped multi-gigabyte model checkpoints.

No network requests or prompts. Like ``brainscore.data.local``, a missing asset
raises instructions naming the source, destination, and next step. Managed
CI/EC2 runs can opt out with ``BRAINSCORE_SKIP_MODEL_DOWNLOAD_CHECK=1``.

Each pre-flight also compares the stated checkpoint size with the memory of the
machine, also for a checkpoint that is cached (``_check_checkpoint_memory``).

``download`` fetches one file: it continues a cut download, retries, checks the
file and gives it its final name only when it is complete.
"""

import http.client
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request
import warnings

from brainscore import LoadError


__all__ = ['SKIP_ENV', 'ModelDownloadRequired', 'hf_preflight', 'file_preflight', 'download']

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
    from brainscore_core.memory import MemoryError as CheckpointMemoryError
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


def _stated_size(response, start: int) -> int | None:
    """The byte count of the whole file that the server states, or None."""
    headers = getattr(response, 'headers', None) or {}
    total = (headers.get('Content-Range') or '').rpartition('/')[2]
    if total.isdigit():
        return int(total)
    length = headers.get('Content-Length')
    if length and length.isdigit():
        return int(length) + (start if response.status == 206 else 0)
    return None


def _range_start(response) -> int | None:
    """The first byte of a 206 answer (``Content-Range: bytes <first>-<last>/<total>``), or None."""
    value = ((getattr(response, 'headers', None) or {}).get('Content-Range') or '').strip()
    first = value[len('bytes '):].partition('-')[0] if value.startswith('bytes ') else ''
    return int(first) if first.isdigit() else None


def _strong(tag) -> bool:
    return bool(tag) and not tag.startswith('W/')


def download(url: str, path: Path, *, name: str | None = None, expected_bytes: int | None = None,
             check=None, resume=False) -> Path:
    """Download ``url`` to ``path`` and return ``path``: the one file download of Brain-Score, for a plugin that
    fetches its data or weights.

    Arguments:
        url: the address of the file (HTTP or HTTPS).
        path: the final place of the file. Its folder is made when absent.
        name: the name of the file in the messages; default: the file name of ``path``.
        expected_bytes: the recorded size. Without it, the size that the server states (when it states one) is the
            size that the file must have.
        check: a function that gets the complete part file (a ``Path``) before the rename; it raises to refuse the
            file (for example a checksum that differs). The part file is then deleted.
        resume: what happens to a part file that an earlier run left: ``False`` deletes it, ``True`` continues it
            (give a ``check``), ``'etag'`` continues it only when the server states again the same strong ETag.

    Guarantees: the file is written as ``<name>.part`` beside ``path`` and gets its final name only when it is
    complete (the size and the ``check`` pass); a cut download continues from its last byte (HTTP Range), and a 206
    answer is appended only when it starts at the byte asked for; an attempt that adds no byte is retried after a
    wait of 5 s, then 20 s; a 416 answer ends the download only when the size of the part is proved, else the file
    starts again from byte 0 one time.

    Errors: ``urllib.error.HTTPError`` at once for HTTP 401, 403, 404 and 410 (a retry cannot change them);
    ``RuntimeError`` after 3 attempts in a row with no new byte (raised from the last error) or after a second
    unproved 416; ``OSError`` when the complete file has not the size of ``expected_bytes`` (or, without it, the
    size that the server states), and the part file is deleted; the error of ``check``, which runs before the test
    of ``expected_bytes``."""
    path = Path(path)
    name = name or path.name
    part, tag_file = path.with_name(path.name + '.part'), path.with_name(path.name + '.part.etag')
    path.parent.mkdir(parents=True, exist_ok=True)
    stored_tag = tag_file.read_text() if resume == 'etag' and tag_file.is_file() else None
    stored_tag = stored_tag if _strong(stored_tag) else None
    if not resume or (resume == 'etag' and stored_tag is None):
        part.unlink(missing_ok=True)
        tag_file.unlink(missing_ok=True)
    size = part.stat().st_size if part.is_file() else 0
    expected, reached, idle, complete, last = expected_bytes, size, 0, False, None
    run_tag, restarted = None, False        # the ETag under which this run wrote the part; a 416 restart was made
    while True:
        # A download that ended short is continued from its last byte: 206 appends, 200 (a server that ignores the
        # range, or whose file changed since the ETag) starts the file again, 416 leaves it to the check.
        start, error = size, None
        headers = {'Range': f'bytes={start}-'} if start else {}
        if start and _strong(stored_tag):
            headers['If-Range'] = stored_tag
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                tag = (getattr(response, 'headers', None) or {}).get('ETag')
                appends = (start > 0 and response.status == 206 and _range_start(response) == start
                           and (resume != 'etag' or tag == stored_tag))
                if expected_bytes is None:
                    expected = _stated_size(response, start if appends else 0) or expected
                if start:
                    print(f'{name}: the download ended at {start} of {expected} bytes; ' + (
                        f'it continues from byte {start}' if appends else
                        'the file of the server is not the same (ETag), so the file starts again from byte 0'
                        if resume == 'etag' and tag != stored_tag else
                        'the server sent other bytes than those asked for, so the file starts again from byte 0'
                        if response.status == 206 else
                        'the server ignored the range, so the file starts again from byte 0'), flush=True)
                if resume == 'etag':
                    stored_tag = run_tag = tag
                    if _strong(tag):
                        tag_file.write_text(tag)
                    else:
                        tag_file.unlink(missing_ok=True)
                if response.status == 206 and not appends:      # a part of another file: start again
                    part.unlink(missing_ok=True)
                else:
                    with part.open('ab' if appends else 'wb') as handle:
                        shutil.copyfileobj(response, handle, 1 << 22)
                    complete = expected is None
        except urllib.error.HTTPError as refused:
            if start and refused.code == 416:
                headers = getattr(refused, 'headers', None) or {}
                total = (headers.get('Content-Range') or '').rpartition('/')[2]
                total = int(total) if total.isdigit() else None
                written = run_tag is not None and headers.get('ETag') in (None, run_tag)
                if (expected_bytes is not None and start == expected_bytes) or (
                        total == start and (check is not None or written)):
                    expected = expected_bytes if expected_bytes is not None else total
                    break
                part.unlink(missing_ok=True)
                tag_file.unlink(missing_ok=True)
                if restarted:
                    raise RuntimeError(f'download of {name} from {url}: the server answers 416 (nothing past byte '
                                       f'{start}) and the size of the part is not proved, also after a new start '
                                       f'from byte 0. The part is removed; run the command again.') from refused
                print(f'{name}: the server answers 416 at byte {start}, and no size or ETag proves the part; the '
                      'file starts again from byte 0', flush=True)
                restarted, size, reached, stored_tag, run_tag = True, 0, 0, None, None
                continue
            if refused.code in _FINAL_REFUSALS:        # a retry cannot change it
                raise
            error = refused
        except (OSError, http.client.HTTPException) as failed:
            error = failed
        last = error or last
        size = part.stat().st_size if part.is_file() else 0
        idle = idle + 1 if size <= reached else 0       # progress: a size past the largest one reached so far
        reached = max(reached, size)
        if complete or (expected is not None and size >= expected):
            break
        if idle == _IDLE_ATTEMPTS:
            raise RuntimeError(f'download of {name} from {url} into {path} stopped at {size} of {expected} '
                               f'bytes: {_IDLE_ATTEMPTS} attempts in a row added no byte'
                               + (f' (last error: {last})' if last else '') + '. Run the command again.'
                               ) from last
        if idle:
            print(f'{name}: no new byte at {size} of {expected} bytes; next attempt in {_RETRY_WAITS[idle - 1]} s',
                  flush=True)
            time.sleep(_RETRY_WAITS[idle - 1])
    try:
        size = part.stat().st_size if part.is_file() else 0
        if expected_bytes is None and expected is not None and size != expected:
            raise OSError(f'{url}: the download has {size} bytes, not the {expected} bytes that the server states. '
                          f'The download is removed; run the command again.')
        if check is not None:       # first, so that a caller's check gives its own error for a wrong file
            check(part)
        if expected_bytes is not None and size != expected_bytes:
            raise OSError(f'{url}: the download has {size} bytes, not the recorded {expected_bytes} bytes. '
                          f'The download is removed; run the command again.')
    except BaseException:
        part.unlink(missing_ok=True)
        tag_file.unlink(missing_ok=True)
        raise
    part.rename(path)
    tag_file.unlink(missing_ok=True)
    return path

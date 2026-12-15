"""One file download: a cut download continues from its last byte, attempts that add no byte are retried with a
wait, the file is checked, and it gets its final name only when it is complete.

The file is written as ``<name>.part`` beside its final place. ``resume`` says what happens to a part file that an
earlier run left: ``False`` deletes it (no byte of an earlier run is trusted), ``True`` continues it (a checksum
decides at the end), ``'etag'`` continues it only when the server states the same ETag as when the part was written
(kept in ``<name>.part.etag``), else the file starts again.
"""
import http.client
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

RETRY_WAITS = (5, 20)        # seconds before the attempt after the first and the second attempt with no new byte
IDLE_ATTEMPTS = 3            # attempts in a row with no new byte that stop the download
FINAL_REFUSALS = {401, 403, 404, 410}       # HTTP refusals that are raised at once, with no retry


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


def download(url: str, path: Path, *, name: str | None = None, expected_bytes: int | None = None,
             check=None, resume=False) -> Path:
    """Download ``url`` to ``path`` and return ``path``.

    ``expected_bytes``: the recorded size; without it, the size that the server states (when it states one) is
    the size that the file must have. ``check(part)`` runs on the complete part file before it is renamed; it
    raises to refuse the file, and the part file is then deleted. ``name`` names the file in the messages."""
    path = Path(path)
    name = name or path.name
    part, tag_file = path.with_name(path.name + '.part'), path.with_name(path.name + '.part.etag')
    path.parent.mkdir(parents=True, exist_ok=True)
    stored_tag = tag_file.read_text() if resume == 'etag' and tag_file.is_file() else None
    if not resume or (resume == 'etag' and stored_tag is None):
        part.unlink(missing_ok=True)
        tag_file.unlink(missing_ok=True)
    size = part.stat().st_size if part.is_file() else 0
    expected, reached, idle, complete, last = expected_bytes, size, 0, False, None
    while True:
        # A download that ended short is continued from its last byte: 206 appends, 200 (a server that ignores the
        # range, or whose file changed since the ETag) starts the file again, 416 leaves it to the check.
        start, error = size, None
        headers = {'Range': f'bytes={start}-'} if start else {}
        if start and stored_tag:
            headers['If-Range'] = stored_tag
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                tag = (getattr(response, 'headers', None) or {}).get('ETag')
                appends = start > 0 and response.status == 206 and (resume != 'etag' or tag == stored_tag)
                if expected_bytes is None:
                    expected = _stated_size(response, start if appends else 0) or expected
                if start:
                    print(f'{name}: the download ended at {start} of {expected} bytes; ' + (
                        f'it continues from byte {start}' if appends else
                        'the file of the server is not the same (ETag), so the file starts again from byte 0'
                        if resume == 'etag' and tag != stored_tag else
                        'the server ignored the range, so the file starts again from byte 0'), flush=True)
                if resume == 'etag':
                    stored_tag = tag
                    if tag:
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
                break
            if refused.code in FINAL_REFUSALS:        # a retry cannot change it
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
        if idle == IDLE_ATTEMPTS:
            raise RuntimeError(f'download of {name} from {url} into {path} stopped at {size} of {expected} '
                               f'bytes: {IDLE_ATTEMPTS} attempts in a row added no byte'
                               + (f' (last error: {last})' if last else '') + '. Run the command again.'
                               ) from last
        if idle:
            print(f'{name}: no new byte at {size} of {expected} bytes; next attempt in {RETRY_WAITS[idle - 1]} s',
                  flush=True)
            time.sleep(RETRY_WAITS[idle - 1])
    try:
        if expected_bytes is None and expected is not None and size != expected:
            raise OSError(f'{url}: the download has {size} bytes, not the {expected} bytes that the server states. '
                          f'The download is removed; run the command again.')
        if check is not None:
            check(part)
    except BaseException:
        part.unlink(missing_ok=True)
        tag_file.unlink(missing_ok=True)
        raise
    part.rename(path)
    tag_file.unlink(missing_ok=True)
    return path

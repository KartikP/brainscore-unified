"""The one file download, ``brainscore.model_helpers.downloads.download``, against a local HTTP server: a cut download continues, a
file gets its name only when it is complete, and a part file of an earlier run continues only when allowed."""
import http.server
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

import time

from brainscore.model_helpers.downloads import download

CONTENT = bytes(range(256)) * 64


class _Server(http.server.ThreadingHTTPServer):
    """Serves ``content`` with ``etag`` at any path; honours ``Range`` and ``If-Range``. ``cuts``: for each request
    in order, the byte count after which the answer stops (None: the whole answer). Logs the headers of each
    request."""

    def __init__(self):
        super().__init__(('127.0.0.1', 0), _Handler)
        self.content, self.etag, self.cuts, self.requests, self.state_size = CONTENT, '"one"', [], [], True
        self.refuse = None
        self.totals_416 = []        # for each ranged request in order: answer 416 with ``bytes */<total>``
        self.shift = 0              # a 206 answer starts this many bytes after the byte asked for

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server_address[1]}/file.bin'


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        server.requests.append({key: self.headers.get(key) for key in ('Range', 'If-Range')})
        refuse = server.refuse.pop(0) if isinstance(server.refuse, list) and server.refuse else server.refuse
        if isinstance(refuse, int):
            self.send_response(refuse)
            self.end_headers()
            return
        content, start = server.content, 0
        ranged = self.headers.get('Range') and self.headers.get('If-Range') in (None, server.etag)
        if ranged:
            start = int(self.headers['Range'].removeprefix('bytes=').rstrip('-'))
            if server.totals_416 or start >= len(content):
                self.send_response(416)
                total = server.totals_416.pop(0) if server.totals_416 else len(content)
                self.send_header('Content-Range', f'bytes */{total}')
                self.end_headers()
                return
            start += server.shift
        body = content[start:]
        self.send_response(206 if ranged else 200)
        if server.state_size:
            self.send_header('Content-Length', str(len(body)))
            if ranged:
                self.send_header('Content-Range', f'bytes {start}-{len(content) - 1}/{len(content)}')
        if server.etag:
            self.send_header('ETag', server.etag)
        self.end_headers()
        cut = server.cuts.pop(0) if server.cuts else None
        self.wfile.write(body if cut is None else body[:cut])
        if cut is not None:
            self.close_connection = True


@pytest.fixture
def server():
    served = _Server()
    thread = threading.Thread(target=served.serve_forever, daemon=True)
    thread.start()
    yield served
    served.shutdown()
    served.server_close()


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    waited = []
    monkeypatch.setattr(time, 'sleep', waited.append)
    return waited


def test_a_cut_download_continues_from_its_last_byte_and_gets_its_name_when_complete(server, tmp_path, capsys):
    server.cuts = [5000]
    path = download(server.url, tmp_path / 'file.bin')
    assert path.read_bytes() == CONTENT and [r['Range'] for r in server.requests] == [None, 'bytes=5000-']
    assert 'it continues from byte 5000' in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ['file.bin']


def test_a_download_shorter_than_the_stated_size_is_not_given_its_name(server, tmp_path, no_wait):
    server.cuts = [5000] + [0] * 3
    with pytest.raises(RuntimeError, match='stopped at 5000 of 16384 bytes: 3 attempts in a row added no byte'):
        download(server.url, tmp_path / 'file.bin')
    assert not (tmp_path / 'file.bin').exists() and no_wait == [5, 20]


@pytest.mark.parametrize('code', [401, 403, 404, 410])
def test_a_refusal_that_a_retry_cannot_change_is_raised_at_once(code, server, tmp_path, no_wait):
    import urllib.error
    server.refuse = code
    with pytest.raises(urllib.error.HTTPError) as refused:
        download(server.url, tmp_path / 'file.bin')
    assert refused.value.code == code and len(server.requests) == 1 and no_wait == []


def test_the_stop_after_three_idle_attempts_is_raised_from_the_last_error(server, tmp_path):
    import urllib.error
    server.cuts, server.refuse = [5000], [None, 503, 503, 503]
    with pytest.raises(RuntimeError, match='last error: HTTP Error 503') as stopped:
        download(server.url, tmp_path / 'file.bin')
    assert isinstance(stopped.value.__cause__, urllib.error.HTTPError) and stopped.value.__cause__.code == 503


def test_a_refused_check_removes_the_download(server, tmp_path):
    def refuse(part):
        assert part.name == 'file.bin.part' and part.read_bytes() == CONTENT
        raise OSError('not the recorded checksum')
    with pytest.raises(OSError, match='not the recorded checksum'):
        download(server.url, tmp_path / 'file.bin', check=refuse)
    assert list(tmp_path.iterdir()) == []


def test_a_part_file_of_an_earlier_run_is_deleted_unless_resume_is_given(server, tmp_path):
    (tmp_path / 'file.bin.part').write_bytes(b'x' * 100)
    assert download(server.url, tmp_path / 'file.bin').read_bytes() == CONTENT
    assert server.requests[0]['Range'] is None


def test_resume_continues_the_part_file_of_an_earlier_run(server, tmp_path):
    (tmp_path / 'file.bin.part').write_bytes(CONTENT[:100])
    assert download(server.url, tmp_path / 'file.bin', resume=True, check=lambda part: None).read_bytes() == CONTENT
    assert server.requests == [{'Range': 'bytes=100-', 'If-Range': None}]


def test_with_the_same_etag_a_later_run_continues_the_part_file(server, tmp_path):
    server.cuts = [5000, 0, 0, 0]
    with pytest.raises(RuntimeError):
        download(server.url, tmp_path / 'file.bin', resume='etag')
    assert (tmp_path / 'file.bin.part.etag').read_text() == '"one"'
    server.requests.clear()
    assert download(server.url, tmp_path / 'file.bin', resume='etag').read_bytes() == CONTENT
    assert server.requests == [{'Range': 'bytes=5000-', 'If-Range': '"one"'}]
    assert sorted(p.name for p in tmp_path.iterdir()) == ['file.bin']


def test_with_another_etag_a_later_run_starts_the_file_again(server, tmp_path, capsys):
    server.cuts = [5000, 0, 0, 0]
    with pytest.raises(RuntimeError):
        download(server.url, tmp_path / 'file.bin', resume='etag')
    server.content, server.etag = CONTENT[::-1], '"two"'
    assert download(server.url, tmp_path / 'file.bin', resume='etag').read_bytes() == CONTENT[::-1]
    assert 'the file of the server is not the same (ETag)' in capsys.readouterr().out


def test_without_a_stored_etag_a_part_file_is_not_continued(server, tmp_path):
    (tmp_path / 'file.bin.part').write_bytes(b'x' * 100)
    assert download(server.url, tmp_path / 'file.bin', resume='etag').read_bytes() == CONTENT
    assert server.requests[0]['Range'] is None


def test_a_server_that_states_no_size_gives_the_file_after_an_answer_with_no_error(server, tmp_path):
    server.state_size = False
    assert download(server.url, tmp_path / 'file.bin').read_bytes() == CONTENT


def test_the_vjepa_v1_checkpoint_uses_the_download_with_the_etag(server, tmp_path, monkeypatch):
    from brainscore.model_helpers.downloads import SKIP_ENV
    from brainscore.models.vjepa_v1 import model
    monkeypatch.setenv(SKIP_ENV, '1')
    server.cuts = [5000, 0, 0, 0]
    with pytest.raises(RuntimeError):
        model._download_checkpoint(server.url, tmp_path / 'vitl16.pth.tar')
    assert not (tmp_path / 'vitl16.pth.tar').exists()
    assert model._download_checkpoint(server.url, tmp_path / 'vitl16.pth.tar').read_bytes() == CONTENT
    assert server.requests[-1] == {'Range': 'bytes=5000-', 'If-Range': '"one"'}


def test_a_brain_map_file_that_cannot_be_read_names_the_command_that_removes_it(server, tmp_path):
    from brainscore.visualization.brain_map import fetch_schaefer_fsaverage_annot
    for hemi in ('lh', 'rh'):
        (tmp_path / f'{hemi}.Schaefer2018_1000Parcels_7Networks_order.annot').write_bytes(b'cut')
    with pytest.raises(OSError, match=r'It may be a cut download: delete it \(rm ".*lh\.Schaefer2018'):
        fetch_schaefer_fsaverage_annot(cache_dir=str(tmp_path))


def test_a_416_with_a_size_that_proves_nothing_starts_the_file_again(server, tmp_path):
    (tmp_path / 'x.part').write_bytes(b'old')
    (tmp_path / 'x.part.etag').write_text('"one"')
    server.totals_416 = [2]
    assert download(server.url, tmp_path / 'x', resume='etag').read_bytes() == CONTENT
    assert [request['Range'] for request in server.requests] == ['bytes=3-', None]


def test_a_second_416_that_proves_nothing_is_raised(server, tmp_path):
    (tmp_path / 'x.part').write_bytes(b'old')
    (tmp_path / 'x.part.etag').write_text('"one"')
    server.totals_416, server.cuts = [2, 2], [5000]
    with pytest.raises(RuntimeError, match='416'):
        download(server.url, tmp_path / 'x', resume='etag')
    assert not (tmp_path / 'x').exists() and not (tmp_path / 'x.part').exists()


def test_a_416_ends_the_download_when_a_check_proves_the_part(server, tmp_path):
    (tmp_path / 'x.part').write_bytes(CONTENT)
    checked = []
    assert download(server.url, tmp_path / 'x', resume=True,
                    check=lambda part: checked.append(part.stat().st_size)).read_bytes() == CONTENT
    assert [request['Range'] for request in server.requests] == [f'bytes={len(CONTENT)}-']
    assert checked == [len(CONTENT)]


def test_resume_true_without_a_check_is_refused_before_any_request(server, tmp_path):
    (tmp_path / 'x.part').write_bytes(CONTENT)
    with pytest.raises(ValueError, match='only a check can prove'):
        download(server.url, tmp_path / 'x', resume=True, expected_bytes=len(CONTENT))
    assert server.requests == [] and (tmp_path / 'x.part').exists()


def test_a_206_that_starts_at_another_byte_is_not_appended(server, tmp_path, no_wait):
    (tmp_path / 'x.part').write_bytes(CONTENT[:100])
    server.shift = 10
    assert download(server.url, tmp_path / 'x', resume=True, check=lambda part: None).read_bytes() == CONTENT
    assert [request['Range'] for request in server.requests] == ['bytes=100-', None]
    assert no_wait == [5]                       # counted as an attempt with no new byte


def test_a_weak_etag_never_continues_a_part_of_an_earlier_run(server, tmp_path):
    server.etag, server.cuts = 'W/"one"', [5000, 0, 0, 0]
    with pytest.raises(RuntimeError):
        download(server.url, tmp_path / 'x', resume='etag')
    assert not (tmp_path / 'x.part.etag').exists()
    (tmp_path / 'x.part.etag').write_text('W/"one"')
    server.requests.clear()
    assert download(server.url, tmp_path / 'x', resume='etag').read_bytes() == CONTENT
    assert server.requests[0] == {'Range': None, 'If-Range': None}


@pytest.mark.parametrize('resume', [False, 'etag'])
def test_a_file_larger_than_the_recorded_size_is_refused_without_a_check(resume, server, tmp_path):
    if resume:                                  # the 416 path: a part of the whole file, larger than recorded
        (tmp_path / 'x.part').write_bytes(CONTENT)
        (tmp_path / 'x.part.etag').write_text('"one"')
    with pytest.raises(OSError, match=f'states {len(CONTENT)} bytes, but the recorded size is {len(CONTENT) - 1}'):
        download(server.url, tmp_path / 'x', expected_bytes=len(CONTENT) - 1, resume=resume)
    assert sorted(p.name for p in tmp_path.iterdir()) == []


# --- the table: every mode, old part, answer sequence, ETag kind and recorded size ---------------------------------
# A scripted server: each request gets the next answer of ``script``; an empty script answers 503. Version A is the
# file at the start, version B the file after a change (same size, other bytes).
A, B = CONTENT, CONTENT[::-1]


class _Scripted(http.server.ThreadingHTTPServer):
    def __init__(self):
        super().__init__(('127.0.0.1', 0), _ScriptedHandler)
        self.reset([], 'same')

    def reset(self, script, etags):
        self.script, self.etags, self.version, self.requests = list(script), etags, 'A', []

    def tag(self):
        return {'same': f'"{self.version.lower()}"', 'other': f'"x{self.version.lower()}"',
                'weak': f'W/"{self.version.lower()}"', 'none': None}[self.etags]

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server_address[1]}/x'


class _ScriptedHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        server.requests.append({key: self.headers.get(key) for key in ('Range', 'If-Range')})
        while server.script and server.script[0][0] == 'change':
            server.script.pop(0)
            server.version = 'B'
        kind, *options = server.script.pop(0) if server.script else ('503',)
        options = options[0] if options else {}
        content = A if server.version == 'A' else B
        start = int(self.headers['Range'].removeprefix('bytes=').rstrip('-')) if self.headers.get('Range') else 0
        if kind in ('503', '416'):
            self.send_response(int(kind))
            if kind == '416' and options.get('total') != 'none':
                total = len(content) if options.get('total') == 'equal' else len(content) + 7
                self.send_header('Content-Range', f'bytes */{total}')
            if kind == '416' and server.tag():
                self.send_header('ETag', server.tag())
            self.end_headers()
            return
        first = start + options.get('shift', 0) if kind == '206' else 0
        body = content[first:]
        self.send_response(int(kind))
        self.send_header('Content-Length', str(len(body)))
        if kind == '206':
            total = len(content) if options.get('total', True) else '*'
            self.send_header('Content-Range', f'bytes {first}-{len(content) - 1}/{total}')
        if server.tag():
            self.send_header('ETag', server.tag())
        self.end_headers()
        cut = options.get('cut')
        self.wfile.write(body if cut is None else body[:cut])
        if cut is not None:
            self.close_connection = True


@pytest.fixture(scope='module')
def scripted():
    served = _Scripted()
    thread = threading.Thread(target=served.serve_forever, daemon=True)
    thread.start()
    yield served
    served.shutdown()
    served.server_close()


MODES = {'no resume': False, 'resume with check': True, 'etag': 'etag'}
OLD_PARTS = {'none': None, 'valid': (A[:100], '"a"'), 'other version': (B[:100], '"b"'), 'complete': (A, '"a"')}
SEQUENCES = {
    '200 full': [('200',)],
    '200 cut then 206': [('200', {'cut': 5000}), ('206',)],
    '206 with total': [('206',)],
    '206 without total, then 416': [('206', {'total': False}), ('416', {'total': 'equal'})],
    '200 cut, then 206 without total': [('200', {'cut': 3}), ('206', {'total': False, 'cut': 3})],
    '206 shifted': [('206', {'shift': 10}), ('200',)],
    '416 equal total': [('416', {'total': 'equal'}), ('200',)],
    '416 other total': [('416', {'total': 'other'}), ('200',)],
    '416 no total': [('416', {'total': 'none'}), ('200',)],
    '503': [('503',), ('503',), ('503',)],
    'first 206 with an offset, repeated': [('206', {'shift': 10})] * 3,
    'first 206 with an offset, then 206': [('206', {'shift': 3}), ('206',)],
    '200 cut one byte short': [('200', {'cut': len(CONTENT) - 1})],
    '200 cut, file change, 200': [('200', {'cut': 5000}), ('change',), ('200',)],
    '200 cut, file change, 206': [('200', {'cut': 5000}), ('change',), ('206',)],
}
ETAGS = ('same', 'other', 'weak', 'none')
SIZES = (None, len(A), len(A) - 1, len(A) + 5)          # none, the right one, a smaller and a larger wrong one
MAX_REQUESTS = 8


def _whole_version(part):
    if part.read_bytes() not in (A, B):
        raise OSError('the check refuses a file that is no whole version')


def _run(tmp, mode, old, sequence, etags, expected, server):
    for leftover in tmp.iterdir():
        leftover.unlink()
    if old is not None:
        (tmp / 'x.part').write_bytes(old[0])
        (tmp / 'x.part.etag').write_text(old[1])
    server.reset(sequence, etags)
    try:
        path = download(server.url, tmp / 'x', resume=mode, expected_bytes=expected,
                        check=_whole_version if mode is True else None)
    except (RuntimeError, OSError) as error:
        return None, error
    return path.read_bytes(), None


def test_the_table_of_modes_parts_answers_etags_and_sizes(scripted, tmp_path, capsys):
    """Invariant: a call returns a file with the exact bytes of one version, or raises and no final file exists; it
    sends at most MAX_REQUESTS requests; a run in which the server only fails publishes nothing without a check."""
    problems = []
    for mode_name, mode in MODES.items():
        for part_name, old in OLD_PARTS.items():
            for sequence_name, sequence in SEQUENCES.items():
                for etags in ETAGS:
                    for expected in SIZES:
                        case = f'{mode_name} | part {part_name} | {sequence_name} | ETag {etags} | size {expected}'
                        result, error = _run(tmp_path, mode, old, sequence, etags, expected, scripted)
                        final = (tmp_path / 'x').exists()
                        if result is not None and result not in (A, B):
                            problems.append(f'{case}: published {len(result)} bytes of no one version')
                        if result is None and final:
                            problems.append(f'{case}: raised {error!r} and left a final file')
                        if len(scripted.requests) > MAX_REQUESTS:
                            problems.append(f'{case}: {len(scripted.requests)} requests')
                        if expected not in (None, len(A)) and result is not None:
                            problems.append(f'{case}: published although the recorded size is wrong')
                        if sequence_name == '503' and mode is not True and result is not None:
                            problems.append(f'{case}: published with no answer of the server')
    capsys.readouterr()
    assert not problems, f'{len(problems)} cases break the rule:\n' + '\n'.join(problems[:40])


# The cases of the reviews, by name: (mode, old part, script, ETag kind, expected_bytes) -> the outcome
REVIEW_CASES = {
    'review 2, finding 1: a 503 never publishes an old part of size expected_bytes':
        ('etag', (b'abc', '"a"'), [('503',)] * 3, 'same', 3, 'raises, part kept'),
    'review 2, finding 1: a 416 with another ETag starts again from zero':
        ('etag', (A[:100], '"x"'), [('416', {'total': 'equal'}), ('200',)], 'same', None, 'A'),
    'review 2, finding 2: a range length is not the total':
        ('etag', None, [('200', {'cut': 3}), ('206', {'total': False, 'cut': 3})], 'same', None, 'raises'),
    'review 3, finding 1: a recorded size that the server contradicts publishes nothing':
        ('etag', None, [('200', {'cut': 3})], 'same', 3, 'raises'),
    'review 3, finding 1: the same with a check, which gets the whole file first':
        (True, None, [('200',)], 'same', 3, 'raises'),
    'review 3, finding 2: a first 206 that nobody asked for is never written':
        ('etag', None, [('206', {'shift': 3}), ('206',)], 'same', None, 'raises'),
    'review 1, finding 5: a 416 that proves nothing starts again':
        ('etag', (b'old', '"a"'), [('416', {'total': 'other'}), ('200',)], 'same', None, 'A'),
    'review 1, finding 5: a shifted 206 is not appended':
        (True, (A[:100], '"a"'), [('206', {'shift': 10}), ('200',)], 'none', None, 'A'),
}


@pytest.mark.parametrize('case', REVIEW_CASES)
def test_the_cases_of_the_reviews(case, scripted, tmp_path, capsys):
    mode, old, script, etags, expected, outcome = REVIEW_CASES[case]
    result, error = _run(tmp_path, mode, old, script, etags, expected, scripted)
    if case.startswith('review 3, finding 1'):
        assert f'the recorded size is 3' in str(error) or 'not the recorded 3 bytes' in str(error), error
        assert f'{len(A)} bytes' in str(error), error
    if outcome.startswith('raises'):
        assert result is None and not (tmp_path / 'x').exists(), case
        if outcome == 'raises, part kept':
            assert (tmp_path / 'x.part').read_bytes() == old[0] and (tmp_path / 'x.part.etag').exists()
    else:
        assert result == A, (case, error)


# --- one writer for each target (review 3, finding 3) ---------------------------------------------------------------
WRITER = """
import fcntl, os, pathlib, sys, time
from brainscore.model_helpers.downloads import download
url, target, mode = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
flock = fcntl.flock
def signalled_flock(handle, operation):     # the test sees when this process waits at the lock
    if operation == fcntl.LOCK_EX:
        (target.parent / ('at-lock-' + str(os.getpid()))).touch()
    return flock(handle, operation)
fcntl.flock = signalled_flock
def check(part):
    if part.stat().st_size != {size}:
        raise OSError('the check refuses the file')
    if mode != 'plain':                     # the pause after the check, as in the review
        (target.parent / 'checked').touch()
        while mode == 'hang' or not (target.parent / 'go').exists():
            time.sleep(0.02)
download(url, target, expected_bytes={size}, check=check)
if mode == 'closed':                        # its output pipe is closed: the result goes to a file
    (target.parent / 'closed-done').write_text('published')
    os._exit(0)
print('published', flush=True)
""".format(size=len(A))


def _writer(tmp, server, mode):
    script = tmp.parent / f'{tmp.name}-writer.py'
    script.write_text(WRITER)
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), os.environ.get('PYTHONPATH', '')])}
    return subprocess.Popen([sys.executable, str(script), server.url, str(tmp / 'x'), mode], env=environment,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _until(condition, seconds=60):
    pause = threading.Event()
    for _ in range(int(seconds / 0.02)):
        if condition():
            return
        pause.wait(0.02)
    raise AssertionError('the condition did not come')


def _at_lock(tmp, process, scripted):
    """Until the process waits at the lock, or ends, or makes a second request (then the assertions fail)."""
    _until(lambda: (tmp / f'at-lock-{process.pid}').exists() or process.poll() is not None
           or len(scripted.requests) > 1)


def _check_with_pause(checked, go):
    def check(part):
        _whole_version(part)
        checked.set()
        go.wait(30)
    return check


def test_two_threads_for_one_target_give_one_writer(scripted, tmp_path, capsys, monkeypatch):
    """The review: the first writer pauses after its check; the second gets a 200 that is cut. With one writer, the
    second waits, then returns the file of the first after its own tests, with no request."""
    scripted.reset([('200',), ('200', {'cut': 3})], 'same')
    checked, go, results = threading.Event(), threading.Event(), {}

    def first():
        results['first'] = download(scripted.url, tmp_path / 'x', expected_bytes=len(A),
                                    check=_check_with_pause(checked, go))

    def second():
        results['second'] = download(scripted.url, tmp_path / 'x', expected_bytes=len(A), check=_whole_version)
    import fcntl
    flock, waiting = fcntl.flock, threading.Event()

    def signalled_flock(handle, operation):
        if operation == fcntl.LOCK_EX:
            waiting.set()
        return flock(handle, operation)
    monkeypatch.setattr(fcntl, 'flock', signalled_flock)
    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    threads[0].start()
    assert checked.wait(30)
    threads[1].start()
    _until(lambda: waiting.is_set() or not threads[1].is_alive() or len(scripted.requests) > 1)
    go.set()
    for thread in threads:
        thread.join(30)
    assert results == {'first': tmp_path / 'x', 'second': tmp_path / 'x'}
    assert (tmp_path / 'x').read_bytes() == A and len(scripted.requests) == 1
    assert capsys.readouterr().out.count('this one waits for it') == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ['x']


def test_two_processes_for_one_target_give_one_writer(scripted, tmp_path):
    scripted.reset([('200',), ('200', {'cut': 3})], 'same')
    first = _writer(tmp_path, scripted, 'pause')
    _until(lambda: (tmp_path / 'checked').exists())
    second = _writer(tmp_path, scripted, 'plain')
    _at_lock(tmp_path, second, scripted)
    assert second.poll() is None and len(scripted.requests) == 1        # it waits, with no request
    (tmp_path / 'go').touch()
    outputs = [process.communicate(timeout=60)[0] for process in (first, second)]
    assert [process.returncode for process in (first, second)] == [0, 0], outputs
    assert outputs[1].count('this one waits for it') == 1 and 'published' in outputs[1]
    assert (tmp_path / 'x').read_bytes() == A and len(scripted.requests) == 1


def test_a_waiter_whose_output_is_closed_keeps_waiting_and_leaves_the_lock(scripted, tmp_path):
    """Review 4: the wait message of the second caller fails (closed pipe); it must not remove the lock of the first
    writer nor touch the part, and both get the file of one request."""
    scripted.reset([('200',), ('200', {'cut': 3})], 'same')
    first = _writer(tmp_path, scripted, 'pause')
    _until(lambda: (tmp_path / 'checked').exists())
    lock = (tmp_path / 'x.lock').stat().st_ino
    second = _writer(tmp_path, scripted, 'closed')
    second.stdout.close()                   # the reader of its output goes away
    _at_lock(tmp_path, second, scripted)    # after its message
    assert second.poll() is None and len(scripted.requests) == 1
    assert (tmp_path / 'x.lock').stat().st_ino == lock and (tmp_path / 'x.part').read_bytes() == A
    (tmp_path / 'go').touch()
    assert first.communicate(timeout=60)[0].strip().endswith('published') and second.wait(timeout=60) == 0
    assert (tmp_path / 'closed-done').read_text() == 'published'
    assert (tmp_path / 'x').read_bytes() == A and len(scripted.requests) == 1


def test_an_flock_error_that_is_not_a_missing_lock_is_raised_and_keeps_the_lock_file(scripted, tmp_path,
                                                                                     monkeypatch):
    import errno
    import fcntl

    def failed(handle, operation):
        raise OSError(errno.EIO, 'input/output error')
    monkeypatch.setattr(fcntl, 'flock', failed)
    (tmp_path / 'x.lock').write_bytes(b'')    # the lock file of another writer
    scripted.reset([('200',)], 'same')
    with pytest.raises(OSError, match='input/output error'):
        download(scripted.url, tmp_path / 'x', expected_bytes=len(A))
    assert (tmp_path / 'x.lock').exists() and not (tmp_path / 'x').exists() and scripted.requests == []


def test_a_writer_killed_while_it_holds_the_lock_blocks_no_later_run(scripted, tmp_path):
    scripted.reset([('200',)], 'same')
    holder = _writer(tmp_path, scripted, 'hang')
    _until(lambda: (tmp_path / 'checked').exists())
    holder.kill()
    holder.communicate(timeout=60)
    assert (tmp_path / 'x.lock').exists() and not (tmp_path / 'x').exists()   # the lock file stays on the disk
    scripted.reset([('200',)], 'same')
    assert download(scripted.url, tmp_path / 'x', expected_bytes=len(A)).read_bytes() == A
    assert not (tmp_path / 'x.lock').exists()


def test_a_folder_that_cannot_be_locked_gives_a_warning_and_the_download(scripted, tmp_path, monkeypatch):
    import errno
    import fcntl

    def refused(handle, operation):
        raise OSError(errno.ENOLCK, 'no locks available')
    monkeypatch.setattr(fcntl, 'flock', refused)
    scripted.reset([('200',)], 'same')
    with pytest.warns(UserWarning, match='cannot be locked .* can mix their bytes'):
        assert download(scripted.url, tmp_path / 'x', expected_bytes=len(A)).read_bytes() == A
    assert sorted(p.name for p in tmp_path.iterdir()) == ['x']

"""The one file download, ``brainscore.model_helpers.downloads.download``, against a local HTTP server: a cut download continues, a
file gets its name only when it is complete, and a part file of an earlier run continues only when allowed."""
import http.server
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
    assert download(server.url, tmp_path / 'file.bin', resume=True).read_bytes() == CONTENT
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


@pytest.mark.parametrize('proof', ['expected_bytes', 'check'])
def test_a_416_ends_the_download_when_the_size_of_the_part_is_proved(proof, server, tmp_path):
    (tmp_path / 'x.part').write_bytes(CONTENT)
    checked = []
    arguments = ({'expected_bytes': len(CONTENT)} if proof == 'expected_bytes'
                 else {'check': lambda part: checked.append(part.stat().st_size)})
    assert download(server.url, tmp_path / 'x', resume=True, **arguments).read_bytes() == CONTENT
    assert [request['Range'] for request in server.requests] == [f'bytes={len(CONTENT)}-']
    assert checked == ([] if proof == 'expected_bytes' else [len(CONTENT)])


def test_a_416_with_no_proof_of_the_part_starts_the_file_again(server, tmp_path):
    (tmp_path / 'x.part').write_bytes(CONTENT)
    assert download(server.url, tmp_path / 'x', resume=True).read_bytes() == CONTENT
    assert [request['Range'] for request in server.requests] == [f'bytes={len(CONTENT)}-', None]


def test_a_206_that_starts_at_another_byte_is_not_appended(server, tmp_path, no_wait):
    (tmp_path / 'x.part').write_bytes(CONTENT[:100])
    server.shift = 10
    assert download(server.url, tmp_path / 'x', resume=True).read_bytes() == CONTENT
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


@pytest.mark.parametrize('resume', [False, True])
def test_a_file_larger_than_the_recorded_size_is_refused_without_a_check(resume, server, tmp_path):
    if resume:                                  # the 416 path: a part of the full file, one byte short of it
        (tmp_path / 'x.part').write_bytes(CONTENT)
    with pytest.raises(OSError, match=f'has {len(CONTENT)} bytes, not the recorded {len(CONTENT) - 1} bytes'):
        download(server.url, tmp_path / 'x', expected_bytes=len(CONTENT) - 1, resume=resume)
    assert sorted(p.name for p in tmp_path.iterdir()) == []

"""The Algonauts 2027 interval media on tiny synthetic timelines, with a fake codec: no real data and no model."""
import hashlib
import math
import pickle
import wave
from decimal import Decimal
from fractions import Fraction as F

import numpy as np
import pandas as pd
import pytest

from brainscore.benchmarks.algonauts2027 import media
from brainscore.benchmarks.algonauts2027.media import (
    center, cut_frames, cut_sound, prepare, role_table, source_path)
from brainscore.benchmarks.algonauts2027 import scoring
from brainscore.data.algonauts2027.data_packaging.package import GAMES, INTERVAL_COLUMNS, align_run
from tests.test_benchmarks.test_algonauts2027_scoring import make_scans

GAME, PERSON, ROLE = 'shinobi', 'sub-01', 'validation'     # validation ses-003 and ses-012, test ses-004
RATE = 100                                                 # sound samples per second of the fake sources


def _stem(session, run, rep, game=GAME, person=PERSON):
    return f'{person}_{session}_task-{game}_run-{run:02d}_level-1_rep-{rep:03d}_recording'


# (session, run, [(onset, duration)]) of the plays; fractional onsets give fractional interval starts
PLAYS = [('ses-003', 1, [('2.1', '5.5'), ('9.3', '3.2')]), ('ses-012', 2, [('0.75', '4.6')]),
         ('ses-004', 1, [('1.0', '3.1')])]


def write_package(folder, plays=PLAYS, game=GAME, person=PERSON):
    rows = []
    for session, run, times in plays:
        repetitions = [dict(trial=trial, stim_file=f'{_stem(session, run, trial, game, person)}.mp4', events=[],
                            onset=Decimal(onset), duration=Decimal(duration))
                       for trial, (onset, duration) in enumerate(times)]
        rows += align_run(repetitions, 40, person, session, run, GAMES[game])[0]
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=INTERVAL_COLUMNS).to_csv(folder / 'intervals.csv', index=False)
    return pd.DataFrame(rows)


def write_sources(root, intervals, game=GAME, person=PERSON):
    for video, session, duration in intervals[['video', 'session', 'duration']].drop_duplicates('video').itertuples(
            index=False):
        path = source_path(root, game, person, session, video)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(duration))      # the fake codec reads the play duration


class FakeCodec:
    """A source of ``duration`` s: frames every ``1 / fps`` s from ``frame_start`` (a frame is its own index), and
    sound from ``sound_start`` in chunks of 7 samples (a sample is its own index)."""

    def __init__(self, fps=F(30000, 1001), frame_start=F(0), sound_start=F(1, 1000), short=None):
        self.fps, self.frame_start, self.sound_start, self.short = fps, frame_start, sound_start, short
        self.decoded = []

    def _duration(self, path):
        duration = F(path.read_text())
        return duration - 2 if self.short and self.short in path.name else duration

    def frames(self, path):
        self.decoded.append(('frames', path.name))
        n = int((self._duration(path) - self.frame_start) * self.fps) + 1
        return 1 / self.fps, ((self.frame_start + k / self.fps, np.full((2, 3, 3), k % 256, np.uint8)) for k in
                              range(n))

    def sound(self, path):
        self.decoded.append(('sound', path.name))
        n = int((self._duration(path) - self.sound_start) * RATE)
        return RATE, ((self.sound_start + F(k, RATE), np.arange(k, min(k + 7, n), dtype=np.int16))
                      for k in range(0, n, 7))

    def write_clip(self, path, images, fps):
        path.write_bytes(pickle.dumps(([int(image[0, 0, 0]) for image in images], fps)))

    def write_image(self, path, image):
        path.write_bytes(pickle.dumps(int(image[0, 0, 0])))


class NoCodec:
    def __getattr__(self, name):
        raise AssertionError('the codec must not be used')


def windows(*starts, width=F('1.49')):
    return [(F(start), F(start) + width) for start in starts]


def test_frames_half_open_fractional_non_60():
    period = F(1001, 30000)
    times = [k * period for k in range(200)]
    cuts = windows('0.88', '2.37', '3.86')
    found = list(cut_frames(((t, k) for k, t in enumerate(times)), cuts, period))
    assert [index for index, *_ in found] == [0, 1, 2]
    for (index, got, images), (start, stop) in zip(found, cuts):
        assert got == [t for t in times if start <= t < stop] and images == [times.index(t) for t in got]


def test_frames_coincident_boundary_goes_to_the_later_interval():
    times = [F(k, 100) for k in range(400)]
    found = list(cut_frames(((t, t) for t in times), windows('0.5', '1.99'), F(1, 100)))
    assert found[0][1][-1] == F('1.98') and found[1][1][0] == F('1.99') and found[0][1][0] == F('0.5')
    assert F('3.48') not in found[1][1] and found[1][1][-1] == F('3.47')


@pytest.mark.parametrize('times, message', [
    ([0, F(1, 10), F(2, 10), F(1, 10), F(3, 10)], 'repeat or reset'),
    ([0, F(1, 10), F(1, 10), F(2, 10)], 'repeat or reset'),
    ([F(k, 10) for k in range(5)] + [F(k, 10) for k in range(8, 40)], 'missing frames'),
    ([F(k, 10) for k in range(20)], 'do not cover'),
    ([F(k, 10) for k in range(3, 40)], 'do not cover')])
def test_frames_refuse_reset_gaps_and_short_videos(times, message):
    with pytest.raises(ValueError, match=message):
        list(cut_frames(((t, None) for t in times), windows('0.1', '1.59'), F(1, 10)))


def test_sound_exact_samples_and_chunk_boundaries():
    base, cuts = F(1, 1000), windows('0.88', '2.37')
    chunks = []
    for k in range(0, 500, 13):
        chunks.append((base + F(k, RATE), np.arange(k, min(k + 13, 500), dtype=np.int16)))
    found = list(cut_sound(iter(chunks), RATE, cuts))
    for (index, samples), (start, stop) in zip(found, cuts):
        assert list(samples) == [k for k in range(500) if start <= base + F(k, RATE) < stop]
    assert len(found[0][1]) == 149 and found[0][1][-1] + 1 == found[1][1][0]


def test_sound_sample_on_the_boundary_belongs_to_the_later_interval():
    found = list(cut_sound(iter([(F(0), np.arange(400, dtype=np.int16))]), RATE, windows('0.5', '1.99')))
    assert found[0][1][0] == 50 and found[0][1][-1] == 198 and found[1][1][0] == 199


@pytest.mark.parametrize('chunks, message', [
    ([(F(0), np.zeros(50)), (F(60, RATE), np.zeros(400))], 'missing or repeated'),
    ([(F(0), np.zeros(50)), (F(40, RATE), np.zeros(400))], 'missing or repeated'),
    ([(F(0), np.zeros(200))], 'incomplete sound'),
    ([(F(1), np.zeros(400))], 'starts at')])
def test_sound_refuses_gaps_overlaps_and_short_sound(chunks, message):
    with pytest.raises(ValueError, match=message):
        list(cut_sound(iter(chunks), RATE, windows('0.5', '1.99')))


def test_center_is_the_frame_nearest_the_middle_earlier_on_a_tie():
    assert center([F(0), F(1), F(2), F(3)], (F(0), F(3))) == 1
    assert center([F(0), F(1, 2), F(2)], (F(0), F(2))) == 1
    assert center([F(1, 2), F(3, 2)], (F(0), F(2))) == 0


def test_role_table_recovers_and_checks_the_offsets(tmp_path):
    packaged = write_package(tmp_path)
    table = role_table(tmp_path, GAME, PERSON, ROLE)
    assert set(table['session']) == {'ses-003', 'ses-012'}
    first = table.iloc[0]
    assert (first['scan'], first['start'], first['stop']) == (2, '0.88', '2.37')
    by_id = packaged.set_index('stimulus_id')
    for row in table.itertuples():
        assert abs(Decimal(row.start) - Decimal(str(by_id.loc[row.stimulus_id, 'offset']))) < Decimal('1e-9')
    packaged.loc[0, 'offset'] += 0.01
    packaged.to_csv(tmp_path / 'intervals.csv', index=False)
    with pytest.raises(ValueError, match='is not scan'):
        role_table(tmp_path, GAME, PERSON, ROLE)
    pd.concat([packaged, packaged.iloc[:1]]).to_csv(tmp_path / 'intervals.csv', index=False)
    with pytest.raises(ValueError, match='duplicate stimulus_id'):
        role_table(tmp_path, GAME, PERSON, ROLE)
    for role in ('all', None):
        with pytest.raises(ValueError, match='role'):
            role_table(tmp_path, GAME, PERSON, role)


def test_unsafe_names_are_refused(tmp_path):
    with pytest.raises(ValueError, match='unsafe'):
        source_path(tmp_path, GAME, PERSON, 'ses-003', '../../x')
    with pytest.raises(ValueError, match='unsafe'):
        source_path(tmp_path, GAME, '../sub-01', 'ses-003', 'x')


@pytest.fixture
def made(tmp_path):
    package, source = tmp_path / 'package', tmp_path / 'source'
    intervals = write_package(package)
    write_sources(source, intervals)
    codec = FakeCodec()
    return package, source, codec, prepare(source, package, GAME, PERSON, ROLE, codec)


def test_prepare_writes_the_intervals_of_one_role(made):
    package, source, codec, table = made
    expected = role_table(package, GAME, PERSON, ROLE)
    assert list(table.columns) == ['stimulus_id', 'video_path', 'image_path', 'audio_path']
    assert list(table['stimulus_id']) == list(expected['stimulus_id'])
    assert not any('ses-004' in path for path in table['video_path'])
    assert sorted(codec.decoded) == sorted({(kind, path) for kind in ('frames', 'sound') for path in [
        f'{video}.mp4' for video in expected['video'].unique()]})   # each source once for each stream
    for row, paths in zip(expected.itertuples(), table.itertuples()):
        start, stop = F(row.start), F(row.stop)
        frames, fps = pickle.loads(open(paths.video_path, 'rb').read())
        assert frames == [k for k in range(400) if start <= k / codec.fps < stop] and fps == codec.fps
        middle = pickle.loads(open(paths.image_path, 'rb').read())
        assert middle == frames[center([k / codec.fps for k in frames], (start, stop))]
        with wave.open(paths.audio_path) as sound:
            assert (sound.getnchannels(), sound.getframerate()) == (1, RATE)
            samples = np.frombuffer(sound.readframes(sound.getnframes()), '<i2')
        assert list(samples) == [k for k in range(1000) if start <= codec.sound_start + F(k, RATE) < stop]
    manifest = pd.read_csv(package / 'media' / PERSON / ROLE / 'manifest.csv')
    assert list(manifest.columns) == list(media.MANIFEST_COLUMNS) and set(manifest['role']) == {ROLE}
    assert (manifest['audio_rate'] == RATE).all() and (manifest['frames'] > 0).all()
    assert list(prepare(source, package, GAME, PERSON, ROLE, NoCodec()).itertuples()) == list(table.itertuples())


def test_prepare_cleans_up_after_a_failure_and_keeps_other_media(tmp_path):
    package, source = tmp_path / 'package', tmp_path / 'source'
    intervals = write_package(package)
    write_sources(source, intervals)
    other = package / 'media' / PERSON / 'test' / 'keep.txt'
    other.parent.mkdir(parents=True)
    other.write_text('kept')
    with pytest.raises(ValueError, match='do not cover'):
        prepare(source, package, GAME, PERSON, ROLE, FakeCodec(short='ses-012'))
    assert sorted(path.name for path in (package / 'media' / PERSON).iterdir()) == ['test']
    assert other.read_text() == 'kept'
    with pytest.raises(ValueError, match='starts at'):
        prepare(source, package, GAME, PERSON, ROLE, FakeCodec(sound_start=F(1)))
    assert sorted(path.name for path in (package / 'media' / PERSON).iterdir()) == ['test']
    source_path(source, GAME, PERSON, 'ses-012', _stem('ses-012', 2, 0)).unlink()
    with pytest.raises(FileNotFoundError, match='play videos are absent'):
        prepare(source, package, GAME, PERSON, ROLE, NoCodec())


def _break(package, change):
    manifest_path = package / 'media' / PERSON / ROLE / 'manifest.csv'
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    change(manifest, package / 'media' / PERSON / ROLE).to_csv(manifest_path, index=False)


def _swap(manifest, column):
    manifest.loc[[0, 1], column] = manifest.loc[[1, 0], column].to_numpy()
    return manifest


@pytest.mark.parametrize('change, message', [
    (lambda m, f: m.drop(columns='audio_rate'), 'no column'),
    (lambda m, f: _swap(m, 'stimulus_id'), 'role order'),
    (lambda m, f: m.iloc[1:], 'role order'),
    (lambda m, f: pd.concat([m, m.iloc[:1]]), 'duplicate'),
    (lambda m, f: m.assign(role='test'), 'role'),
    (lambda m, f: _swap(m, 'video_path'), 'is not the file'),
    (lambda m, f: m.assign(audio_samples='1'), 'differ from its manifest'),
    (lambda m, f: (f / m.loc[0, 'audio_path']).unlink() or m, 'absent or empty'),
    (lambda m, f: m.assign(start='0.5'), 'start')])
def test_audit_refuses_a_broken_folder(made, change, message):
    package, source, *_ = made
    _break(package, change)
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        media.audit(package, GAME, PERSON, ROLE)
    with pytest.raises((ValueError, FileNotFoundError), match=message):    # never made again over it
        prepare(source, package, GAME, PERSON, ROLE, NoCodec())


def test_audit_refuses_a_corrupt_or_absent_manifest(made):
    package, *_ = made
    path = package / 'media' / PERSON / ROLE / 'manifest.csv'
    path.write_bytes(b'\x00"broken\n,,"')
    with pytest.raises(ValueError):
        media.audit(package, GAME, PERSON, ROLE)
    path.unlink()
    with pytest.raises(FileNotFoundError, match='incomplete'):
        media.audit(package, GAME, PERSON, ROLE)


def test_codec_on_a_tiny_real_video(tmp_path):
    """A real decode and FFV1 write; skipped where PyAV is absent (the Mac), run where it is installed."""
    av = pytest.importorskip('av')
    cv2 = pytest.importorskip('cv2')
    package, source = tmp_path / 'package', tmp_path / 'source'
    intervals = write_package(package, [('ses-003', 1, [('2.1', '4.6')]), ('ses-012', 2, [('0.75', '3.1')])])
    rate, fps = 16000, 25
    for video, session, duration in intervals[['video', 'session', 'duration']].drop_duplicates('video').itertuples(
            index=False):
        path = source_path(source, GAME, PERSON, session, video)
        path.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(path), 'w') as container:
            picture = container.add_stream('mpeg4', rate=fps)
            picture.width, picture.height, picture.pix_fmt = 32, 24, 'yuv420p'
            sound = container.add_stream('aac', rate=rate)
            for k in range(int(duration * fps) + 2):
                frame = av.VideoFrame.from_ndarray(np.full((24, 32, 3), 8 * k % 256, np.uint8), format='rgb24')
                frame.pts, frame.time_base = k, F(1, fps)
                for packet in picture.encode(frame):
                    container.mux(packet)
            for k in range(0, int((duration + 1) * rate), 1024):
                chunk = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format='fltp', layout='mono')
                chunk.sample_rate, chunk.pts, chunk.time_base = rate, k, F(1, rate)
                for packet in sound.encode(chunk):
                    container.mux(packet)
            for stream in (picture, sound):
                for packet in stream.encode(None):
                    container.mux(packet)
    table = prepare(source, package, GAME, PERSON, ROLE)
    manifest = pd.read_csv(package / 'media' / PERSON / ROLE / 'manifest.csv')
    for row, paths in zip(manifest.itertuples(), table.itertuples()):
        capture = cv2.VideoCapture(paths.video_path)
        count = 0
        while capture.read()[0]:
            count += 1
        assert count == row.frames and 36 <= count <= 38 and (row.width, row.height) == (32, 24)
        assert cv2.imread(paths.image_path).shape == (24, 32, 3) and row.audio_rate == rate
        assert abs(row.audio_samples - 1.49 * rate) <= 1


# The one admitted short sound end (media._SHORT_END) is in Super Mario Bros., sub-03, validation, at 44100 Hz. The
# tests name a synthetic interval of that kind by replacing only the expected digest.
M_GAME, M_PERSON, M_ROLE, M_RATE = 'mario', 'sub-03', 'validation', 44100
M_PLAYS = [(f'ses-{n:03d}', 1, [('0.75', '4.6')]) for n in (5, 14, 19, 24)] + [('ses-029', 2, [('2.1', '13.5')])]
MISSING = F(990930, 10 ** 9)            # the last requested stop minus the first unavailable sample, in seconds


def _value(first, count):
    return (np.arange(first, first + count) % 30000).astype(np.int16)


class ShortCodec(FakeCodec):
    """The frames of ``FakeCodec``; sound at ``rate`` in chunks of 4096 samples, sample ``k`` is ``k % 30000``. The
    sound of each video starts near 1 ms and is complete, except that of ``short`` (a video name), which ends
    ``missing`` s before the stop of its last interval, plus ``extra`` samples. ``gap`` (a time) moves the chunks
    from that time 10 samples later. ``stops``: the stop of the last interval of each video."""

    def __init__(self, stops, short=None, missing=MISSING, extra=0, rate=M_RATE, gap=None):
        super().__init__()
        self.stops, self.cut, self.missing, self.extra, self.rate, self.gap = stops, short, missing, extra, rate, gap
        self.bases = {}

    def sound(self, path):
        self.decoded.append(('sound', path.name))
        video, start = path.name[:-len('.mp4')], F(1, 1000)
        if video == self.cut:
            end = self.stops[video] - self.missing
            n = math.floor((end - start) * self.rate)
            base, n = end - F(n, self.rate), n + self.extra
        else:
            base, n = start, int((self._duration(path) - start) * self.rate)
        self.bases[video] = base
        def time(k):
            moved = self.gap is not None and base + F(k, self.rate) >= self.gap
            return base + F(k + (10 if moved else 0), self.rate)
        return self.rate, ((time(k), _value(k, min(4096, n - k))) for k in range(0, n, 4096))


@pytest.fixture
def mario(tmp_path):
    package, source = tmp_path / 'package', tmp_path / 'source'
    intervals = write_package(package, M_PLAYS, M_GAME, M_PERSON)
    write_sources(source, intervals, M_GAME, M_PERSON)
    table = role_table(package, M_GAME, M_PERSON, M_ROLE)
    last = table.groupby('video', sort=False).tail(1).set_index('video')
    return package, source, table, {video: F(stop) for video, stop in last['stop'].items()}, last


def _admit(monkeypatch, stimulus_id):
    monkeypatch.setitem(media._SHORT_END, 'digest', hashlib.sha256(stimulus_id.encode('utf-8')).hexdigest())


def _short_video(last):
    return last.index[-1]       # the 8 intervals of ses-029; the others have 2


def test_the_one_short_end_keeps_its_measured_samples(mario, monkeypatch):
    package, source, table, stops, last = mario
    video = _short_video(last)
    _admit(monkeypatch, last.loc[video, 'stimulus_id'])
    codec = ShortCodec(stops, short=video)
    paths = prepare(source, package, M_GAME, M_PERSON, M_ROLE, codec)
    assert list(paths['stimulus_id']) == list(table['stimulus_id'])
    manifest = pd.read_csv(package / 'media' / M_PERSON / M_ROLE / 'manifest.csv', dtype=str)
    assert list(manifest['scan_id']) == list(table['scan_id'].astype(str))
    for row, audio in zip(table.itertuples(), paths['audio_path']):
        base, start, stop = codec.bases[row.video], F(row.start), F(row.stop)
        first = math.ceil((start - base) * M_RATE)
        with wave.open(audio) as sound:
            samples = np.frombuffer(sound.readframes(sound.getnframes()), '<i2')
            assert sound.getframerate() == M_RATE and sound.getnframes() == len(samples)
        short = row.stimulus_id == last.loc[video, 'stimulus_id']
        count = 65665 if short else math.ceil((stop - base) * M_RATE) - first
        assert len(samples) == count and list(samples) == list(_value(first, count))
        assert int(manifest.set_index('stimulus_id').loc[row.stimulus_id, 'audio_samples']) == count
    assert sorted(set(table.loc[table['video'] == video, 'video_scan'])) == list(range(8))
    assert list(media.audit(package, M_GAME, M_PERSON, M_ROLE).itertuples()) == list(paths.itertuples())
    monkeypatch.undo()          # the same folder without the admitted digest: the short WAV is refused
    with pytest.raises(ValueError, match='samples, not'):
        media.audit(package, M_GAME, M_PERSON, M_ROLE)


def test_complete_sound_in_the_same_package_is_unchanged(mario, monkeypatch):
    package, source, table, stops, last = mario
    _admit(monkeypatch, last.loc[_short_video(last), 'stimulus_id'])
    with pytest.raises(ValueError, match='samples, not'):       # a complete WAV at the admitted interval is refused
        prepare(source, package, M_GAME, M_PERSON, M_ROLE, ShortCodec(stops))
    monkeypatch.undo()
    paths = prepare(source, package, M_GAME, M_PERSON, M_ROLE, ShortCodec(stops))
    for audio in paths['audio_path']:
        with wave.open(audio) as sound:
            assert sound.getnframes() == 65709


@pytest.mark.parametrize('change, message', [
    (dict(admit=False), 'incomplete sound'),                                  # wrong identity, same deficit
    (dict(extra=1), 'incomplete sound'),                                      # 43 missing
    (dict(extra=-1), 'incomplete sound'),                                     # 45 missing
    (dict(missing=MISSING + F(1, 10 ** 7)), 'incomplete sound'),              # 44 missing, other time
    (dict(missing=MISSING + F(149, 100)), 'incomplete sound'),               # ends in a window before the last
    (dict(rate=48000), 'incomplete sound'),
    (dict(gap=True), 'missing or repeated'),                                  # a gap inside the last interval
    (dict(admit='previous'), 'incomplete sound')])                            # not the last interval of the video
def test_every_other_short_end_is_refused(mario, monkeypatch, change, message):
    package, source, table, stops, last = mario
    video, change = _short_video(last), dict(change)
    admit = change.pop('admit', True)
    if admit:
        rows = table[table['video'] == video]
        _admit(monkeypatch, rows['stimulus_id'].iloc[-2 if admit == 'previous' else -1])
    if change.pop('gap', False):
        change['gap'] = stops[video] - F('0.5')
    with pytest.raises(ValueError, match=message):
        prepare(source, package, M_GAME, M_PERSON, M_ROLE, ShortCodec(stops, short=video, **change))
    assert not (package / 'media' / M_PERSON).exists() or not any((package / 'media' / M_PERSON).iterdir())


def _truncate(path, size=2):
    with open(path, 'r+b') as file:
        file.truncate(file.seek(0, 2) - size)


@pytest.mark.parametrize('which', ['short', 'complete'])
def test_audit_refuses_a_wav_whose_last_frame_is_cut(mario, monkeypatch, which):
    """The header and the manifest still state the full count, but the file lacks the bytes of the last frame."""
    package, source, table, stops, last = mario
    video = _short_video(last)
    _admit(monkeypatch, last.loc[video, 'stimulus_id'])
    paths = prepare(source, package, M_GAME, M_PERSON, M_ROLE, ShortCodec(stops, short=video))
    position = len(table) - 1 if which == 'short' else 0
    assert table['stimulus_id'].iloc[-1] == last.loc[video, 'stimulus_id']        # the short interval is last
    _truncate(paths['audio_path'].iloc[position])
    with wave.open(paths['audio_path'].iloc[position]) as sound:
        assert sound.getnframes() == (65665 if which == 'short' else 65709)     # the header is unchanged
    with pytest.raises(ValueError, match='last sample'):
        media.audit(package, M_GAME, M_PERSON, M_ROLE)


def test_audit_refuses_the_short_end_when_a_complete_interval_follows_it(mario, monkeypatch):
    """Consistent tables and files in which the admitted interval is not the last of its video: an interior gap."""
    package, source, table, stops, last = mario
    paths = prepare(source, package, M_GAME, M_PERSON, M_ROLE, ShortCodec(stops))
    video = _short_video(last)
    position = int(np.flatnonzero(table['video'].to_numpy() == video)[-2])
    stimulus_id = table['stimulus_id'].iloc[position]
    _admit(monkeypatch, stimulus_id)
    audio = paths['audio_path'].iloc[position]
    with wave.open(audio) as sound:
        samples = np.frombuffer(sound.readframes(sound.getnframes()), '<i2')
    media.write_wav(audio, samples[:65665], M_RATE)
    manifest_path = package / 'media' / M_PERSON / M_ROLE / 'manifest.csv'
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    manifest.loc[manifest['stimulus_id'] == stimulus_id, 'audio_samples'] = '65665'
    manifest.to_csv(manifest_path, index=False)
    assert media._short_end(M_GAME, M_PERSON, M_ROLE, table['session'].iloc[position], stimulus_id, M_RATE) == 65665
    with pytest.raises(ValueError, match='samples, not'):
        media.audit(package, M_GAME, M_PERSON, M_ROLE)


def test_a_missing_sound_stream_is_refused(mario, monkeypatch):
    package, source, table, stops, last = mario
    _admit(monkeypatch, last.loc[_short_video(last), 'stimulus_id'])

    class Silent(ShortCodec):
        def sound(self, path):
            raise ValueError(f'{path} has no sound stream')
    with pytest.raises(ValueError, match='no sound stream'):
        prepare(source, package, M_GAME, M_PERSON, M_ROLE, Silent(stops))


@pytest.mark.parametrize('name, value', [
    ('game', 'mario3'), ('participant', 'sub-01'), ('role', 'fit'), ('session', 'ses-030'), ('rate', 48000),
    ('stimulus_id', 'other')])
def test_the_admitted_identity_needs_every_part(monkeypatch, name, value):
    _admit(monkeypatch, 'synthetic_0040')
    parts = dict(game=M_GAME, participant=M_PERSON, role=M_ROLE, session='ses-029', stimulus_id='synthetic_0040',
                 rate=M_RATE)
    assert media._short_end(**parts) == 65665
    assert media._short_end(**{**parts, name: value}) is None


def test_cut_sound_stays_strict():
    chunks = [(F(0), _value(0, 200))]
    with pytest.raises(ValueError, match='incomplete sound'):
        list(cut_sound(iter(chunks), RATE, windows('0.5', '1.99')))


def test_the_last_interval_of_a_video_is_no_predictor(mario):
    """Response t reads the feature rows t - 6 .. t - 3 of its video, so the last row of a video is never read."""
    package, source, table, stops, last = mario
    intervals = pd.read_csv(package / 'intervals.csv')
    features = np.arange(len(table), dtype=np.float64)[:, None]
    marked = table['stimulus_id'].isin(last['stimulus_id']).to_numpy()
    features[marked] = 1e6
    data = scoring.assemble(intervals, make_scans(intervals), features, list(table['stimulus_id']), M_GAME,
                            M_PERSON, M_ROLE)
    assert len(data.y) == 2 and not (data.x == 1e6).any()


def test_no_media_library_at_import():
    assert not hasattr(media, 'av') and not hasattr(media, 'cv2')

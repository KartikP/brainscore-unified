"""The media of the measured intervals of one Algonauts 2027 game, participant and role, for the UMI inputs.

    python -m algonauts2027.media prepare --source <root> --package <folder> --game mario --participant sub-01 \
        --role fit
    python -m algonauts2027.media audit --package <folder> --game mario --participant sub-01 --role fit

Run it with the folder that holds ``algonauts2027/`` (``brainscore/benchmarks``) on ``sys.path``; it needs numpy,
pandas, scipy and scikit-learn (``scoring.py``), and PyAV (``av``) and OpenCV (``cv2``) only to make media. The role
(``fit``, ``validation`` or ``test``, see ``splits.py``) is always given; there is no option for all roles.

Input: ``<package>/intervals.csv`` of the game (``package.py``) and the play videos
``<source>/<game>/gamelogs/<participant>/<session>/game_replays/<video>.mp4``. No event, label or fMRI file is read.
Interval ``k`` of a video covers the video time ``[start, stop)``, ``start = scan * 1.49 - onset`` (exact decimals,
equal to the packaged ``offset``) and ``stop = start + 1.49``. Times are the decoded presentation timestamps of the
source, never a frame rate or a rounded second. For each interval it writes, in ``<session>/``:

- ``<stimulus_id>.mkv``: every source frame with a timestamp in ``[start, stop)``, native size, lossless FFV1, at the
  average frame rate of the source (``fps``), with no padding and no frame of another interval;
- ``<stimulus_id>.png``: the frame nearest to the middle of the interval (``image_time``), for image-only subjects;
- ``<stimulus_id>.wav``: the mono sound samples of ``[start, stop)`` (the mean of the channels), 16-bit PCM at the
  native rate of the source (``audio_rate``), sample ``i`` of the sound at ``first audio timestamp + i / rate``.

A frame gap over 1.5 frame periods, a timestamp that repeats or goes back, a sound gap or overlap over one sample,
and an interval that the source does not cover are errors. One stated exception (``_SHORT_END``): the last
interval of one Super Mario Bros. validation video of sub-03, whose sound ends 44 samples before the interval ends,
keeps its 65665 measured samples; ``audit`` requires that count there and the whole interval everywhere else. The
files go into a temporary folder and move to ``<package>/media/<participant>/<role>/`` only when all are made; a
failure removes them. ``manifest.csv`` there has one row for each interval in role order (``MANIFEST_COLUMNS``).
A complete folder is kept and only audited; an incomplete one is an error and is never removed. Each source is
decoded once for its frames and once for its sound, and only one interval is held in memory. ``prepare`` and
``audit`` return ``stimulus_id``, ``video_path``, ``image_path`` and ``audio_path`` (absolute paths) in role order.
"""
import argparse
import hashlib
import math
import re
import shutil
import tempfile
import wave
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .scoring import role_intervals
from .splits import GAMES, ROLES, visits

TR = Decimal('1.49')
TIMING_TOLERANCE = Decimal('0.000001')      # packaged offset against scan * TR - onset (float text in the CSV)
GAP = Fraction(3, 2)                        # largest frame gap, in frame periods
PATHS = ('video_path', 'image_path', 'audio_path')
SUFFIXES = dict(zip(PATHS, ('.mkv', '.png', '.wav')))
IDENTITY = ('stimulus_id', 'session', 'run', 'scan', 'scan_id', 'trial', 'video', 'video_scan', 'start', 'stop')
MANIFEST_COLUMNS = ('game', 'participant', 'role') + IDENTITY + (
    'source', 'frames', 'first_time', 'last_time', 'fps', 'width', 'height', 'image_time', 'audio_rate',
    'audio_samples') + PATHS
_SAFE = {'participant': re.compile(r'sub-\d+'), 'session': re.compile(r'ses-\d+'),
         'video': re.compile(r'[A-Za-z0-9_-]+'), 'stimulus_id': re.compile(r'[A-Za-z0-9_-]+')}
Window = Tuple[Fraction, Fraction]
# The one interval whose sound the source does not cover to its end: the last interval (video_scan 40) of one
# Super Mario Bros. validation video of sub-03, named by the SHA-256 of its UTF-8 stimulus_id. Its 44100 Hz sound
# ends 44 samples before the interval ends (the stop minus the first absent sample is 0.990930 ms); the WAV keeps
# the 65665 measured samples, with no fill. Every other incomplete interval is an error.
_SHORT_END = {'digest': 'baab9830866f7073e9480fe9e5632d6889ce29519a1171cf7175bf5f7820af9e', 'game': 'mario',
              'participant': 'sub-03', 'role': 'validation', 'rate': 44100, 'samples': 65665, 'absent': 44,
              'absent_ms': 0.99093}


class _IncompleteSound(ValueError):
    """The end-of-sound refusal of ``cut_sound``: the open window, the first time, the decoded sample count and the
    decoded samples of the open window."""

    def __init__(self, index: int, base, total: int, samples: np.ndarray):
        super().__init__(f'the sound ends before interval {index} ends: incomplete sound')
        self.index, self.base, self.total, self.samples = index, base, total, samples


def role_table(package, game: str, participant: str, role: str) -> pd.DataFrame:
    """The packaged intervals of ``role`` in role order (``scoring.role_intervals``), with ``start`` and ``stop``
    (exact decimal text, video seconds) from the ``onset`` and ``offset`` of each ``stimulus_id``, after checks."""
    if game not in GAMES or role not in ROLES:
        raise ValueError(f'game {game!r} and role {role!r}: give one of {GAMES} and one of {ROLES}')
    path = Path(package) / 'intervals.csv'
    if not path.is_file():
        raise FileNotFoundError(f'{path} does not exist: package the game first')
    full = pd.read_csv(path, dtype=str, keep_default_na=False)
    absent = [name for name in ('participant', 'stimulus_id', 'onset', 'duration', 'offset') if name not in full]
    if absent:
        raise ValueError(f'{path} has no column {", ".join(absent)}')
    full = full[full['participant'] == participant].reset_index(drop=True)
    if full['stimulus_id'].duplicated().any():
        raise ValueError(f'{path}: duplicate stimulus_id '
                         f'{full.loc[full["stimulus_id"].duplicated(), "stimulus_id"].iloc[0]}')
    table = role_intervals(full, game, participant, role)
    times = full.set_index('stimulus_id').loc[table['stimulus_id'], ['onset', 'duration', 'offset']]
    starts, stops = [], []
    for row, (onset, duration, offset) in zip(table.itertuples(index=False), times.itertuples(index=False)):
        for name, pattern in _SAFE.items():
            if not pattern.fullmatch(str(getattr(row, name))):
                raise ValueError(f'{row.stimulus_id!r}: unsafe {name} {getattr(row, name)!r}')
        start = int(row.scan) * TR - Decimal(onset)
        if (abs(Decimal(offset) - start) > TIMING_TOLERANCE or start < 0
                or start + TR > Decimal(duration) + TIMING_TOLERANCE):
            raise ValueError(f'{row.stimulus_id}: offset {offset} s is not scan {row.scan} x {TR} s - onset {onset} s '
                             f'inside the {duration} s of the video')
        starts.append(str(start))
        stops.append(str(start + TR))
    return table.assign(start=starts, stop=stops)


def source_path(source, game: str, participant: str, session: str, video: str) -> Path:
    """The play video of one interval under the source root."""
    for name, value in (('participant', participant), ('session', session), ('video', video)):
        if not _SAFE[name].fullmatch(value):
            raise ValueError(f'unsafe {name} {value!r}')
    return Path(source) / game / 'gamelogs' / participant / session / 'game_replays' / f'{video}.mp4'


def cut_frames(frames: Iterable, windows: Sequence[Window], period: Fraction) -> Iterator[tuple]:
    """``(index, times, images)`` of each window, in order, from ``(time, image)`` items in decoding order: the
    images with ``start <= time < stop``. One window is held at a time."""
    if not period or period <= 0:
        raise ValueError(f'the frame period {period} is not positive')
    tolerance, index, previous, times, images = GAP * period, 0, None, [], []

    def done(i):
        start, stop = windows[i]
        if not times or times[0] - start > tolerance or stop - times[-1] > tolerance:
            raise ValueError(f'interval {i} [{float(start):.6f}, {float(stop):.6f}) s: the frames do not cover it '
                             f'({len(times)} frames); the video is short or has missing frames')
        return i, list(times), list(images)

    for time, image in frames:
        if index == len(windows):
            break
        if previous is not None and time <= previous:
            raise ValueError(f'the frame timestamp {float(time):.6f} s follows {float(previous):.6f} s: the '
                             'timestamps repeat or reset')
        if previous is not None and time - previous > tolerance and time > windows[index][0]:
            raise ValueError(f'missing frames between {float(previous):.6f} s and {float(time):.6f} s')
        previous = time
        while index < len(windows) and time >= windows[index][1]:
            yield done(index)
            times, images, index = [], [], index + 1
        if index < len(windows) and time >= windows[index][0]:
            times.append(time)
            images.append(image)
    while index < len(windows):
        yield done(index)
        times, images, index = [], [], index + 1


def cut_sound(chunks: Iterable, rate: int, windows: Sequence[Window]) -> Iterator[tuple]:
    """``(index, samples)`` of each window, in order, from ``(time of the first sample, mono samples)`` chunks: the
    samples with ``start <= time < stop``, sample ``k`` at ``first time + k / rate``. One window is held at a time."""
    if not isinstance(rate, int) or rate <= 0:
        raise ValueError(f'the sound rate {rate!r} is not a positive whole number')
    index, base, total, kept, buffer, bounds = 0, None, 0, 0, np.zeros(0, np.int16), []
    for time, samples in chunks:
        if index == len(windows):
            break
        if base is None:
            base = time
            bounds = [(math.ceil((start - base) * rate), math.ceil((stop - base) * rate)) for start, stop in windows]
            if bounds and bounds[0][0] < 0:
                raise ValueError(f'the sound starts at {float(base):.6f} s, after interval 0 starts')
        elif abs(time - (base + Fraction(total, rate))) > Fraction(1, rate):
            raise ValueError(f'the sound chunk at {float(time):.6f} s does not follow sample {total}: missing or '
                             'repeated sound')
        buffer, total = np.concatenate([buffer, np.asarray(samples, np.int16).reshape(-1)]), total + len(samples)
        while index < len(windows) and total >= bounds[index][1]:
            first, last = bounds[index]
            yield index, buffer[first - kept:last - kept].copy()
            index += 1
        drop = min(max(0, (bounds[index][0] if index < len(windows) else total) - kept), len(buffer))
        buffer, kept = buffer[drop:], kept + drop
    if index < len(windows):
        measured = buffer[max(0, bounds[index][0] - kept):].copy() if bounds else buffer[:0]
        raise _IncompleteSound(index, base, total, measured)


def _short_end(game: str, participant: str, role: str, session: str, stimulus_id: str, rate: int) -> Optional[int]:
    """The measured sample count of the one interval of ``_SHORT_END`` when the arguments name it, else None."""
    end = _SHORT_END
    if (hashlib.sha256(str(stimulus_id).encode('utf-8')).hexdigest() != end['digest'] or game != end['game']
            or participant != end['participant'] or role != end['role'] or rate != end['rate']
            or session not in visits(game, participant, role)):
        return None
    return end['samples']


def _measured_end(error: _IncompleteSound, rows: list, windows: Sequence[Window], rate: int, game: str,
                  participant: str, role: str) -> np.ndarray:
    """The measured samples of the interval of ``_SHORT_END``, when ``error`` is its refusal at the last window of
    its video with the stated count and time; else ``error`` again."""
    (start, stop), row, end = windows[-1], rows[-1], _SHORT_END
    named = _short_end(game, participant, role, row['session'], row['stimulus_id'], rate) is not None
    if named and error.base is not None and error.index == len(windows) - 1:
        first, last = math.ceil((start - error.base) * rate), math.ceil((stop - error.base) * rate)
        absent_ms = round(float((stop - error.base - Fraction(error.total, rate)) * 1000), 6)
        if (last - error.total == end['absent'] and absent_ms == end['absent_ms'] and first < error.total
                and last - first == end['samples'] + end['absent'] and len(error.samples) == end['samples']):
            return error.samples
    raise error


def center(times: Sequence[Fraction], window: Window) -> int:
    """The index of the time nearest to the middle of ``window``, the earlier one on a tie."""
    middle = (window[0] + window[1]) / 2
    return min(range(len(times)), key=lambda i: (abs(times[i] - middle), i))


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    with wave.open(str(path), 'wb') as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(np.asarray(samples, '<i2').tobytes())


class Codec:
    """Decoding with PyAV and writing with OpenCV, imported only when media are made."""

    def __init__(self):
        try:
            import av
            import cv2
        except ImportError as error:
            raise ImportError(f'making the media needs PyAV (av) and OpenCV (cv2): {error}') from None
        self.av, self.cv2 = av, cv2

    def frames(self, path: Path):
        """``(frame period, (time, BGR image) items)`` of the first video stream."""
        container = self.av.open(str(path))
        if not container.streams.video:
            container.close()
            raise ValueError(f'{path} has no video stream')
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate

        def items():
            with container:
                for frame in container.decode(stream):
                    if frame.pts is None:
                        raise ValueError(f'{path}: a frame has no timestamp')
                    yield Fraction(frame.pts) * Fraction(frame.time_base), frame.to_ndarray(format='bgr24')
        return (1 / Fraction(rate) if rate else None), items()

    def sound(self, path: Path):
        """``(rate, (time of the first sample, mono int16 samples) items)`` of the first sound stream."""
        container = self.av.open(str(path))
        if not container.streams.audio:
            container.close()
            raise ValueError(f'{path} has no sound stream')
        stream = container.streams.audio[0]

        def items():
            with container:
                for frame in container.decode(stream):
                    if frame.pts is None:
                        raise ValueError(f'{path}: a sound frame has no timestamp')
                    data, channels = frame.to_ndarray(), len(frame.layout.channels)
                    data = data.reshape(channels, -1) if frame.format.is_planar else data.reshape(-1, channels).T
                    if data.dtype.kind in 'iu':      # to [-1, 1): unsigned samples are centred on half their range
                        half = (np.iinfo(data.dtype).max + 1) / (2 if data.dtype.kind == 'u' else 1)
                        data = data.astype(np.float64) / half - (data.dtype.kind == 'u')
                    mono = np.clip(np.round(data.astype(np.float64).mean(axis=0) * 32768), -32768, 32767)
                    yield Fraction(frame.pts) * Fraction(frame.time_base), mono.astype(np.int16)
        return int(stream.rate), items()

    def write_clip(self, path: Path, images: List[np.ndarray], fps: Fraction) -> None:
        height, width = images[0].shape[:2]
        writer = self.cv2.VideoWriter(str(path), self.cv2.VideoWriter_fourcc(*'FFV1'), float(fps), (width, height))
        if not writer.isOpened():
            raise RuntimeError(f'OpenCV cannot write FFV1 to {path}')
        for image in images:
            writer.write(image)
        writer.release()

    def write_image(self, path: Path, image: np.ndarray) -> None:
        if not self.cv2.imwrite(str(path), image):
            raise RuntimeError(f'OpenCV cannot write {path}')


def _cut_video(codec, path: Path, group: pd.DataFrame, folder: Path, relative: str, game: str, participant: str,
               role: str) -> list:
    """The manifest rows of the intervals ``group`` of one play video, written into ``folder``."""
    windows = [(Fraction(start), Fraction(stop)) for start, stop in zip(group['start'], group['stop'])]
    rows = [dict(row, source=relative, **{name: f'{row["session"]}/{row["stimulus_id"]}{SUFFIXES[name]}'
                                          for name in PATHS}) for row in group.to_dict('records')]
    period, frames = codec.frames(path)
    for index, times, images in cut_frames(frames, windows, period):
        row, shape = rows[index], images[0].shape
        if any(image.shape != shape for image in images):
            raise ValueError(f'{path}: the frames of {row["stimulus_id"]} change size')
        (folder / row['session']).mkdir(exist_ok=True)
        codec.write_clip(folder / row['video_path'], images, 1 / period)
        middle = center(times, windows[index])
        codec.write_image(folder / row['image_path'], images[middle])
        row.update(frames=len(images), first_time=float(times[0]), last_time=float(times[-1]), fps=float(1 / period),
                   width=shape[1], height=shape[0], image_time=float(times[middle]))
    rate, chunks = codec.sound(path)

    def write(index, samples):
        write_wav(folder / rows[index]['audio_path'], samples, rate)
        rows[index].update(audio_rate=rate, audio_samples=len(samples))
    try:
        for index, samples in cut_sound(chunks, rate, windows):
            write(index, samples)
    except _IncompleteSound as error:
        write(error.index, _measured_end(error, rows, windows, rate, game, participant, role))
    return rows


def prepare(source, package, game: str, participant: str, role: str, codec=None) -> pd.DataFrame:
    """Make and audit the media of ``role`` of ``participant`` in ``game`` (see the module text); keep a complete
    folder as it is."""
    table = role_table(package, game, participant, role)
    target = Path(package) / 'media' / participant / role
    if target.exists():
        return audit(package, game, participant, role)
    paths = {video: source_path(source, game, participant, session, video)
             for video, session in zip(table['video'], table['session'])}
    absent = [str(path) for path in paths.values() if not path.is_file()]
    if absent:
        raise FileNotFoundError(f'{len(absent)} play videos are absent, the first is {absent[0]}')
    codec = codec or Codec()
    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{role}-', dir=target.parent))
    try:
        rows = []
        for video, group in table.groupby('video', sort=False):
            relative = paths[video].relative_to(Path(source)).as_posix()
            rows += _cut_video(codec, paths[video], group, work, relative, game, participant, role)
        manifest = pd.DataFrame(rows).assign(game=game, participant=participant, role=role)
        manifest = manifest.set_index('stimulus_id').loc[table['stimulus_id']].reset_index()
        manifest[list(MANIFEST_COLUMNS)].to_csv(work / 'manifest.csv', index=False)
        check(work, table, game, participant, role)
        work.rename(target)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return audit(package, game, participant, role)


def check(folder: Path, table: pd.DataFrame, game: str, participant: str, role: str) -> pd.DataFrame:
    """The paths of ``folder/manifest.csv`` in role order after checks against ``table`` (``role_table``)."""
    path = Path(folder) / 'manifest.csv'
    if not path.is_file():
        raise FileNotFoundError(f'{path} does not exist: the media of {participant} {role} are incomplete')
    try:
        manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (ValueError, pd.errors.ParserError) as error:
        raise ValueError(f'{path} cannot be read: {error}') from None
    absent = [name for name in MANIFEST_COLUMNS if name not in manifest.columns]
    if absent:
        raise ValueError(f'{path} has no column {", ".join(absent)}')
    if manifest['stimulus_id'].duplicated().any():
        raise ValueError(f'{path}: duplicate stimulus_id '
                         f'{manifest.loc[manifest["stimulus_id"].duplicated(), "stimulus_id"].iloc[0]}')
    expected = table[list(IDENTITY)].astype(str).assign(game=game, participant=participant, role=role)
    if list(manifest['stimulus_id']) != list(expected['stimulus_id']):
        missing = sorted(set(expected['stimulus_id']) - set(manifest['stimulus_id']))
        other = set(manifest['stimulus_id']) - set(expected['stimulus_id'])
        raise ValueError(f'{path}: the intervals are not those of {game} {participant} {role} in role order '
                         f'({len(missing)} absent, {len(other)} other)')
    for name in expected.columns:
        if list(manifest[name]) != list(expected[name]):
            first = manifest.loc[manifest[name] != expected[name], 'stimulus_id'].iloc[0]
            raise ValueError(f'{path}: the {name} of {first} differs from the packaged intervals of {game} '
                             f'{participant} {role}')
    out = {'stimulus_id': list(manifest['stimulus_id'])}
    for name in PATHS:
        named = manifest['session'] + '/' + manifest['stimulus_id'] + SUFFIXES[name]
        if (manifest[name] != named).any():
            raise ValueError(f'{path}: {name} {manifest.loc[manifest[name] != named, name].iloc[0]!r} is not the file '
                             'of its interval')
        files = [Path(folder) / value for value in manifest[name]]
        bad = [str(file) for file in files if file.is_symlink() or not file.is_file() or not file.stat().st_size]
        if bad:
            raise FileNotFoundError(f'{path}: {len(bad)} {name} files are absent or empty, the first is {bad[0]}')
        out[name] = [str(file.resolve()) for file in files]
    ends = manifest['video'].ne(manifest['video'].shift(-1))       # the last interval of each video (role order)
    for row, end in zip(manifest.itertuples(index=False), ends):
        with wave.open(str(Path(folder) / row.audio_path)) as sound:
            if (sound.getnchannels(), sound.getsampwidth(), str(sound.getframerate()), str(sound.getnframes())) != (
                    1, 2, row.audio_rate, row.audio_samples) or not int(row.frames) > 0:
                raise ValueError(f'{path}: the files of {row.stimulus_id} differ from its manifest row')
            if sound.getnframes():
                sound.setpos(sound.getnframes() - 1)
                if len(sound.readframes(1)) != sound.getsampwidth():
                    raise ValueError(f'{path}: the WAV of {row.stimulus_id} ends before its last sample')
        rate = int(row.audio_rate)
        whole = (Fraction(row.stop) - Fraction(row.start)) * rate
        short = _short_end(game, participant, role, row.session, row.stimulus_id, rate) if end else None
        counts = {short} if short is not None else {math.floor(whole), math.ceil(whole)}
        if int(row.audio_samples) not in counts:
            raise ValueError(f'{path}: the sound of {row.stimulus_id} has {row.audio_samples} samples, not '
                             f'{" or ".join(map(str, sorted(counts)))} at {rate} Hz')
    return pd.DataFrame(out)


def audit(package, game: str, participant: str, role: str) -> pd.DataFrame:
    """The paths of the media of ``role`` of ``participant`` in ``game``, after checks against the packaged
    intervals."""
    table = role_table(package, game, participant, role)
    return check(Path(package) / 'media' / participant / role, table, game, participant, role)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('command', choices=('prepare', 'audit'))
    parser.add_argument('--source', type=Path, help='the root that holds <game>/gamelogs (prepare)')
    parser.add_argument('--package', type=Path, required=True, help='the packaged folder of the game')
    parser.add_argument('--game', choices=GAMES, required=True)
    parser.add_argument('--participant', required=True, help='for example sub-01')
    parser.add_argument('--role', choices=ROLES, required=True)
    args = parser.parse_args(argv)
    if args.command == 'prepare' and args.source is None:
        parser.error('prepare needs --source')
    table = (prepare(args.source, args.package, args.game, args.participant, args.role) if args.command == 'prepare'
             else audit(args.package, args.game, args.participant, args.role))
    print(f'{len(table)} intervals of {args.game} {args.participant} {args.role}: '
          f'{args.package / "media" / args.participant / args.role / "manifest.csv"}')


if __name__ == '__main__':
    main()

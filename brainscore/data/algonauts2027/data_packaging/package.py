"""Package the Algonauts 2027 game fMRI of one game and align each play video to whole scans.

    python -m brainscore.data.algonauts2027.data_packaging.package --source <root> --out <new folder>
    python -m brainscore.data.algonauts2027.data_packaging.package --game mario3 --source <root> --out <new folder>
    python -m brainscore.data.algonauts2027.data_packaging.package --game shinobi --source <root> --out <new folder>

``python -m brainscore.data package Algonauts2027-mario`` runs it. The source root holds
``mario/fmri/sub-XX_task-mario_..._timeseries.h5`` (one array of scans x 1134 parcels for each key
``ses-NNN_run-NN``) and ``mario/gamelogs/sub-XX/ses-NNN/game_events/..._desc-annotated_events.tsv``.
The script reads one run at a time and writes, for each participant and session,
``sub-XX/ses-NNN.nc`` (every scan of each run, the parcels in source column order), and for all
participants ``intervals.csv`` (each whole scan inside a play video), ``exclusions.csv`` (each
repetition that gives no interval, with the reason), ``partial_coverage.csv`` (each video that runs past the
scanner limit, with its counts) and ``runs.csv`` (the scan count of each run).
Scan ``k`` of a run covers ``[k * 1.49, (k + 1) * 1.49)`` s. It belongs to a video with onset ``o``
and duration ``d`` (run seconds) when ``ceil(o / 1.49) <= k < floor((o + d) / 1.49)``, in exact decimals.
A video that ends after the last scan is refused, except the two videos that run past the scanner limit of 600
scans (``SCANNER_LIMIT``): of each, only the measured scans are intervals.

``--game mario3`` packages Super Mario Bros. 3 the same way from ``mario3/`` (``task-mario3`` in the names), with
its own videos past the scanner limit (``SCANNER_LIMIT_MARIO3``, with their requested scans). It also checks that
each video names the participant, session and run of its event file, and writes ``lives.csv``: one row for each
recorded life (a ``Repetition`` with a video), with its level, its marker (``LevelStarted`` or ``LevelRestarted``)
and the start it is linked to (``link_lives``). ``intervals.csv`` then has these columns too.

``--game shinobi`` packages Shinobi III from ``shinobi/`` for participants 01, 02 and 06, with the same video name
check. Each ``Repetition`` with a video is one play; no marker or other event is read. It writes ``plays.csv``: one
row for each play, with its level (text) and its source ``stim_file`` (``name_plays``), which ``intervals.csv`` also
has. Its one video past the end of its run (``SCANNER_LIMIT_SHINOBI``, a run of 440 scans) must run past that end
with the documented counts and requested scans.
"""
import argparse
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import List, Optional

TR = Decimal('1.49')                    # seconds per scan
N_PARCELS = 1134                        # columns of the cneuromod2026 parcellation, in source order
PARTICIPANTS = ('01', '02', '03', '05', '06')
MISSING_VIDEO = 'missing file'          # the stim_file text of a repetition whose play video was not saved
RUN_KEY = re.compile(r'(ses-\d+)_run-(\d+)')
EVENT_COLUMNS = ('trial_type', 'onset', 'duration', 'stim_file')
INTERVAL_COLUMNS = ('stimulus_id', 'participant', 'session', 'run', 'scan', 'scan_id', 'trial', 'video',
                    'video_scan', 'offset', 'onset', 'duration')
EXCLUSION_COLUMNS = ('participant', 'session', 'run', 'trial', 'stim_file', 'reason')
PARTIAL_COLUMNS = ('participant', 'session', 'run', 'trial', 'video', 'run_scans', 'intervals', 'unavailable')
LIFE_COLUMNS = ('level', 'marker', 'link', 'start_video')
PLAY_COLUMNS = ('level', 'stim_file')
START, RESTART, DONE = 'LevelStarted', 'LevelRestarted', 'LevelCompleted'
# The videos past the scanner limit of 600 scans (894 s): (participant, session, run, video file) -> (scans of the
# run, whole scans after the last scan, from the event times). The release notes name only the first, with 44.
SCANNER_LIMIT = {
    ('sub-05', 'ses-011', 4, 'sub-05_ses-011_task-mario_run-04_level-w8l2_rep-001_recording.mp4'): (600, 45),
    ('sub-05', 'ses-015', 4, 'sub-05_ses-015_task-mario_run-04_level-w8l2_rep-001_recording.mp4'): (600, 1)}
# The Mario 3 videos past the scanner limit, as the release notes (mario3/README.md) name them: also the whole scans
# that the event times request, the end left out.
SCANNER_LIMIT_MARIO3 = {
    ('sub-01', 'ses-016', 3, 'sub-01_ses-016_task-mario3_run-03_level-w6l5_rep-002_recording.mp4'):
        (600, 32, range(470, 632)),
    ('sub-01', 'ses-017', 2, 'sub-01_ses-017_task-mario3_run-02_level-w6l5_rep-002_recording.mp4'):
        (600, 24, range(553, 624)),
    ('sub-02', 'ses-019', 1, 'sub-02_ses-019_task-mario3_run-01_level-w6l5_rep-002_recording.mp4'):
        (600, 10, range(495, 610)),
    ('sub-05', 'ses-002', 5, 'sub-05_ses-002_task-mario3_run-05_level-w6l5_rep-001_recording.mp4'):
        (600, 2, range(360, 602))}
# The Shinobi III video past the end of its run. The release notes (shinobi/README.md) give two unavailable scans;
# the source run has 440 scans, not 600, and no scan is padded.
SCANNER_LIMIT_SHINOBI = {
    ('sub-02', 'ses-013', 2, 'sub-02_ses-013_task-shinobi_run-02_level-1_rep-002_recording.mp4'):
        (440, 2, range(337, 442))}


@dataclass(frozen=True)
class Game:
    task: str               # the folder and the task label of the file names
    title: str              # the name of the game in messages
    limits: dict            # the videos past the scanner limit
    lives: bool = False     # check each video name and write the lives of each run
    plays: bool = False     # check each video name, write the plays of each run and require each limit video
    participants: tuple = PARTICIPANTS

    def files(self, kind: str):
        """The name pattern of the time series files (``fmri``) or of the event files (``events``)."""
        return re.compile({
            'fmri': rf'sub-(\d+)_task-{self.task}_space-MNI152NLin2009cAsym_atlas-cneuromod2026_'
                    r'desc-1134Parcels_timeseries\.h5',
            'events': rf'sub-(\d+)_(ses-\d+)_task-{self.task}_run-(\d+)_desc-annotated_events\.tsv'}[kind])


GAMES = {'mario': Game('mario', 'Mario', SCANNER_LIMIT),
         'mario3': Game('mario3', 'Mario 3', SCANNER_LIMIT_MARIO3, lives=True),
         'shinobi': Game('shinobi', 'Shinobi III', SCANNER_LIMIT_SHINOBI, plays=True, participants=('01', '02', '06'))}


def _decimal(text: str, what: str) -> Decimal:
    try:
        value = Decimal(text.strip())
    except InvalidOperation:
        raise ValueError(f'{what} is {text!r}, not a number') from None
    if not value.is_finite():
        raise ValueError(f'{what} is {text!r}, not a finite number')
    return value


def whole_scans(onset: Decimal, duration: Decimal) -> range:
    """The scans whose whole 1.49 s fall inside ``[onset, onset + duration]``, computed in exact decimals."""
    if onset < 0 or duration <= 0:
        raise ValueError(f'malformed bounds: onset {onset} s, duration {duration} s')
    first = onset // TR                 # integer division of Decimal values is exact
    if first * TR < onset:
        first += 1
    end = (onset + duration) // TR
    return range(int(first), max(int(first), int(end)))


def scan_id(participant: str, session: str, run: int, scan: int) -> str:
    return f'{participant}_{session}_run-{run:02d}_scan-{scan:04d}'


def _missing(stim_file: str) -> bool:
    return stim_file.strip().lower() == MISSING_VIDEO


def read_repetitions(path: Path, markers: tuple = ()) -> list:
    """The ``Repetition`` rows of one annotated event file: ``trial`` (the row number in the file), the source
    text of ``stim_file``, the onset and duration as exact decimals (``None`` for a missing video, whose
    times are not used) and ``events``, the ``trial_type`` of each later row up to the next ``Repetition``.
    A row of a type in ``markers`` before the first ``Repetition`` is refused."""
    import pandas as pd
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    absent = [column for column in EVENT_COLUMNS if column not in table.columns]
    if absent:
        raise ValueError(f'{path} has no column {", ".join(absent)}')
    repetitions = []
    for trial, row in table.iterrows():
        if row['trial_type'] != 'Repetition':
            if repetitions:
                repetitions[-1]['events'].append(row['trial_type'].strip())
            elif row['trial_type'].strip() in markers:
                raise ValueError(f'{path} row {trial}: {row["trial_type"]} before the first Repetition')
            continue
        repetitions.append(dict(trial=trial, stim_file=row['stim_file'], events=[], **{
            name: None if _missing(row['stim_file']) else _decimal(row[name], f'{path} row {trial} {name}')
            for name in ('onset', 'duration')}))
    return repetitions


def _video_level(event: dict, participant: str, session: str, run: int, task: str):
    """The video stem and the level of a recorded repetition, whose file name must name this participant, session,
    run and game."""
    name = PurePosixPath(event['stim_file'].strip()).name
    level = re.fullmatch(re.escape(f'{participant}_{session}_task-{task}_run-{run:02d}_level-')
                         + r'(.+?)_rep-[^_]+_recording\.mp4', name)
    if not level:
        raise ValueError(f'{participant} {session} run {run} trial {event["trial"]}: {name} is not a {task} video of '
                         f'{participant} {session} run {run:02d}')
    return name[:-len('.mp4')], level.group(1)


def name_plays(repetitions: list, participant: str, session: str, run: int, task: str) -> dict:
    """``{trial: play}`` for each recorded play (a repetition with a video) of one run: its ``video`` stem, its
    ``level`` (text, from the video name) and its source ``stim_file``. No marker or other event is read."""
    return {event['trial']: dict(zip(('video', 'level'), _video_level(event, participant, session, run, task)),
                                 stim_file=event['stim_file'])
            for event in repetitions if not _missing(event['stim_file'])}


def link_lives(repetitions: list, participant: str, session: str, run: int, task: str) -> dict:
    """``{trial: life}`` for each recorded life (a repetition with a video) of one run: its ``video`` stem, its
    ``level`` (from the video name, which must name this participant, session, run and game), its ``marker`` (its
    one ``LevelStarted`` or ``LevelRestarted`` event), ``completed`` (it has a ``LevelCompleted`` event), its
    ``link`` and its ``start_video``. A start is its own start. A restart is ``linked`` to the start of an
    unbroken chain of lives of its level in the run; a missing video, a completion or a life of another level
    ends the chain, and a restart with no chain is ``unknown`` (no ``start_video``) and starts none."""
    lives, chain = {}, None             # chain: (level, start video) of the lives since the last start
    for event in repetitions:
        if _missing(event['stim_file']):
            chain = None
            continue
        video, level = _video_level(event, participant, session, run, task)
        markers = [kind for kind in event['events'] if kind in (START, RESTART)]
        if len(markers) != 1:
            raise ValueError(f'{participant} {session} run {run} trial {event["trial"]}: {video}.mp4 has the level '
                             f'markers {markers}, not one {START} or {RESTART}')
        if markers[0] == START:
            chain = (level, video)
        elif not chain or chain[0] != level:
            chain = None
        lives[event['trial']] = dict(video=video, level=level, marker=markers[0], completed=DONE in event['events'],
                                     link='start' if markers[0] == START else 'linked' if chain else 'unknown',
                                     start_video=chain[1] if chain else '')
        if DONE in event['events']:
            chain = None
    return lives


def _measured(scans: range, n_scans: int, name: str, limits: dict, participant: str, session: str, run: int,
              where: str):
    """The measured part of ``scans`` of a video in ``limits`` that runs past the scanner limit, and the
    count of the whole scans after the last scan; ``ValueError`` when the run, that count or the requested scans
    differ from ``limits``."""
    limit, unavailable, *requested = limits[(participant, session, run, name)]
    if n_scans != limit:
        raise ValueError(f'{where}: {name} runs past the scanner limit only in a run of the documented {limit} '
                         f'scans, not {n_scans}')
    measured = range(scans.start, max(scans.start, min(scans.stop, n_scans)))
    if len(scans) - len(measured) != unavailable:
        raise ValueError(f'{where}: {name} has {len(scans) - len(measured)} whole scans after the scanner limit, '
                         f'not the {unavailable} of the release event times')
    if requested and scans != requested[0]:
        raise ValueError(f'{where}: {name} requests scans [{scans.start}, {scans.stop}), not the documented '
                         f'[{requested[0].start}, {requested[0].stop})')
    if not measured:
        raise ValueError(f'{where}: {name} has no measured scan before the scanner limit of {limit} scans')
    return measured, unavailable


def align_run(repetitions: list, n_scans: int, participant: str, session: str, run: int, game: Game = None,
              lives: Optional[dict] = None, columns: tuple = LIFE_COLUMNS):
    """``(intervals, exclusions, partial)`` of one run: one interval for each whole scan inside a play video, one
    exclusion for each repetition with no video file or no whole scan, and one partial row for each video in
    the limits of ``game`` (Mario when not given) that runs past the scanner limit; with ``lives`` (from
    ``link_lives`` or ``name_plays``), each interval has the ``columns`` of its life or play. Raises ``ValueError``
    when a scan falls in two videos or when any other video ends after the end of the run (``n_scans * 1.49`` s);
    for a game with plays, also when a video in its limits does not run past the end as documented."""
    intervals, exclusions, partial, owner, game = [], [], [], {}, game or GAMES['mario']
    limits = game.limits
    for event in repetitions:
        where = f'{participant} {session} run {run} trial {event["trial"]}'
        if _missing(event['stim_file']):
            exclusions.append(dict(participant=participant, session=session, run=run, trial=event['trial'],
                                   stim_file=event['stim_file'], reason='missing video file'))
            continue
        name = PurePosixPath(event['stim_file'].strip()).name
        if not name.endswith('.mp4') or name == '.mp4':
            raise ValueError(f'{where}: stim_file {event["stim_file"]!r} is not an .mp4 file name')
        video = name[:-len('.mp4')]
        try:
            scans = whole_scans(event['onset'], event['duration'])
        except ValueError as error:
            raise ValueError(f'{where}: {error}') from None
        past = event['onset'] + event['duration'] > n_scans * TR
        if (past or game.plays) and (participant, session, run, name) in limits:
            scans, unavailable = _measured(scans, n_scans, name, limits, participant, session, run, where)
            partial.append(dict(participant=participant, session=session, run=run, trial=event['trial'],
                                video=video, run_scans=n_scans, intervals=len(scans), unavailable=unavailable))
        elif past:
            raise ValueError(f'{where}: {video} ends at {event["onset"] + event["duration"]} s, after the '
                             f'{n_scans * TR} s of the {n_scans} scans of the run')
        if not scans:
            exclusions.append(dict(participant=participant, session=session, run=run, trial=event['trial'],
                                   stim_file=event['stim_file'], reason='no whole scan inside the video'))
        for video_scan, scan in enumerate(scans):
            if scan in owner:
                raise ValueError(f'{where}: scan {scan} is in {owner[scan]} and in {video}')
            owner[scan] = video
            intervals.append(dict(
                stimulus_id=f'{video}_{video_scan:04d}', participant=participant, session=session, run=run,
                scan=scan, scan_id=scan_id(participant, session, run, scan), trial=event['trial'], video=video,
                video_scan=video_scan, offset=float(scan * TR - event['onset']),
                onset=float(event['onset']), duration=float(event['duration']),
                **{column: lives[event['trial']][column] for column in columns if lives is not None}))
    return intervals, exclusions, partial


def _event_files(folder: Path, participant: str, game: Game) -> dict:
    """``{(session, run): path}`` of the annotated event files of one participant."""
    found = {}
    for path in sorted(folder.glob('ses-*/game_events/*_desc-annotated_events.tsv')):
        match = game.files('events').fullmatch(path.name)
        if not match or match.group(1) != participant or match.group(2) != path.parts[-3]:
            raise ValueError(f'{path}: the name does not match sub-{participant}_<session>_task-{game.task}_run-<run>'
                             '_desc-annotated_events.tsv in its session folder')
        run = (match.group(2), int(match.group(3)))
        if run in found:
            raise ValueError(f'{run[0]} run {run[1]} is in two event files: {found[run]} and {path}')
        found[run] = path
    return found


def package_participant(fmri: Path, gamelogs: Path, participant: str, out: Path, game: Game = None):
    """Write ``sub-XX/ses-NNN.nc`` for each session of one participant, reading one run at a time; return
    its ``(intervals, exclusions, partial, runs, lives)`` rows (``lives``: the lives or plays of the game, if any)."""
    import h5py
    import numpy as np
    import xarray as xr
    game = game or GAMES['mario']
    intervals, exclusions, partial, runs, lives, label = [], [], [], [], [], f'sub-{participant}'
    events = _event_files(gamelogs / f'sub-{participant}', participant, game)
    with h5py.File(fmri, 'r') as source:
        keys = {}
        for key in source.keys():
            match = RUN_KEY.fullmatch(key)
            if not match:
                raise ValueError(f'{fmri}: key {key!r} is not ses-NNN_run-NN')
            run = (match.group(1), int(match.group(2)))
            if run in keys:
                raise ValueError(f'{fmri}: {run[0]} run {run[1]} is in two keys: {keys[run]!r} and {key!r}')
            keys[run] = key
        if not keys:
            raise ValueError(f'{fmri} has no run')
        unmatched = sorted(set(keys) ^ set(events))
        if unmatched:
            raise ValueError(f'sub-{participant}: these runs have fMRI or events but not both: '
                             + ', '.join(f'{session} run {run} ({"fMRI" if (session, run) in keys else "events"})'
                                         for session, run in unmatched))
        for session in sorted({session for session, _ in keys}):
            blocks, coords = [], {name: [] for name in ('participant', 'session', 'run', 'scan', 'scan_id', 'time')}
            for _, run in sorted(item for item in keys if item[0] == session):
                data = source[keys[(session, run)]][()]
                if data.ndim != 2 or data.shape[1] != N_PARCELS:
                    raise ValueError(f'{fmri} {keys[(session, run)]}: shape {data.shape}, not (scans, {N_PARCELS})')
                repetitions = read_repetitions(events[(session, run)], (START, RESTART, DONE) if game.lives else ())
                reader = name_plays if game.plays else link_lives if game.lives else None
                linked = reader(repetitions, label, session, run, game.task) if reader else None
                found, excluded, partly = align_run(repetitions, data.shape[0], label, session, run, game, linked,
                                                    PLAY_COLUMNS if game.plays else LIFE_COLUMNS)
                for trial, life in (linked or {}).items():
                    lives.append(dict(participant=label, session=session, run=run, trial=trial, **life,
                                      intervals=sum(row['trial'] == trial for row in found)))
                intervals += found
                exclusions += excluded
                partial += partly
                runs.append(dict(participant=label, session=session, run=run, scans=data.shape[0]))
                blocks.append(data)
                for name, values in (('participant', [label] * len(data)), ('session', [session] * len(data)),
                                     ('run', [run] * len(data)), ('scan', range(len(data))),
                                     ('scan_id', [scan_id(label, session, run, k) for k in range(len(data))]),
                                     ('time', [float(k * TR) for k in range(len(data))])):
                    coords[name] += list(values)
            array = xr.DataArray(np.concatenate(blocks), dims=('presentation', 'neuroid'), name='bold', coords={
                **{name: ('presentation', np.asarray(values)) for name, values in coords.items()},
                'neuroid_id': ('neuroid', np.arange(N_PARCELS)),     # the source column of each parcel
                'atlas': ('neuroid', np.full(N_PARCELS, 'cneuromod2026'))})
            (out / f'sub-{participant}').mkdir(parents=True, exist_ok=True)
            array.to_netcdf(out / f'sub-{participant}' / f'{session}.nc')
    return intervals, exclusions, partial, runs, lives


def package(source: Path, out: Path, game: str = 'mario') -> None:
    import pandas as pd
    if game not in GAMES:
        raise ValueError(f'{game!r} is not a packaged game: {", ".join(GAMES)}')
    game, fmri = GAMES[game], {}
    for path in sorted((source / game.task / 'fmri').glob('sub-*.h5')):
        match = game.files('fmri').fullmatch(path.name)
        if not match or match.group(1) not in game.participants:
            raise ValueError(f'{path.name} is not the {game.title} time series of participant '
                             f'{", ".join(game.participants)}')
        fmri[match.group(1)] = path
    gamelogs = source / game.task / 'gamelogs'
    orphans = sorted(path.name for path in gamelogs.glob('sub-*') if path.name[len('sub-'):] not in fmri)
    if not fmri or orphans:
        raise FileNotFoundError(f'{source / game.task / "fmri"} has no time series for '
                                + (', '.join(orphans) if orphans else 'any participant'))
    out.mkdir(parents=True, exist_ok=True)
    intervals, exclusions, partial, runs, lives = [], [], [], [], []
    for participant, path in sorted(fmri.items()):
        found, excluded, partly, counted, alive = package_participant(path, gamelogs, participant, out, game)
        intervals, exclusions, partial, runs = intervals + found, exclusions + excluded, partial + partly, runs + counted
        lives += alive          # empty for a game without lives
    trials = {}                         # each video names one repetition
    for row in intervals + (lives if game.plays else []):
        trial = (row['participant'], row['session'], row['run'], row['trial'])
        if trials.setdefault(row['video'], trial) != trial:
            raise ValueError(f'{row["video"]} is the video of two repetitions: {trials[row["video"]]} and {trial}')
    pd.DataFrame(intervals, columns=INTERVAL_COLUMNS + (LIFE_COLUMNS if game.lives else PLAY_COLUMNS if game.plays
                                                        else ())).to_csv(
        out / 'intervals.csv', index=False)
    pd.DataFrame(exclusions, columns=EXCLUSION_COLUMNS).to_csv(out / 'exclusions.csv', index=False)
    pd.DataFrame(partial, columns=PARTIAL_COLUMNS).to_csv(out / 'partial_coverage.csv', index=False)
    pd.DataFrame(runs, columns=('participant', 'session', 'run', 'scans')).to_csv(out / 'runs.csv', index=False)
    links = [life['link'] for life in lives] if game.lives else []
    if game.lives:
        pd.DataFrame(lives, columns=('participant', 'session', 'run', 'trial', 'video', 'level', 'marker', 'completed',
                                     'link', 'start_video', 'intervals')).to_csv(out / 'lives.csv', index=False)
    if game.plays:
        pd.DataFrame(lives, columns=('participant', 'session', 'run', 'trial', 'video', 'level', 'stim_file',
                                     'intervals')).to_csv(out / 'plays.csv', index=False)
    print(f'{len(runs)} runs of {len(fmri)} participants ({", ".join(f"sub-{p}" for p in sorted(fmri))}), '
          f'{sum(row["scans"] for row in runs)} scans, {len(intervals)} video intervals, '
          f'{len(exclusions)} excluded repetitions (exclusions.csv), {len(partial)} videos past the scanner limit '
          f'with {sum(row["unavailable"] for row in partial)} unavailable intervals (partial_coverage.csv)'
          + (f', {len(lives)} lives ({links.count("start")} started, {links.count("linked")} linked restarts, '
             f'{links.count("unknown")} unknown restarts; lives.csv)' if game.lives else '')
          + (f', {len(lives)} plays (plays.csv)' if game.plays else ''))


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--game', choices=sorted(GAMES), default='mario', help='the game to package (default mario)')
    parser.add_argument('--source', type=Path, required=True,
                        help='the root that holds <game>/fmri and <game>/gamelogs')
    parser.add_argument('--out', type=Path, required=True, help='a new folder for the packaged files')
    args = parser.parse_args(argv)
    package(args.source, args.out, args.game)


if __name__ == '__main__':
    main()

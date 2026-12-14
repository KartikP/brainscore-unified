"""Package the Algonauts 2027 Super Mario Bros. fMRI and align each play video to whole scans.

    python -m brainscore.data.algonauts2027.data_packaging.package --source <root> --out <new folder>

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
"""
import argparse
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import List, Optional

TR = Decimal('1.49')                    # seconds per scan
N_PARCELS = 1134                        # columns of the cneuromod2026 parcellation, in source order
PARTICIPANTS = ('01', '02', '03', '05', '06')
MISSING_VIDEO = 'missing file'          # the stim_file text of a repetition whose play video was not saved
FMRI = re.compile(r'sub-(\d+)_task-mario_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries\.h5')
RUN_KEY = re.compile(r'(ses-\d+)_run-(\d+)')
EVENTS = re.compile(r'sub-(\d+)_(ses-\d+)_task-mario_run-(\d+)_desc-annotated_events\.tsv')
EVENT_COLUMNS = ('trial_type', 'onset', 'duration', 'stim_file')
INTERVAL_COLUMNS = ('stimulus_id', 'participant', 'session', 'run', 'scan', 'scan_id', 'trial', 'video',
                    'video_scan', 'offset', 'onset', 'duration')
EXCLUSION_COLUMNS = ('participant', 'session', 'run', 'trial', 'stim_file', 'reason')
PARTIAL_COLUMNS = ('participant', 'session', 'run', 'trial', 'video', 'run_scans', 'intervals', 'unavailable')
# The videos past the scanner limit of 600 scans (894 s): (participant, session, run, video file) -> (scans of the
# run, whole scans after the last scan, from the event times). The release notes name only the first, with 44.
SCANNER_LIMIT = {
    ('sub-05', 'ses-011', 4, 'sub-05_ses-011_task-mario_run-04_level-w8l2_rep-001_recording.mp4'): (600, 45),
    ('sub-05', 'ses-015', 4, 'sub-05_ses-015_task-mario_run-04_level-w8l2_rep-001_recording.mp4'): (600, 1)}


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


def read_repetitions(path: Path) -> list:
    """The ``Repetition`` rows of one annotated event file: ``trial`` (the row number in the file), the source
    text of ``stim_file``, and the onset and duration as exact decimals (``None`` for a missing video, whose
    times are not used)."""
    import pandas as pd
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    absent = [column for column in EVENT_COLUMNS if column not in table.columns]
    if absent:
        raise ValueError(f'{path} has no column {", ".join(absent)}')
    return [dict(trial=trial, stim_file=row['stim_file'], **{
                 name: None if _missing(row['stim_file']) else _decimal(row[name], f'{path} row {trial} {name}')
                 for name in ('onset', 'duration')})
            for trial, row in table.iterrows() if row['trial_type'] == 'Repetition']


def _measured(scans: range, n_scans: int, name: str, participant: str, session: str, run: int, where: str):
    """The measured part of ``scans`` of a video in ``SCANNER_LIMIT`` that runs past the scanner limit, and the
    count of the whole scans after the last scan; ``ValueError`` when the run or that count differs from ``SCANNER_LIMIT``."""
    limit, unavailable = SCANNER_LIMIT[(participant, session, run, name)]
    if n_scans != limit:
        raise ValueError(f'{where}: {name} runs past the scanner limit only in a run of the documented {limit} '
                         f'scans, not {n_scans}')
    measured = range(scans.start, max(scans.start, min(scans.stop, n_scans)))
    if len(scans) - len(measured) != unavailable:
        raise ValueError(f'{where}: {name} has {len(scans) - len(measured)} whole scans after the scanner limit, '
                         f'not the {unavailable} of the release event times')
    if not measured:
        raise ValueError(f'{where}: {name} has no measured scan before the scanner limit of {limit} scans')
    return measured, unavailable


def align_run(repetitions: list, n_scans: int, participant: str, session: str, run: int):
    """``(intervals, exclusions, partial)`` of one run: one interval for each whole scan inside a play video, one
    exclusion for each repetition with no video file or no whole scan, and one partial row for each video in
    ``SCANNER_LIMIT`` that runs past the scanner limit. Raises ``ValueError`` when a scan falls
    in two videos or when any other video ends after the end of the run (``n_scans * 1.49`` s)."""
    intervals, exclusions, partial, owner = [], [], [], {}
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
        if event['onset'] + event['duration'] > n_scans * TR and (participant, session, run, name) in SCANNER_LIMIT:
            scans, unavailable = _measured(scans, n_scans, name, participant, session, run, where)
            partial.append(dict(participant=participant, session=session, run=run, trial=event['trial'],
                                video=video, run_scans=n_scans, intervals=len(scans), unavailable=unavailable))
        elif event['onset'] + event['duration'] > n_scans * TR:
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
                onset=float(event['onset']), duration=float(event['duration'])))
    return intervals, exclusions, partial


def _event_files(folder: Path, participant: str) -> dict:
    """``{(session, run): path}`` of the annotated event files of one participant."""
    found = {}
    for path in sorted(folder.glob('ses-*/game_events/*_desc-annotated_events.tsv')):
        match = EVENTS.fullmatch(path.name)
        if not match or match.group(1) != participant or match.group(2) != path.parts[-3]:
            raise ValueError(f'{path}: the name does not match sub-{participant}_<session>_task-mario_run-<run>'
                             '_desc-annotated_events.tsv in its session folder')
        run = (match.group(2), int(match.group(3)))
        if run in found:
            raise ValueError(f'{run[0]} run {run[1]} is in two event files: {found[run]} and {path}')
        found[run] = path
    return found


def package_participant(fmri: Path, gamelogs: Path, participant: str, out: Path):
    """Write ``sub-XX/ses-NNN.nc`` for each session of one participant, reading one run at a time; return
    its ``(intervals, exclusions, partial, runs)`` rows."""
    import h5py
    import numpy as np
    import xarray as xr
    intervals, exclusions, partial, runs, label = [], [], [], [], f'sub-{participant}'
    events = _event_files(gamelogs / f'sub-{participant}', participant)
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
                found, excluded, partly = align_run(read_repetitions(events[(session, run)]), data.shape[0],
                                                    label, session, run)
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
    return intervals, exclusions, partial, runs


def package(source: Path, out: Path) -> None:
    import pandas as pd
    fmri = {}
    for path in sorted((source / 'mario' / 'fmri').glob('sub-*.h5')):
        match = FMRI.fullmatch(path.name)
        if not match or match.group(1) not in PARTICIPANTS:
            raise ValueError(f'{path.name} is not the Mario time series of participant {", ".join(PARTICIPANTS)}')
        fmri[match.group(1)] = path
    gamelogs = source / 'mario' / 'gamelogs'
    orphans = sorted(path.name for path in gamelogs.glob('sub-*') if path.name[len('sub-'):] not in fmri)
    if not fmri or orphans:
        raise FileNotFoundError(f'{source / "mario" / "fmri"} has no time series for '
                                + (', '.join(orphans) if orphans else 'any participant'))
    out.mkdir(parents=True, exist_ok=True)
    intervals, exclusions, partial, runs = [], [], [], []
    for participant, path in sorted(fmri.items()):
        found, excluded, partly, counted = package_participant(path, gamelogs, participant, out)
        intervals, exclusions, partial, runs = intervals + found, exclusions + excluded, partial + partly, runs + counted
    trials = {}                         # each video names one repetition
    for row in intervals:
        trial = (row['participant'], row['session'], row['run'], row['trial'])
        if trials.setdefault(row['video'], trial) != trial:
            raise ValueError(f'{row["video"]} is the video of two repetitions: {trials[row["video"]]} and {trial}')
    pd.DataFrame(intervals, columns=INTERVAL_COLUMNS).to_csv(out / 'intervals.csv', index=False)
    pd.DataFrame(exclusions, columns=EXCLUSION_COLUMNS).to_csv(out / 'exclusions.csv', index=False)
    pd.DataFrame(partial, columns=PARTIAL_COLUMNS).to_csv(out / 'partial_coverage.csv', index=False)
    pd.DataFrame(runs, columns=('participant', 'session', 'run', 'scans')).to_csv(out / 'runs.csv', index=False)
    print(f'{len(runs)} runs of {len(fmri)} participants ({", ".join(f"sub-{p}" for p in sorted(fmri))}), '
          f'{sum(row["scans"] for row in runs)} scans, {len(intervals)} video intervals, '
          f'{len(exclusions)} excluded repetitions (exclusions.csv), {len(partial)} videos past the scanner limit '
          f'with {sum(row["unavailable"] for row in partial)} unavailable intervals (partial_coverage.csv)')


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--source', type=Path, required=True, help='the root that holds mario/fmri and mario/gamelogs')
    parser.add_argument('--out', type=Path, required=True, help='a new folder for the packaged files')
    args = parser.parse_args(argv)
    package(args.source, args.out)


if __name__ == '__main__':
    main()

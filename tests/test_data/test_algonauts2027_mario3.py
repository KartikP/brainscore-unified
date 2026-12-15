"""The Algonauts 2027 Super Mario Bros. 3 packaging on synthetic fMRI and event files: the identity of runs and
videos, the lives and the links of their restarts, the four documented videos past the scanner limit, the public
command and both loaders. No real data, video or network."""
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore.data.algonauts2027.data_packaging.package import N_PARCELS, package, whole_scans

pytestmark = pytest.mark.unit

FMRI = 'sub-{p}_task-mario3_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries.h5'
START, RESTART, DONE = 'LevelStarted', 'LevelRestarted', 'LevelCompleted'


def video(p, session, run, level='w1l1', rep=0, task='mario3'):
    return f'sub-{p}_{session}_task-{task}_run-{run:02d}_level-{level}_rep-{rep:03d}_recording.mp4'


def life(onset, duration, stim_file, *markers):
    """One ``Repetition`` row and the rows of its events, in file order."""
    return [{'trial_type': 'Repetition', 'onset': onset, 'duration': duration, 'stim_file': stim_file}] + [
        {'trial_type': kind, 'onset': onset, 'duration': '0.0', 'stim_file': 'n/a'} for kind in markers]


def lost(onset='0.0', duration='1.0'):
    return life(onset, duration, 'Missing file')


def make_source(root: Path, runs: dict, parcels: int = N_PARCELS) -> Path:
    """``runs``: ``{(participant, session, run): (scans, [event rows])}``. The value of scan ``i``, column ``j`` of
    the ``k``-th run written is ``(k * 1000 + i) * parcels + j``: every value is distinct and exact in float32."""
    import h5py
    (root / 'mario3' / 'fmri').mkdir(parents=True, exist_ok=True)
    for k, ((p, session, run), (scans, events)) in enumerate(sorted(runs.items())):
        with h5py.File(root / 'mario3' / 'fmri' / FMRI.format(p=p), 'a') as h5:
            h5[f'{session}_run-{run:02d}'] = ((k * 1000 + np.arange(scans)[:, None]) * parcels
                                              + np.arange(parcels)[None, :]).astype(np.float32)
        folder = root / 'mario3' / 'gamelogs' / f'sub-{p}' / session / 'game_events'
        folder.mkdir(parents=True, exist_ok=True)
        rows = [{'trial_type': 'gym-retro_game', 'onset': '0.0', 'duration': '1.0', 'stim_file': 'n/a'}, *events]
        pd.DataFrame(rows, columns=['trial_type', 'onset', 'duration', 'stim_file']).to_csv(
            folder / f'sub-{p}_{session}_task-mario3_run-{run:02d}_desc-annotated_events.tsv', sep='\t', index=False)
    return root


def build(tmp_path, runs, name='out', **kwargs):
    package(make_source(tmp_path / 'source', runs, **kwargs), tmp_path / name, game='mario3')
    return tmp_path / name


def v(level, rep, run=1, session='ses-001', p='01'):
    return video(p, session, run, level=level, rep=rep)


def chains():
    """Two runs of sub-01 with each rule for the link of a restart to its start."""
    return {('01', 'ses-001', 1): (200, [
        *life('1.0', '4.0', v('w1l1', 0), START),               # a short start: two whole scans
        *life('6.0', '12.0', v('w1l1', 1), RESTART),            # linked to that start
        *life('19.0', '12.0', v('w1l1', 2), 'Action/Jump', RESTART),    # still linked
        *lost('32.0', '5.0'),                                   # a lost video: a gap
        *life('38.0', '12.0', v('w1l1', 4), RESTART),           # unknown: no link across a gap
        *life('51.0', '12.0', v('w1l1', 5), RESTART),           # unknown: no start is invented
        *life('64.0', '12.0', v('w1l2', 0), START, DONE),       # a start that completes the level
        *life('77.0', '12.0', v('w1l2', 1), RESTART),           # unknown: after a completion
        *life('90.0', '12.0', v('w1l3', 0), START),
        *life('103.0', '12.0', v('w1l1', 6), RESTART),          # unknown: a change of level
        *life('116.0', '12.0', v('w1l3', 1), RESTART),          # unknown: the level changed in between
        *life('129.0', '0.5', v('w1l4', 0), START),             # no whole scan
        *life('130.0', '12.0', v('w1l4', 1), RESTART)]),        # linked to the start with no scan
        ('01', 'ses-001', 2): (40, [*life('1.0', '12.0', v('w1l4', 2, run=2), RESTART)])}   # unknown: a new run


def test_each_restart_is_linked_only_along_an_unbroken_chain_from_a_start_in_its_run(tmp_path):
    out = build(tmp_path, chains())
    lives = pd.read_csv(out / 'lives.csv', keep_default_na=False)
    assert list(lives.columns) == ['participant', 'session', 'run', 'trial', 'video', 'level', 'marker', 'completed',
                                   'link', 'start_video', 'intervals']
    stem = lambda level, rep, run=1: v(level, rep, run)[:-len('.mp4')]     # noqa: E731
    assert list(lives['video']) == [stem('w1l1', r) for r in (0, 1, 2, 4, 5)] + [
        stem('w1l2', 0), stem('w1l2', 1), stem('w1l3', 0), stem('w1l1', 6), stem('w1l3', 1), stem('w1l4', 0),
        stem('w1l4', 1), stem('w1l4', 2, run=2)]
    assert list(lives['link']) == ['start', 'linked', 'linked', 'unknown', 'unknown', 'start', 'unknown', 'start',
                                   'unknown', 'unknown', 'start', 'linked', 'unknown']
    assert list(lives['start_video']) == [stem('w1l1', 0)] * 3 + ['', '', stem('w1l2', 0), '', stem('w1l3', 0),
                                                                  '', '', stem('w1l4', 0), stem('w1l4', 0), '']
    assert list(lives['marker']) == [START, RESTART, RESTART, RESTART, RESTART, START, RESTART, START, RESTART,
                                     RESTART, START, RESTART, RESTART]
    assert list(lives['completed']) == [False] * 5 + [True] + [False] * 7
    assert list(lives['level']) == ['w1l1'] * 5 + ['w1l2'] * 2 + ['w1l3', 'w1l1', 'w1l3'] + ['w1l4'] * 3
    assert list(lives['intervals']) == [2, 7, 7, 7, 7, 8, 7, 7, 7, 7, 0, 7, 7]
    assert list(lives['trial']) == [1, 3, 5, 9, 11, 13, 16, 18, 20, 22, 24, 26, 1]
    # Every recorded life is kept, also a life with no whole scan; the lost video is an exclusion only.
    exclusions = pd.read_csv(out / 'exclusions.csv')
    assert list(exclusions['reason']) == ['missing video file', 'no whole scan inside the video']
    assert list(exclusions['trial']) == [8, 24]
    intervals = brainscore.load_stimulus_set('Algonauts2027-mario3', 'sub-01', root=out)
    assert list(intervals.columns) == ['stimulus_id', 'participant', 'session', 'run', 'scan', 'scan_id', 'trial',
                                       'video', 'video_scan', 'offset', 'onset', 'duration', 'level', 'marker',
                                       'link', 'start_video']
    assert intervals.identifier == 'Algonauts2027-mario3-sub-01'
    assert len(intervals) == lives['intervals'].sum() == 80
    for _, row in lives.iterrows():         # each video counts its own scans from 0 and keeps its life
        rows = intervals[intervals['video'] == row['video']]
        assert list(rows['video_scan']) == list(range(row['intervals']))
        assert set(zip(rows['level'], rows['marker'], rows['link'], rows['start_video'])) <= {
            (row['level'], row['marker'], row['link'], row['start_video'])}
    assert intervals['scan_id'].is_unique and not intervals.isna().any().any()


@pytest.mark.parametrize('events, match', [
    (life('1.0', '5.0', v('w1l1', 0)), r"has the level markers \[\], not one"),
    (life('1.0', '5.0', v('w1l1', 0), START, RESTART), r"has the level markers \['LevelStarted', 'LevelRestarted'\]"),
    (life('1.0', '5.0', v('w1l1', 0), START, START), 'not one'),
    ([{'trial_type': START, 'onset': '0.5', 'duration': '0.0', 'stim_file': 'n/a'},
      *life('1.0', '5.0', v('w1l1', 0), START)], 'LevelStarted before the first Repetition'),
    (life('1.0', '5.0', video('01', 'ses-001', 1, task='mario'), START),
     'is not a mario3 video of sub-01 ses-001 run 01'),
    (life('1.0', '5.0', v('w1l1', 0, run=2), START), 'is not a mario3 video of sub-01 ses-001 run 01'),
    (life('1.0', '5.0', v('w1l1', 0, session='ses-002'), START), 'is not a mario3 video'),
    (life('1.0', '5.0', v('w1l1', 0, p='02'), START), 'is not a mario3 video'),
    (life('1.0', '5.0', 'sub-01_ses-001_task-mario3_run-01_rep-000_recording.mp4', START), 'is not a mario3 video'),
    (life('1.0', '16.0', v('w1l1', 0), START), 'after the 14.90 s of the 10 scans of the run'),
])
def test_a_life_without_one_marker_or_with_another_identity_or_an_overrun_is_refused(events, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        build(tmp_path, {('01', 'ses-001', 1): (10, events)})


def test_mario_files_and_a_missing_source_are_not_read_as_mario3(tmp_path):
    from tests.test_data.test_algonauts2027 import make_source as make_mario, repetition, video as mario_video
    source = make_mario(tmp_path / 'source', {('01', 'ses-001', 1): (10, [
        repetition('1.0', '5.0', mario_video('01', 'ses-001', 1))])})
    with pytest.raises(FileNotFoundError, match='mario3/fmri has no time series for any participant'):
        package(source, tmp_path / 'out', game='mario3')
    (source / 'mario3' / 'fmri').mkdir(parents=True)
    (source / 'mario' / 'fmri' / 'sub-01_task-mario_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_'
                                 'timeseries.h5').rename(source / 'mario3' / 'fmri' / 'sub-01_task-mario_space-'
                                                         'MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_'
                                                         'timeseries.h5')
    with pytest.raises(ValueError, match='is not the Mario 3 time series of participant'):
        package(source, tmp_path / 'out', game='mario3')
    with pytest.raises(ValueError, match='game'):
        package(source, tmp_path / 'out', game='mariostars')


def test_every_value_parcel_and_scan_round_trips_in_source_order(tmp_path):
    import h5py
    runs = {('01', 'ses-002', 1): (9, life('0.2', '10.0', v('w1l1', 0, session='ses-002'), START)),
            ('01', 'ses-001', 2): (7, life('1.49', '4.47', v('w2l1', 0, run=2), START)),
            ('01', 'ses-001', 1): (5, lost())}
    source = make_source(tmp_path / 'source', runs)
    path = source / 'mario3' / 'fmri' / FMRI.format(p='01')
    with h5py.File(path, 'a') as h5:        # swap two parcels and two scans of one run: the package keeps them so
        data = h5['ses-001_run-02'][()]
        data[:, [0, 5]] = data[:, [5, 0]]
        data[[1, 3]] = data[[3, 1]]
        h5['ses-001_run-02'][...] = data
        expected = np.concatenate([h5[key][()] for key in ('ses-001_run-01', 'ses-001_run-02', 'ses-002_run-01')])
    package(source, tmp_path / 'out', game='mario3')
    scans = brainscore.load_dataset('Algonauts2027-mario3', 'sub-01', root=tmp_path / 'out')
    assert scans.dims == ('presentation', 'neuroid') and scans.dtype == np.float32
    np.testing.assert_array_equal(scans.values, expected)
    assert len(np.unique(scans.values)) == scans.size
    assert list(scans['neuroid_id'].values) == list(range(N_PARCELS))
    assert list(scans['session'].values) == ['ses-001'] * 12 + ['ses-002'] * 9
    assert list(scans['run'].values) == [1] * 5 + [2] * 7 + [1] * 9
    assert list(scans['scan'].values) == [*range(5), *range(7), *range(9)]
    intervals = brainscore.load_stimulus_set('Algonauts2027-mario3', 'sub-01', root=tmp_path / 'out')
    assert list(intervals['scan_id']) == [f'sub-01_ses-001_run-02_scan-{k:04d}' for k in (1, 2, 3)] + [
        f'sub-01_ses-002_run-01_scan-{k:04d}' for k in range(1, 6)]
    rows = scans.values[[list(scans['scan_id'].values).index(name) for name in intervals['scan_id']]]
    np.testing.assert_array_equal(rows[:3], expected[5 + np.array([1, 2, 3])])
    assert list(pd.read_csv(tmp_path / 'out' / 'runs.csv')['scans']) == [5, 7, 9]


# The release names four videos of level w6l5 past the scanner limit of 600 scans: (participant, session, run,
# repetition, onset, duration, the requested scans with the end left out, the measured scans).
PARTIAL = [('01', 'ses-016', 3, 2, '698.987', '243.711', range(470, 632), 130),
           ('01', 'ses-017', 2, 2, '822.647', '108.536', range(553, 624), 47),
           ('02', 'ses-019', 1, 2, '737.318', '172.08', range(495, 610), 105),
           ('05', 'ses-002', 5, 1, '536.255', '361.565', range(360, 602), 240)]


def partial_runs(change=None):
    runs = {}
    for p, session, run, rep, onset, duration, _, _ in PARTIAL:
        values = dict(dict(scans=600, onset=onset, duration=duration, rep=rep), **(change or {}).get((p, session), {}))
        runs[(p, session, run)] = (values['scans'], life(values['onset'], values['duration'], video(
            p, session, run, level='w6l5', rep=values['rep']), START))
    return runs


def test_the_four_documented_videos_past_the_scanner_limit_keep_every_measured_scan(tmp_path, capsys):
    out = build(tmp_path, partial_runs())
    partial = pd.read_csv(out / 'partial_coverage.csv')
    assert list(partial.columns) == ['participant', 'session', 'run', 'trial', 'video', 'run_scans', 'intervals',
                                     'unavailable']
    assert [tuple(row) for row in partial[['participant', 'session', 'run', 'intervals', 'unavailable']].values] == [
        (f'sub-{p}', session, run, measured, len(requested) - measured)
        for p, session, run, _, _, _, requested, measured in PARTIAL]
    assert list(partial['unavailable']) == [32, 24, 10, 2]
    for p, session, run, rep, onset, duration, requested, measured in PARTIAL:
        assert whole_scans(Decimal(onset), Decimal(duration)) == requested
        intervals = brainscore.load_stimulus_set('Algonauts2027-mario3', f'sub-{p}', root=out)
        rows = intervals[intervals['session'] == session]
        assert list(rows['scan']) == list(range(requested.start, 600))
        assert list(rows['video_scan']) == list(range(measured))
        assert list(rows['offset']) == [float(k * Decimal('1.49') - Decimal(onset)) for k in rows['scan']]
        scans = brainscore.load_dataset('Algonauts2027-mario3', f'sub-{p}', root=out)
        assert list(scans['scan'].values).count(599) == len(scans) // 600      # no scan is dropped or padded
    assert pd.read_csv(out / 'exclusions.csv').empty
    printed = capsys.readouterr().out
    assert '4 runs of 3 participants (sub-01, sub-02, sub-05), 2400 scans, 522 video intervals' in printed
    assert '4 videos past the scanner limit with 68 unavailable intervals (partial_coverage.csv), 4 lives' in printed


@pytest.mark.parametrize('change, match', [
    ({('01', 'ses-016'): dict(duration='245.201')}, '33 whole scans after the scanner limit, not the 32'),
    ({('01', 'ses-017'): dict(scans=601)}, 'documented 600 scans, not 601'),
    ({('02', 'ses-019'): dict(rep=3)}, 'after the 894.00 s'),
    # The same 32 unavailable scans with a later start: only the requested bounds tell it.
    ({('01', 'ses-016'): dict(onset='700.477', duration='242.221')}, r'requests scans \[471, 632\), not the '
                                                                     r'documented \[470, 632\)'),
    ({('05', 'ses-002'): dict(duration='363.055')}, '3 whole scans after the scanner limit, not the 2'),
])
def test_a_changed_partial_video_is_refused(change, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        build(tmp_path, partial_runs(change))


def test_mario_limits_do_not_apply_to_mario3(tmp_path):
    runs = {('05', 'ses-011', 4): (600, life('565.905', '395.617', video('05', 'ses-011', 4, level='w8l2', rep=1),
                                             START))}
    with pytest.raises(ValueError, match='after the 894.00 s'):
        build(tmp_path, runs)


def test_the_public_command_builds_into_the_folder_the_loaders_read(tmp_path, monkeypatch, capsys):
    from brainscore.data import package_data
    from brainscore.data.__main__ import main
    from brainscore.data.local import LocalDataMissing
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    with pytest.raises(LocalDataMissing, match='python -m brainscore.data package Algonauts2027-mario3'):
        brainscore.load_dataset('Algonauts2027-mario3', 'sub-01')
    make_source(tmp_path / 'home' / 'sources' / 'algonauts2027-mario3', chains())
    output = package_data('Algonauts2027-mario3')
    assert Path(output) == tmp_path / 'home' / 'algonauts2027-mario3'
    assert len(brainscore.load_dataset('Algonauts2027-mario3', 'sub-01')) == 240
    assert len(brainscore.load_stimulus_set('Algonauts2027-mario3', 'sub-01')) == 80
    assert not (tmp_path / 'home' / 'algonauts2027-mario').exists()
    assert main(['package', 'Algonauts2027-mario3', '--source', str(tmp_path / 'home' / 'sources' / 'algonauts2027-'
                 'mario3'), '--output', str(tmp_path / 'second')]) == 0
    assert '13 lives (4 started, 3 linked restarts, 6 unknown restarts; lives.csv)' in capsys.readouterr().out
    for name in ('intervals.csv', 'lives.csv', 'exclusions.csv', 'partial_coverage.csv', 'runs.csv'):
        assert (tmp_path / 'second' / name).read_bytes() == (Path(output) / name).read_bytes()

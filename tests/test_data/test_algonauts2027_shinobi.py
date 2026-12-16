"""The Algonauts 2027 Shinobi III packaging on synthetic fMRI and event files: the identity of runs, plays and
videos, the one documented video past the end of its run, the public command and both loaders. No real data,
video or network."""
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore.data.algonauts2027.data_packaging.package import N_PARCELS, package, whole_scans

pytestmark = pytest.mark.unit

FMRI = 'sub-{p}_task-{task}_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries.h5'
EVENTS = 'sub-{p}_{session}_task-{task}_run-{run:02d}_desc-annotated_events.tsv'
TEXT = {'level': str, 'stim_file': str, 'video': str, 'session': str, 'participant': str}


def video(p, session, run, level='1', rep=0, task='shinobi'):
    return f'sub-{p}_{session}_task-{task}_run-{run:02d}_level-{level}_rep-{rep:03d}_recording.mp4'


def play(onset, duration, stim_file, *events):
    """One ``Repetition`` row and the rows of its game events, in file order; no level marker."""
    return [{'trial_type': 'Repetition', 'onset': onset, 'duration': duration, 'stim_file': stim_file}] + [
        {'trial_type': kind, 'onset': onset, 'duration': '0.0', 'stim_file': 'n/a'} for kind in events]


def lost(onset='0.0', duration='1.0'):
    return play(onset, duration, 'Missing file')


def make_source(root: Path, runs: dict, task: str = 'shinobi') -> Path:
    """``runs``: ``{(participant, session, run): (scans, [event rows])}``. The value of scan ``i``, column ``j`` of
    the ``k``-th run written is ``(k * 1000 + i) * 1134 + j``: every value is distinct and exact in float32."""
    import h5py
    (root / task / 'fmri').mkdir(parents=True, exist_ok=True)
    for k, ((p, session, run), (scans, events)) in enumerate(sorted(runs.items())):
        with h5py.File(root / task / 'fmri' / FMRI.format(p=p, task=task), 'a') as h5:
            h5[f'{session}_run-{run:02d}'] = ((k * 1000 + np.arange(scans)[:, None]) * N_PARCELS
                                              + np.arange(N_PARCELS)[None, :]).astype(np.float32)
        folder = root / task / 'gamelogs' / f'sub-{p}' / session / 'game_events'
        folder.mkdir(parents=True, exist_ok=True)
        rows = [{'trial_type': 'gym-retro_game', 'onset': '0.0', 'duration': '1.0', 'stim_file': 'n/a'}, *events]
        pd.DataFrame(rows, columns=['trial_type', 'onset', 'duration', 'stim_file']).to_csv(
            folder / EVENTS.format(p=p, session=session, task=task, run=run), sep='\t', index=False)
    return root


def build(tmp_path, runs, name='out'):
    package(make_source(tmp_path / 'source', runs), tmp_path / name, game='shinobi')
    return tmp_path / name


def plays():
    """One run of sub-01 with each kind of play: three levels, a lost video, a short video and game events."""
    return {('01', 'ses-001', 1): (200, [
        *play('1.0', '12.0', f'game_replays/{video("01", "ses-001", 1, "1", 0)}', 'Action/B', 'HealthLoss'),
        *lost('14.0', '5.0'),
        *play('20.0', '1.0', video('01', 'ses-001', 1, '4', 0)),       # no whole scan
        *play('2.98e1', '2.98', video('01', 'ses-001', 1, '4', 1)),    # exact bounds: scans 20 and 21
        *play('40.0', '15.0', video('01', 'ses-001', 1, '5', 0), 'Kill')])}


def test_each_recorded_play_keeps_its_identity_level_and_source_text(tmp_path, capsys):
    out = build(tmp_path, plays())
    stem = lambda level, rep: video('01', 'ses-001', 1, level, rep)[:-len('.mp4')]      # noqa: E731
    table = pd.read_csv(out / 'plays.csv', dtype=TEXT, keep_default_na=False)
    assert list(table.columns) == ['participant', 'session', 'run', 'trial', 'video', 'level', 'stim_file',
                                   'intervals']
    assert list(table['video']) == [stem('1', 0), stem('4', 0), stem('4', 1), stem('5', 0)]
    assert list(table['level']) == ['1', '4', '4', '5']
    assert list(table['trial']) == [1, 5, 6, 7]
    assert list(table['intervals']) == [7, 0, 2, 9]
    assert table['stim_file'][0] == f'game_replays/{stem("1", 0)}.mp4'
    exclusions = pd.read_csv(out / 'exclusions.csv')
    assert list(exclusions['reason']) == ['missing video file', 'no whole scan inside the video']
    assert list(exclusions['trial']) == [4, 5]
    intervals = brainscore.load_stimulus_set('Algonauts2027-shinobi', 'sub-01', root=out)
    assert list(intervals.columns) == ['stimulus_id', 'participant', 'session', 'run', 'scan', 'scan_id', 'trial',
                                       'video', 'video_scan', 'offset', 'onset', 'duration', 'level', 'stim_file']
    assert intervals.identifier == 'Algonauts2027-shinobi-sub-01'
    assert len(intervals) == 18 and not intervals.isna().any().any()
    assert list(intervals['level']) == ['1'] * 7 + ['4'] * 2 + ['5'] * 9
    assert list(intervals['scan']) == [*range(1, 8), 20, 21, *range(27, 36)]
    for _, row in table.iterrows():         # each video counts from 0 and keeps its first six intervals
        rows = intervals[intervals['video'] == row['video']]
        assert list(rows['video_scan']) == list(range(row['intervals']))
        assert set(rows['stim_file']) <= {row['stim_file']}
    onsets = {stem('1', 0): '1.0', stem('4', 1): '29.8', stem('5', 0): '40.0'}
    assert list(intervals['offset']) == [float(k * Decimal('1.49') - Decimal(onsets[name]))
                                         for k, name in zip(intervals['scan'], intervals['video'])]
    assert '4 plays (plays.csv)' in capsys.readouterr().out
    assert not (out / 'lives.csv').exists()


def test_every_value_parcel_and_scan_link_round_trips_in_source_order(tmp_path):
    import h5py
    runs = {('02', 'ses-002', 1): (9, play('0.2', '10.0', video('02', 'ses-002', 1))),
            ('02', 'ses-001', 2): (7, play('1.49', '4.47', video('02', 'ses-001', 2, '4'))),
            ('02', 'ses-001', 1): (5, lost())}
    source = make_source(tmp_path / 'source', runs)
    with h5py.File(source / 'shinobi' / 'fmri' / FMRI.format(p='02', task='shinobi'), 'a') as h5:
        data = h5['ses-001_run-02'][()]     # swap two parcels and two scans of one run: the package keeps them so
        data[:, [0, 5]] = data[:, [5, 0]]
        data[[1, 3]] = data[[3, 1]]
        h5['ses-001_run-02'][...] = data
        expected = np.concatenate([h5[key][()] for key in ('ses-001_run-01', 'ses-001_run-02', 'ses-002_run-01')])
    package(source, tmp_path / 'out', game='shinobi')
    scans = brainscore.load_dataset('Algonauts2027-shinobi', 'sub-02', root=tmp_path / 'out')
    assert scans.dtype == np.float32 and len(np.unique(scans.values)) == scans.size
    np.testing.assert_array_equal(scans.values, expected)
    assert list(scans['neuroid_id'].values) == list(range(N_PARCELS))
    assert list(scans['session'].values) == ['ses-001'] * 12 + ['ses-002'] * 9
    assert list(scans['run'].values) == [1] * 5 + [2] * 7 + [1] * 9
    assert list(scans['scan'].values) == [*range(5), *range(7), *range(9)]
    intervals = brainscore.load_stimulus_set('Algonauts2027-shinobi', 'sub-02', root=tmp_path / 'out')
    position = {name: index for index, name in enumerate(scans['scan_id'].values)}
    rows = [position[name] for name in intervals['scan_id']]        # no lost link
    offsets = [5 + k for k in (1, 2, 3)] + [12 + k for k in range(1, 6)]
    assert rows == offsets                  # no shifted link
    np.testing.assert_array_equal(scans.values[rows], expected[offsets])


def test_a_build_of_all_participants_equals_a_build_of_each(tmp_path):
    runs = {(p, 'ses-001', 1): (30, play('1.0', '20.0', video(p, 'ses-001', 1))) for p in ('01', '02', '06')}
    source = make_source(tmp_path / 'all', runs)
    package(source, tmp_path / 'out', game='shinobi')
    for p in ('01', '02', '06'):
        package(make_source(tmp_path / p, {(p, 'ses-001', 1): runs[(p, 'ses-001', 1)]}), tmp_path / f'out{p}',
                game='shinobi')
    for name in ('intervals.csv', 'plays.csv', 'runs.csv'):
        whole = pd.read_csv(tmp_path / 'out' / name, dtype=TEXT, keep_default_na=False)
        each = pd.concat([pd.read_csv(tmp_path / f'out{p}' / name, dtype=TEXT, keep_default_na=False)
                          for p in ('01', '02', '06')], ignore_index=True)
        pd.testing.assert_frame_equal(whole, each)


# The one Shinobi III video past the end of its run: the source run has 440 scans, not 600.
PARTIAL = ('02', 'ses-013', 2)
PARTIAL_VIDEO = 'sub-02_ses-013_task-shinobi_run-02_level-1_rep-002_recording.mp4'


def partial_runs(scans=440, onset='501.0', duration='158.0', name=PARTIAL_VIDEO, key=PARTIAL):
    return {key: (scans, play(onset, duration, name))}


def test_the_documented_play_past_the_end_of_its_run_keeps_its_103_measured_scans(tmp_path, capsys):
    assert whole_scans(Decimal('501.0'), Decimal('158.0')) == range(337, 442)
    out = build(tmp_path, partial_runs())
    partial = pd.read_csv(out / 'partial_coverage.csv')
    assert [tuple(row) for row in partial[['participant', 'session', 'run', 'video', 'run_scans', 'intervals',
                                            'unavailable']].values] == [
        ('sub-02', 'ses-013', 2, PARTIAL_VIDEO[:-len('.mp4')], 440, 103, 2)]
    intervals = brainscore.load_stimulus_set('Algonauts2027-shinobi', 'sub-02', root=out)
    assert list(intervals['scan']) == list(range(337, 440))
    assert list(intervals['video_scan']) == list(range(103))
    scans = brainscore.load_dataset('Algonauts2027-shinobi', 'sub-02', root=out)
    assert list(scans['scan'].values) == list(range(440))            # no scan is padded or dropped
    assert pd.read_csv(out / 'exclusions.csv').empty
    assert list(pd.read_csv(out / 'plays.csv')['intervals']) == [103]
    assert '1 videos past the scanner limit with 2 unavailable intervals' in capsys.readouterr().out


@pytest.mark.parametrize('change, match', [
    (dict(duration='160.0'), '3 whole scans after the scanner limit, not the 2'),
    (dict(scans=441), 'documented 440 scans, not 441'),
    (dict(scans=600), 'documented 440 scans, not 600'),
    (dict(scans=443), 'documented 440 scans, not 443'),                     # no longer past the end of the run
    (dict(duration='150.0'), '0 whole scans after the scanner limit, not the 2'),     # ends inside the run
    (dict(onset='502.5', duration='156.5'), r'requests scans \[338, 442\), not the documented \[337, 442\)'),
    (dict(name=PARTIAL_VIDEO.replace('rep-002', 'rep-003')), 'after the 655.60 s'),
    (dict(name=video('01', 'ses-013', 2, rep=2), key=('01', 'ses-013', 2)), 'after the 655.60 s'),
])
def test_a_changed_partial_play_or_another_overrun_is_refused(change, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        build(tmp_path, partial_runs(**change))


def _rekey(source, p, old, new):
    import h5py
    with h5py.File(source / 'shinobi' / 'fmri' / FMRI.format(p=p, task='shinobi'), 'a') as h5:
        h5[new] = h5[old][()]
        if new != 'ses-001_run-1':          # that one keeps both keys of the same run
            del h5[old]


@pytest.mark.parametrize('events, match', [
    (play('1.0', '5.0', video('01', 'ses-001', 1, task='mario3')), 'is not a shinobi video of sub-01 ses-001 run 01'),
    (play('1.0', '5.0', video('02', 'ses-001', 1)), 'is not a shinobi video'),
    (play('1.0', '5.0', video('01', 'ses-002', 1)), 'is not a shinobi video'),
    (play('1.0', '5.0', video('01', 'ses-001', 2)), 'is not a shinobi video'),
    (play('1.0', '5.0', 'sub-01_ses-001_task-shinobi_run-01_rep-000_recording.mp4'), 'is not a shinobi video'),
    (play('1.0', '5.0', video('01', 'ses-001', 1)) + play('7.0', '5.0', video('01', 'ses-001', 1)),
     'is the video of two repetitions'),
    (play('1.0', '0.5', video('01', 'ses-001', 1)) + play('7.0', '0.5', video('01', 'ses-001', 1)),
     'is the video of two repetitions'),
    (play('1.0', 'x', video('01', 'ses-001', 1)), 'not a number'),
    (play('1.0', '16.0', video('01', 'ses-001', 1)), 'after the 14.90 s of the 10 scans of the run'),
])
def test_a_play_with_another_identity_bad_bounds_or_an_overrun_is_refused(events, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        build(tmp_path, {('01', 'ses-001', 1): (10, events)})


@pytest.mark.parametrize('new, match', [
    ('ses-001_run-1', 'is in two keys'),                # the same run twice
    ('ses-001_run-01_bold', "is not ses-NNN_run-NN"),
    ('ses-001_run-02', 'have fMRI or events but not both'),
])
def test_a_malformed_or_repeated_run_identity_is_refused(new, match, tmp_path):
    source = make_source(tmp_path / 'source', {('01', 'ses-001', 1): (10, play('1.0', '5.0', video('01', 'ses-001',
                                                                                                    1)))})
    _rekey(source, '01', 'ses-001_run-01', new)
    with pytest.raises(ValueError, match=match):
        package(source, tmp_path / 'out', game='shinobi')


def test_other_participants_and_other_games_are_not_read_as_shinobi(tmp_path):
    with pytest.raises(ValueError, match='is not the Shinobi III time series of participant 01, 02, 06'):
        build(tmp_path, {('03', 'ses-001', 1): (10, play('1.0', '5.0', video('03', 'ses-001', 1)))})
    source = make_source(tmp_path / 'orphan', {('01', 'ses-001', 1): (10, play('1.0', '5.0', video('01', 'ses-001',
                                                                                                    1)))})
    (source / 'shinobi' / 'gamelogs' / 'sub-05').mkdir()
    with pytest.raises(FileNotFoundError, match='has no time series for sub-05'):
        package(source, tmp_path / 'out', game='shinobi')
    mario3 = make_source(tmp_path / 'mario3', {('01', 'ses-001', 1): (10, play('1.0', '5.0', video(
        '01', 'ses-001', 1, task='mario3'), 'LevelStarted'))}, task='mario3')
    with pytest.raises(FileNotFoundError, match='shinobi/fmri has no time series for any participant'):
        package(mario3, tmp_path / 'out', game='shinobi')
    (mario3 / 'shinobi' / 'fmri').mkdir(parents=True)
    (mario3 / 'mario3' / 'fmri' / FMRI.format(p='01', task='mario3')).rename(
        mario3 / 'shinobi' / 'fmri' / FMRI.format(p='01', task='mario3'))
    with pytest.raises(ValueError, match='is not the Shinobi III time series'):
        package(mario3, tmp_path / 'out', game='shinobi')
    with pytest.raises(FileNotFoundError, match='mario3/fmri has no time series'):
        package(make_source(tmp_path / 'shinobi', plays()), tmp_path / 'out', game='mario3')


def test_mario_and_mario3_keep_their_columns_and_limits(tmp_path):
    from tests.test_data.test_algonauts2027 import make_source as make_mario, repetition
    from tests.test_data.test_algonauts2027_mario3 import make_source as make_mario3, life
    package(make_mario(tmp_path / 'mario', {('01', 'ses-001', 1): (10, [repetition('1.0', '5.0', video(
        '01', 'ses-001', 1, 'w1l1', task='mario'))])}), tmp_path / 'outm')
    assert list(pd.read_csv(tmp_path / 'outm' / 'intervals.csv').columns)[-3:] == ['offset', 'onset', 'duration']
    assert not (tmp_path / 'outm' / 'plays.csv').exists()
    name = PARTIAL_VIDEO.replace('shinobi', 'mario3')          # the Shinobi III limit is not a Mario 3 limit
    with pytest.raises(ValueError, match='after the 655.60 s'):
        package(make_mario3(tmp_path / 'mario3', {PARTIAL: (440, life('501.0', '158.0', name, 'LevelStarted'))}),
                tmp_path / 'out3', game='mario3')


def test_the_public_command_builds_into_the_folder_the_loaders_read(tmp_path, monkeypatch, capsys):
    from brainscore.data import package_data
    from brainscore.data.__main__ import main
    from brainscore.data.local import LocalDataMissing
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    with pytest.raises(LocalDataMissing, match='python -m brainscore.data package Algonauts2027-shinobi'):
        brainscore.load_dataset('Algonauts2027-shinobi', 'sub-01')
    runs = {**plays(), ('01', 'ses-002', 1): (20, play('1.0', '10.0', video('01', 'ses-002', 1, '5'))),
            ('01', 'ses-001', 2): (15, lost())}
    make_source(tmp_path / 'home' / 'sources' / 'algonauts2027-shinobi', runs)
    output = package_data('Algonauts2027-shinobi')
    assert Path(output) == tmp_path / 'home' / 'algonauts2027-shinobi'
    scans = brainscore.load_dataset('Algonauts2027-shinobi', 'sub-01')
    assert list(scans['session'].values) == ['ses-001'] * 215 + ['ses-002'] * 20
    assert list(scans['run'].values) == [1] * 200 + [2] * 15 + [1] * 20
    assert list(scans['scan'].values) == [*range(200), *range(15), *range(20)]
    intervals = brainscore.load_stimulus_set('Algonauts2027-shinobi', 'sub-01')
    assert len(intervals) == 24 and list(intervals['session']) == ['ses-001'] * 18 + ['ses-002'] * 6
    assert not any((tmp_path / 'home' / name).exists() for name in ('algonauts2027-mario', 'algonauts2027-mario3'))
    assert main(['package', 'Algonauts2027-shinobi', '--source', str(tmp_path / 'home' / 'sources' / 'algonauts2027-'
                 'shinobi'), '--output', str(tmp_path / 'second')]) == 0
    assert '3 runs of 1 participants (sub-01), 235 scans, 24 video intervals' in capsys.readouterr().out
    for name in ('intervals.csv', 'plays.csv', 'exclusions.csv', 'partial_coverage.csv', 'runs.csv'):
        assert (tmp_path / 'second' / name).read_bytes() == (Path(output) / name).read_bytes()
    assert sorted(p.name for p in (tmp_path / 'second').iterdir()) == [
        'build.json', 'exclusions.csv', 'intervals.csv', 'partial_coverage.csv', 'plays.csv', 'runs.csv', 'sub-01']

"""The Algonauts 2027 Mario packaging on synthetic fMRI and event files: whole-scan alignment, exclusions,
refused inputs and an exact round trip of every column. No real data, video or network."""
import filecmp
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import brainscore
from brainscore.data.algonauts2027.data_packaging.package import N_PARCELS, package, whole_scans

pytestmark = pytest.mark.unit

FMRI = 'sub-{p}_task-mario_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels_timeseries.h5'


def video(p, session, run, level='w1l1', rep=0):
    return f'sub-{p}_{session}_task-mario_run-{run:02d}_level-{level}_rep-{rep:03d}_recording.mp4'


def repetition(onset, duration, stim_file):
    return {'trial_type': 'Repetition', 'onset': onset, 'duration': duration, 'stim_file': stim_file}


def make_source(root: Path, runs: dict, parcels: int = N_PARCELS) -> Path:
    """``runs``: ``{(participant, session, run): (scans, [event rows])}``. Every value is distinct: the value of
    scan ``i``, column ``j`` of the ``k``-th run written is ``(k * 1000 + i) * parcels + j``, exact in float32."""
    import h5py
    (root / 'mario' / 'fmri').mkdir(parents=True, exist_ok=True)
    for k, ((p, session, run), (scans, events)) in enumerate(sorted(runs.items())):
        with h5py.File(root / 'mario' / 'fmri' / FMRI.format(p=p), 'a') as h5:
            h5[f'{session}_run-{run:02d}'] = ((k * 1000 + np.arange(scans)[:, None]) * parcels
                                              + np.arange(parcels)[None, :]).astype(np.float32)
        folder = root / 'mario' / 'gamelogs' / f'sub-{p}' / session / 'game_events'
        folder.mkdir(parents=True, exist_ok=True)
        rows = [{'trial_type': 'gym-retro_game', 'onset': '0.0', 'duration': '1.0', 'stim_file': 'n/a'}] + events
        pd.DataFrame(rows).to_csv(folder / f'sub-{p}_{session}_task-mario_run-{run:02d}_desc-annotated_events.tsv',
                                  sep='\t', index=False)
    return root


def build(tmp_path, runs, name='out', **kwargs):
    package(make_source(tmp_path / 'source', runs, **kwargs), tmp_path / name)
    return tmp_path / name


def test_the_published_example_gives_scans_1_to_53_and_a_first_offset_of_1_477_s(tmp_path):
    assert whole_scans(Decimal('0.013'), Decimal('80.517')) == range(1, 54)
    out = build(tmp_path, {('01', 'ses-001', 1): (60, [repetition('0.013', '80.517', video('01', 'ses-001', 1))])})
    intervals = pd.read_csv(out / 'intervals.csv')
    assert list(intervals['scan']) == list(range(1, 54))
    assert list(intervals['video_scan']) == list(range(53))
    assert intervals['offset'][0] == 1.477
    assert intervals['video'][0] == 'sub-01_ses-001_task-mario_run-01_level-w1l1_rep-000_recording'


@pytest.mark.parametrize('onset, duration, scans', [
    ('2.98', '2.98', range(2, 4)),          # both bounds exactly on a scan boundary: kept
    ('2.97', '2.99', range(2, 4)),          # 2.97 < 2 * 1.49 and 5.96 == 4 * 1.49
    ('2.99', '2.96', range(3, 3)),          # 2.99 to 5.95: no whole scan
    ('0', '5.95', range(0, 3)),             # the last scan (4.47 to 5.96) is incomplete: left out
    ('1.4900000000000000000000000001', '10', range(2, 7)),   # exact decimals, not floats
])
def test_exact_and_fractional_boundaries(onset, duration, scans):
    assert whole_scans(Decimal(onset), Decimal(duration)) == scans


def test_two_videos_in_one_run_keep_all_18_rows_with_their_own_indices(tmp_path):
    first, second = video('01', 'ses-001', 1, rep=0), video('01', 'ses-001', 1, rep=1)
    out = build(tmp_path, {('01', 'ses-001', 1): (40, [
        repetition('1.0', '15.5', first),           # scans 1..10 (16.5 / 1.49 = 11.07)
        repetition('16.5', '13.5', second)])})      # scans 12..19 (30.0 / 1.49 = 20.13)
    intervals = brainscore.load_stimulus_set('Algonauts2027-mario', 'sub-01', root=out)
    assert len(intervals) == 18
    counts = intervals.groupby('video')['video_scan'].agg(['min', 'max', 'count'])
    assert list(counts['count']) == [10, 8] and list(counts['min']) == [0, 0] and list(counts['max']) == [9, 7]
    assert list(intervals['scan']) == list(range(1, 11)) + list(range(12, 20))
    assert intervals['stimulus_id'].is_unique
    # A later score that leaves out the first six scans of each video keeps 4 + 2.
    assert (intervals['video_scan'] >= 6).sum() == 6


def test_a_missing_video_and_a_video_with_no_whole_scan_are_logged_and_not_filled(tmp_path):
    kept = video('01', 'ses-001', 1, rep=2)
    out = build(tmp_path, {('01', 'ses-001', 1): (20, [
        repetition('0.5', '4.0', 'Missing file'), repetition('4.6', '1.0', video('01', 'ses-001', 1, rep=1)),
        repetition('8.0', '4.5', kept)])})
    exclusions = pd.read_csv(out / 'exclusions.csv')
    assert list(exclusions['reason']) == ['missing video file', 'no whole scan inside the video']
    assert list(exclusions['trial']) == [1, 2]
    intervals = pd.read_csv(out / 'intervals.csv')
    assert set(intervals['video']) == {kept[:-len('.mp4')]} and list(intervals['scan']) == [6, 7]
    assert list(pd.read_csv(out / 'runs.csv')['scans']) == [20]


def test_every_value_and_coordinate_round_trips_and_no_scan_is_dropped(tmp_path):
    runs = {('01', 'ses-001', 1): (7, [repetition('1.49', '4.47', video('01', 'ses-001', 1))]),
            ('01', 'ses-001', 2): (11, [repetition('0.2', '10.0', video('01', 'ses-001', 2))]),
            ('01', 'ses-002', 1): (5, []),
            ('02', 'ses-001', 3): (9, [repetition('3.0', '6.0', video('02', 'ses-001', 3))])}
    out = build(tmp_path, runs)
    import h5py
    for p in ('01', '02'):
        scans = brainscore.load_dataset('Algonauts2027-mario', f'sub-{p}', root=out)
        with h5py.File(tmp_path / 'source' / 'mario' / 'fmri' / FMRI.format(p=p)) as h5:
            keys = sorted(h5)
            expected = np.concatenate([h5[key][()] for key in keys])
            lengths = [len(h5[key]) for key in keys]
        assert scans.dims == ('presentation', 'neuroid') and scans.dtype == np.float32
        np.testing.assert_array_equal(scans.values, expected)       # every one of the 1134 columns, in order
        assert list(scans['neuroid_id'].values) == list(range(N_PARCELS))
        assert set(scans['atlas'].values) == {'cneuromod2026'}
        assert len(np.unique(scans.values)) == scans.size
        assert list(scans['participant'].values) == [f'sub-{p}'] * sum(lengths)
        assert list(scans['session'].values) == [key.split('_')[0] for key, n in zip(keys, lengths) for _ in range(n)]
        assert list(scans['run'].values) == [int(key[-2:]) for key, n in zip(keys, lengths) for _ in range(n)]
        assert list(scans['scan'].values) == [k for n in lengths for k in range(n)]
        np.testing.assert_allclose(scans['time'].values, [k * 1.49 for n in lengths for k in range(n)])
        assert scans['scan_id'].to_index().is_unique
        intervals = brainscore.load_stimulus_set('Algonauts2027-mario', f'sub-{p}', root=out)
        assert set(intervals['scan_id']) <= set(scans['scan_id'].values)
    runs_table = pd.read_csv(out / 'runs.csv')
    assert list(runs_table['scans']) == [7, 11, 5, 9]
    intervals = pd.read_csv(out / 'intervals.csv')
    assert list(intervals.columns) == ['stimulus_id', 'participant', 'session', 'run', 'scan', 'scan_id', 'trial',
                                       'video', 'video_scan', 'offset', 'onset', 'duration']
    assert list(intervals['scan']) == [1, 2, 3] + list(range(1, 6)) + [3, 4, 5]
    np.testing.assert_allclose(intervals['offset'], [0.0, 1.49, 2.98, 1.29, 2.78, 4.27, 5.76, 7.25,
                                                     1.47, 2.96, 4.45])
    assert list(intervals['trial']) == [1] * 11 and list(intervals['onset'][:1]) == [1.49]


def test_a_second_build_of_the_same_input_is_identical(tmp_path):
    runs = {('01', 'ses-001', 1): (30, [repetition('0.013', '20.0', video('01', 'ses-001', 1)),
                                        repetition('25.0', '10.0', 'Missing file')])}
    source = make_source(tmp_path / 'source', runs)
    package(source, tmp_path / 'a')
    package(source, tmp_path / 'b')
    for name in ('intervals.csv', 'exclusions.csv', 'runs.csv'):
        assert filecmp.cmp(tmp_path / 'a' / name, tmp_path / 'b' / name, shallow=False)
    xr.testing.assert_identical(xr.load_dataarray(tmp_path / 'a' / 'sub-01' / 'ses-001.nc'),
                                xr.load_dataarray(tmp_path / 'b' / 'sub-01' / 'ses-001.nc'))


@pytest.mark.parametrize('case, match', [
    ('run without events', 'fMRI or events but not both'),
    ('events without run', 'fMRI or events but not both'),
    ('duplicate row', 'scan 1 is in'),
    ('overlapping videos', 'scan 4 is in'),
    ('same video twice', 'the video of two repetitions'),
    ('video after the run', 'after the 14.90 s of the 10 scans of the run'),
    ('negative onset', 'malformed bounds'),
    ('zero duration', 'malformed bounds'),
    ('onset not a number', 'not a number'),
    ('infinite duration', 'not a finite number'),
    ('not a video', 'not an .mp4 file name'),
    ('restricted participant', 'not the Mario time series'),
])
def test_invalid_inputs_are_refused(case, match, tmp_path):
    one = video('01', 'ses-001', 1)
    runs = {('01', 'ses-001', 1): (10, [repetition('1.0', '5.0', one)])}
    source = make_source(tmp_path / 'source', {
        'duplicate row': {('01', 'ses-001', 1): (10, [repetition('1.0', '5.0', one)] * 2)},
        'overlapping videos': {('01', 'ses-001', 1): (10, [repetition('1.0', '7.0', one),
                                                          repetition('5.0', '4.0', video('01', 'ses-001', 1, rep=1))])},
        'same video twice': {('01', 'ses-001', 1): (10, [repetition('1.0', '2.0', one), repetition('5.0', '3.0', one)])},
        'video after the run': {('01', 'ses-001', 1): (10, [repetition('1.0', '16.0', one)])},
        'negative onset': {('01', 'ses-001', 1): (10, [repetition('-0.5', '5.0', one)])},
        'zero duration': {('01', 'ses-001', 1): (10, [repetition('1.0', '0', one)])},
        'onset not a number': {('01', 'ses-001', 1): (10, [repetition('n/a', '5.0', one)])},
        'infinite duration': {('01', 'ses-001', 1): (10, [repetition('1.0', 'inf', one)])},
        'not a video': {('01', 'ses-001', 1): (10, [repetition('1.0', '5.0', 'n/a')])},
        'restricted participant': {('04', 'ses-001', 1): (10, [])},
    }.get(case, runs))
    if case == 'run without events':
        next((source / 'mario' / 'gamelogs').rglob('*.tsv')).unlink()
    if case == 'events without run':
        make_source(tmp_path / 'other', {('01', 'ses-002', 1): (10, [])})
        target = source / 'mario' / 'gamelogs' / 'sub-01' / 'ses-002'
        (tmp_path / 'other' / 'mario' / 'gamelogs' / 'sub-01' / 'ses-002').rename(target)
    with pytest.raises(ValueError, match=match):
        package(source, tmp_path / 'out')


def test_a_run_with_a_wrong_parcel_count_is_refused(tmp_path):
    source = make_source(tmp_path / 'source', {('01', 'ses-001', 1): (10, [])}, parcels=N_PARCELS - 1)
    with pytest.raises(ValueError, match=r'shape \(10, 1133\), not \(scans, 1134\)'):
        package(source, tmp_path / 'out')


def test_event_files_without_time_series_are_refused(tmp_path):
    source = make_source(tmp_path / 'source', {('01', 'ses-001', 1): (10, [])})
    (source / 'mario' / 'gamelogs' / 'sub-02').mkdir()
    with pytest.raises(FileNotFoundError, match='no time series for sub-02'):
        package(source, tmp_path / 'out')


def test_the_loader_names_the_build_command_when_nothing_is_packaged(tmp_path, monkeypatch):
    from brainscore.data.local import LocalDataMissing
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    with pytest.raises(LocalDataMissing, match='python -m brainscore.data package Algonauts2027-mario'):
        brainscore.load_dataset('Algonauts2027-mario', 'sub-01')


DATASETS = ('Algonauts2027-mario', 'Algonauts2027-mario3', 'Algonauts2027-shinobi')


@pytest.mark.parametrize('empty', ['no game folder', 'empty game folder'])
@pytest.mark.parametrize('name', DATASETS)
def test_each_loader_states_missing_prepared_files_as_local_data_missing(name, empty, tmp_path, monkeypatch):
    from brainscore import LoadError
    from brainscore.data.local import LocalDataMissing
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    if empty == 'empty game folder':
        (tmp_path / name.lower()).mkdir()
    for load in (brainscore.load_dataset, brainscore.load_stimulus_set):
        with pytest.raises(LocalDataMissing, match=f'python -m brainscore.data package {name}') as caught:
            load(name, 'sub-01')
        assert isinstance(caught.value, LoadError)
        if empty == 'empty game folder':
            assert str(tmp_path / name.lower()) in str(caught.value)


def test_a_packaged_table_without_the_participant_stays_a_data_error(tmp_path, monkeypatch):
    from brainscore import LoadError
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    (tmp_path / 'algonauts2027-mario').mkdir()
    pd.DataFrame({'participant': ['sub-02'], 'stimulus_id': ['a_0']}).to_csv(
        tmp_path / 'algonauts2027-mario' / 'intervals.csv', index=False)
    with pytest.raises(ValueError, match='has no interval of sub-01') as caught:
        brainscore.load_stimulus_set('Algonauts2027-mario', 'sub-01')
    assert not isinstance(caught.value, (LoadError, FileNotFoundError))


def test_each_local_asset_belongs_to_its_own_registered_benchmark_only(tmp_path, monkeypatch):
    from brainscore.data import local
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    games = {'mario': 'algonauts2027-mario', 'mario3': 'algonauts2027-mario3', 'shinobi': 'algonauts2027-shinobi'}
    for game, asset in games.items():
        assert local.REGISTRY[asset].used_by == [f'Algonauts2027-fMRI-{game}-cortex']
    for game, asset in games.items():
        with pytest.raises(local.LocalDataMissing, match=f'python -m brainscore.data package Algonauts2027-{game}'):
            local.check_benchmark_assets(f'Algonauts2027-fMRI-{game}-cortex')
        (tmp_path / asset).mkdir()
        local.check_benchmark_assets(f'Algonauts2027-fMRI-{game}-cortex')
        for other in set(games) - {game}:
            if not (tmp_path / games[other]).exists():
                with pytest.raises(local.LocalDataMissing):
                    local.check_benchmark_assets(f'Algonauts2027-fMRI-{other}-cortex')


def test_package_data_builds_from_the_source_folder_into_the_folder_the_loaders_read(tmp_path, monkeypatch):
    from brainscore.data import package_data
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    make_source(tmp_path / 'home' / 'sources' / 'algonauts2027',
                {('01', 'ses-001', 1): (60, [repetition('0.013', '80.517', video('01', 'ses-001', 1))])})
    output = package_data('Algonauts2027-mario')
    assert Path(output) == tmp_path / 'home' / 'algonauts2027-mario'
    assert len(brainscore.load_dataset('Algonauts2027-mario', 'sub-01')) == 60
    assert len(brainscore.load_stimulus_set('Algonauts2027-mario', 'sub-01')) == 53


def test_runs_that_differ_only_by_padding_are_refused_and_not_overwritten(tmp_path):
    import h5py
    source = make_source(tmp_path / 'source', {('01', 'ses-001', 1): (10, [])})
    with h5py.File(source / 'mario' / 'fmri' / FMRI.format(p='01'), 'a') as h5:
        h5['ses-001_run-1'] = np.zeros((4, N_PARCELS), np.float32)
    with pytest.raises(ValueError, match="ses-001 run 1 is in two keys: 'ses-001_run-01' and 'ses-001_run-1'"):
        package(source, tmp_path / 'out')
    source = make_source(tmp_path / 'events', {('01', 'ses-001', 1): (10, [])})
    folder = source / 'mario' / 'gamelogs' / 'sub-01' / 'ses-001' / 'game_events'
    (folder / 'sub-01_ses-001_task-mario_run-1_desc-annotated_events.tsv').write_text(
        (folder / 'sub-01_ses-001_task-mario_run-01_desc-annotated_events.tsv').read_text())
    with pytest.raises(ValueError, match='ses-001 run 1 is in two event files'):
        package(source, tmp_path / 'out')


def test_a_time_series_file_with_no_run_is_refused(tmp_path):
    import h5py
    (tmp_path / 'source' / 'mario' / 'fmri').mkdir(parents=True)
    (tmp_path / 'source' / 'mario' / 'gamelogs' / 'sub-01').mkdir(parents=True)
    h5py.File(tmp_path / 'source' / 'mario' / 'fmri' / FMRI.format(p='01'), 'w').close()
    with pytest.raises(ValueError, match='has no run'):
        package(tmp_path / 'source', tmp_path / 'out')
    assert not (tmp_path / 'out' / 'intervals.csv').exists()


@pytest.mark.parametrize('onset, duration, scans', [
    ('1.0', '13.901', None),                # ends at 14.901 s, after the 14.9 s of ten scans: refused
    ('14.9', '0.001', None),                # starts at the end of the run: refused, though it has no whole scan
    ('1.0', '13.9', range(1, 10)),          # ends exactly at the end of the run: kept
    ('1.0', '13.0', range(1, 9)),           # ends inside scan 9: the incomplete last scan is left out
])
def test_a_video_must_end_inside_the_run(onset, duration, scans, tmp_path):
    runs = {('01', 'ses-001', 1): (10, [repetition(onset, duration, video('01', 'ses-001', 1))])}
    if scans is None:
        with pytest.raises(ValueError, match='ends at .* s, after the 14.90 s of the 10 scans of the run'):
            build(tmp_path, runs)
    else:
        assert list(pd.read_csv(build(tmp_path, runs) / 'intervals.csv')['scan']) == list(scans)


def test_an_empty_video_name_is_refused(tmp_path):
    with pytest.raises(ValueError, match='not an .mp4 file name'):
        build(tmp_path, {('01', 'ses-001', 1): (10, [repetition('1.0', '5.0', 'game_replays/.mp4')])})


def test_a_video_stem_that_reads_as_missing_stays_a_name(tmp_path):
    out = build(tmp_path, {('01', 'ses-001', 1): (10, [repetition('1.0', '5.0', 'NA.mp4')])})
    intervals = brainscore.load_stimulus_set('Algonauts2027-mario', 'sub-01', root=out)
    assert list(intervals['video']) == ['NA'] * 3 and intervals['stimulus_id'][0] == 'NA_0000'
    assert not intervals.isna().any().any()


def test_a_missing_video_with_no_times_is_logged_but_a_used_video_with_no_times_is_refused(tmp_path):
    out = build(tmp_path, {('01', 'ses-001', 1): (10, [repetition('n/a', 'n/a', 'Missing File'),
                                                       repetition('1.0', '5.0', video('01', 'ses-001', 1))])})
    exclusions = pd.read_csv(out / 'exclusions.csv')
    assert list(exclusions['trial']) == [1] and list(exclusions['reason']) == ['missing video file']
    assert list(pd.read_csv(out / 'intervals.csv')['scan']) == [1, 2, 3]
    with pytest.raises(ValueError, match='duration'):
        build(tmp_path / 'used', {('01', 'ses-001', 1): (10, [repetition('1.0', 'n/a', video('01', 'ses-001', 1))])})


def test_the_command_line_packages_the_synthetic_source(tmp_path, monkeypatch, capsys):
    from brainscore.data.__main__ import main
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    source = make_source(tmp_path / 'source', {('01', 'ses-001', 1): (60, [
        repetition('0.013', '80.517', video('01', 'ses-001', 1))])})
    assert main(['package', 'Algonauts2027-mario', '--source', str(source), '--output', str(tmp_path / 'out')]) == 0
    assert '1 runs of 1 participants (sub-01), 60 scans, 53 video intervals' in capsys.readouterr().out
    assert len(brainscore.load_stimulus_set('Algonauts2027-mario', 'sub-01', root=tmp_path / 'out')) == 53
    bad = make_source(tmp_path / 'bad', {
        ('01', 'ses-001', 1): (10, [repetition('1.0', '16.0', video('01', 'ses-001', 1))])})
    with pytest.raises(SystemExit) as stopped:
        main(['package', 'Algonauts2027-mario', '--source', str(bad), '--output', str(tmp_path / 'bad-out')])
    assert stopped.value.code == 2 and 'after the 14.90 s of the 10 scans' in capsys.readouterr().err


# The release documents a scanner limit of 600 scans (894 s) and names this video past it. Its event times
# (onset 565.905 s, duration 395.617 s) ask for scans 380 to 644: 220 measured and 45 after the last scan.
LIMITED = 'sub-05_ses-011_task-mario_run-04_level-w8l2_rep-001_recording.mp4'


def limited_run(scans=600, onset='565.905', duration='395.617', stim_file=LIMITED, p='05', session='ses-011', run=4,
                others=()):
    return {(p, session, run): (scans, [*others, repetition(onset, duration, stim_file)])}


def test_the_documented_video_past_the_scanner_limit_keeps_every_measured_scan(tmp_path, capsys):
    assert whole_scans(Decimal('565.905'), Decimal('395.617')) == range(380, 645)     # before the run limit
    out = build(tmp_path, limited_run())
    scans = brainscore.load_dataset('Algonauts2027-mario', 'sub-05', root=out)
    assert scans.shape == (600, N_PARCELS) and len(np.unique(scans.values)) == 600 * N_PARCELS
    assert list(scans['scan'].values) == list(range(600))
    np.testing.assert_array_equal(scans.values, np.arange(600)[:, None] * N_PARCELS + np.arange(N_PARCELS)[None, :])
    intervals = brainscore.load_stimulus_set('Algonauts2027-mario', 'sub-05', root=out)
    assert list(intervals['scan']) == list(range(380, 600)) and list(intervals['video_scan']) == list(range(220))
    assert intervals['offset'][0] == 0.295
    assert list(intervals['offset']) == [float(k * Decimal('1.49') - Decimal('565.905')) for k in range(380, 600)]
    rows = scans.values[[list(scans['scan_id'].values).index(name) for name in intervals['scan_id']]]
    assert rows.shape == (220, N_PARCELS)
    np.testing.assert_array_equal(rows, np.arange(380, 600)[:, None] * N_PARCELS + np.arange(N_PARCELS)[None, :])
    partial = pd.read_csv(out / 'partial_coverage.csv')
    assert partial.to_dict('records') == [dict(
        participant='sub-05', session='ses-011', run=4, trial=1, video=LIMITED[:-len('.mp4')], run_scans=600,
        intervals=220, unavailable=45)]
    assert pd.read_csv(out / 'exclusions.csv').empty and list(pd.read_csv(out / 'runs.csv')['scans']) == [600]
    assert '600 scans, 220 video intervals, 0 excluded repetitions (exclusions.csv), 1 videos past the scanner ' \
           'limit with 45 unavailable intervals (partial_coverage.csv)' in capsys.readouterr().out


def test_the_documented_video_that_ends_at_the_scanner_limit_is_not_partial(tmp_path):
    out = build(tmp_path, limited_run(duration='328.095'))        # ends at exactly 894 s
    assert list(pd.read_csv(out / 'intervals.csv')['scan']) == list(range(380, 600))
    assert pd.read_csv(out / 'partial_coverage.csv').empty


# The full release has one more video past the limit. Its event times (onset 552.607 s, duration 343.000 s, end
# 895.607 s) ask for scans 371 to 600: 229 measured and 1 after the last scan.
LIMITED_2 = 'sub-05_ses-015_task-mario_run-04_level-w8l2_rep-001_recording.mp4'


def second_limited_run(**kwargs):
    return limited_run(**{**dict(onset='552.607', duration='343.000', stim_file=LIMITED_2, session='ses-015'),
                          **kwargs})


def test_both_videos_past_the_scanner_limit_keep_every_measured_scan_in_one_build(tmp_path, capsys):
    assert whole_scans(Decimal('552.607'), Decimal('343.000')) == range(371, 601)     # before the run limit
    out = build(tmp_path, {**limited_run(), **second_limited_run()})
    scans = brainscore.load_dataset('Algonauts2027-mario', 'sub-05', root=out)
    assert scans.shape == (1200, N_PARCELS) and list(scans['scan'].values) == list(range(600)) * 2
    intervals = brainscore.load_stimulus_set('Algonauts2027-mario', 'sub-05', root=out)
    second = intervals[intervals['session'] == 'ses-015'].reset_index(drop=True)
    assert list(second['scan']) == list(range(371, 600)) and list(second['video_scan']) == list(range(229))
    assert second['offset'][0] == 0.183
    assert list(second['offset']) == [float(k * Decimal('1.49') - Decimal('552.607')) for k in range(371, 600)]
    rows = scans.values[[list(scans['scan_id'].values).index(name) for name in second['scan_id']]]
    np.testing.assert_array_equal(rows, (1000 + np.arange(371, 600))[:, None] * N_PARCELS + np.arange(N_PARCELS))
    assert list(intervals[intervals['session'] == 'ses-011']['scan']) == list(range(380, 600))
    assert pd.read_csv(out / 'partial_coverage.csv').to_dict('records') == [dict(
        participant='sub-05', session='ses-011', run=4, trial=1, video=LIMITED[:-len('.mp4')], run_scans=600,
        intervals=220, unavailable=45), dict(
        participant='sub-05', session='ses-015', run=4, trial=1, video=LIMITED_2[:-len('.mp4')], run_scans=600,
        intervals=229, unavailable=1)]
    assert pd.read_csv(out / 'exclusions.csv').empty and list(pd.read_csv(out / 'runs.csv')['scans']) == [600, 600]
    assert '1200 scans, 449 video intervals, 0 excluded repetitions (exclusions.csv), 2 videos past the scanner ' \
           'limit with 46 unavailable intervals (partial_coverage.csv)' in capsys.readouterr().out


@pytest.mark.parametrize('case, kwargs, match', [
    ('other video', dict(stim_file=video('05', 'ses-015', 4, level='w8l2', rep=2)), 'after the 894.00 s'),
    ('fractional overrun', dict(duration='342.000'), '0 whole scans after the scanner limit, not the 1 of the '),
    ('two after the limit', dict(duration='344.500'), '2 whole scans after the scanner limit, not the 1 of the '),
    ('longer run', dict(scans=601), 'documented 600 scans, not 601'),
])
def test_only_the_documented_partial_coverage_of_the_second_video_is_kept(case, kwargs, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        build(tmp_path, second_limited_run(**kwargs))


@pytest.mark.parametrize('case, kwargs, match', [
    ('other video', dict(stim_file=video('05', 'ses-011', 4, level='w8l2', rep=2)), 'after the 894.00 s'),
    ('other video, fractional', dict(stim_file=video('05', 'ses-011', 4), duration='328.096'), 'after the 894.00 s'),
    ('other participant', dict(p='06'), 'after the 894.00 s'),
    ('other session', dict(session='ses-012'), 'after the 894.00 s'),
    ('other run', dict(run=5), 'after the 894.00 s'),
    ('longer run', dict(scans=601), 'documented 600 scans, not 601'),
    ('shorter run', dict(scans=599), 'documented 600 scans, not 599'),
    ('one more interval', dict(duration='397.107'), '46 whole scans after the scanner limit, not the 45 of the '),
    ('one fewer interval', dict(duration='394.127'), '44 whole scans after the scanner limit, not the 45 of the '),
    ('no measured scan', dict(onset='894.00', duration='67.5'), 'no measured scan'),
    ('another overrun', dict(others=[repetition('962.0', '1.0', video('05', 'ses-011', 4))]),
     'ends at 963.0 s, after the 894.00 s'),
    ('overlap', dict(others=[repetition('560.0', '10.0', video('05', 'ses-011', 4))]), 'scan 380 is in'),
])
def test_only_the_documented_partial_coverage_is_kept(case, kwargs, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        build(tmp_path, limited_run(**kwargs))

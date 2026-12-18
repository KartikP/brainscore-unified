"""The three Algonauts 2027 game benchmarks on a tiny synthetic Shinobi III package: fake media, a participate-only
subject and a stub ridge. No real data, no model and no fit."""
import re
import subprocess
import sys
import zlib
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import brainscore
from brainscore.benchmarks import region_score
from brainscore.benchmarks.algonauts2027 import media, scoring, splits
from brainscore.benchmarks.algonauts2027.benchmark import Algonauts2027Game
from brainscore.data.algonauts2027.data_packaging.package import GAMES, INTERVAL_COLUMNS, align_run
from brainscore.data.local import LocalDataMissing
from brainscore_core.contract import Subject
from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import drain_session_inputs, session_stimuli
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from tests.test_benchmarks.test_algonauts2027_media import FakeCodec

GAME, IDENTIFIER = 'shinobi', 'Algonauts2027-fMRI-shinobi-cortex'
SCANS, ONSET, DURATION = 12, '0.5', '16.0'      # scans 1 to 10 of each run are the 10 intervals of its one video
RESPONSES = 4                                   # video_scan 6 to 9 of each video
IDENTIFIERS = ['Algonauts2027-fMRI-mario-cortex', 'Algonauts2027-fMRI-mario3-cortex', IDENTIFIER]
ALPHA = 100.0


def _visits(participant, roles=splits.ROLES):
    return [(role, session) for role in roles for session in splits.visits(GAME, participant, role)]


def _write(root):
    """A package of every visit of the game (one run, one video each) with prepared fake media."""
    package, source, rows = root / 'package', root / 'source', []
    for participant in splits.participants(GAME):
        for _, session in _visits(participant):
            video = f'{participant}_{session}_task-{GAME}_run-01_level-1_rep-000_recording'
            found = align_run([dict(trial=0, stim_file=f'{video}.mp4', events=[], onset=Decimal(ONSET),
                                    duration=Decimal(DURATION))], SCANS, participant, session, 1, GAMES[GAME])[0]
            rows += found
            path = media.source_path(source, GAME, participant, session, video)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(DURATION)
            seed = zlib.crc32(f'{participant}{session}'.encode())
            values = np.random.default_rng(seed).standard_normal((SCANS, scoring.N_PARCELS)).astype(np.float32)
            array = xr.DataArray(values, dims=('presentation', 'neuroid'), name='bold', coords={
                'participant': ('presentation', [participant] * SCANS), 'session': ('presentation', [session] * SCANS),
                'run': ('presentation', np.ones(SCANS, int)), 'scan': ('presentation', np.arange(SCANS)),
                'scan_id': ('presentation', [scoring.scan_id(participant, session, 1, k) for k in range(SCANS)]),
                'time': ('presentation', 1.49 * np.arange(SCANS)), 'neuroid_id': ('neuroid', np.arange(scoring.N_PARCELS))})
            (package / participant).mkdir(parents=True, exist_ok=True)
            array.to_netcdf(package / participant / f'{session}.nc')
    pd.DataFrame(rows, columns=INTERVAL_COLUMNS).to_csv(package / 'intervals.csv', index=False)
    for participant in splits.participants(GAME):
        for role in splits.ROLES:
            media.prepare(source, package, GAME, participant, role, codec=FakeCodec())
    return package


@pytest.fixture(scope='module')
def package(tmp_path_factory):
    return _write(tmp_path_factory.mktemp('algonauts2027'))


@pytest.fixture
def fresh(tmp_path):
    return _write(tmp_path)


class StubRidge:
    def __init__(self, x, y):
        self.alpha_, self.rows = ALPHA, len(x)

    def predict(self, x):
        """The sum of the oldest feature row of the window, for each parcel: the same for any column order."""
        oldest = x[:, :x.shape[1] // scoring.WINDOW].astype(np.float64).sum(axis=1, keepdims=True)
        return oldest + 1e-3 * np.arange(scoring.N_PARCELS)


def stub_fit(monkeypatch) -> list:
    """Replace the ridge fit with ``StubRidge``; return the list of its fits."""
    fits = []
    monkeypatch.setattr(scoring, 'fit_ridge', lambda x, y: fits.append(StubRidge(x, y)) or fits[-1])
    return fits


@pytest.fixture(autouse=True)
def stub_ridge(monkeypatch):
    return stub_fit(monkeypatch)


def features(stimulus_id, width=3):
    """The features of one interval: ``width`` values made from its identifier."""
    return np.random.default_rng(zlib.crc32(stimulus_id.encode())).standard_normal(width).astype(np.float32)


class Player(Subject):
    """Answers ``neural:cortex`` from the identifiers it is shown; ``mode`` changes one thing in its answer."""

    def __init__(self, inputs=('vision:video', 'audio'), mode=None, bins=None, width=3):
        self._in, self.mode, self.bins, self.width = frozenset(inputs), mode, bins, width
        self.shown, self.columns, self.sessions = [], [], []

    identifier = 'player'
    in_channels = property(lambda self: self._in)
    out_channels = property(lambda self: frozenset({'neural:cortex'}))

    def reset(self):
        raise AssertionError('a benchmark never resets its subject')

    def participate(self, session):
        assert session.task is None and list(session.outputs) == ['neural:cortex']
        events = drain_session_inputs(session)
        table = session_stimuli(session, events)
        ids = [str(i) for i in table['stimulus_id']]
        self.shown.append((session.stimuli.identifier, ids))
        self.sessions.append((list(session.stimuli.index), sorted(session.stimuli.stimulus_paths),
                              sorted({event.meta['stimulus_index'] for event in events})))
        self.columns.append(tuple(table.columns))
        width = self.width + (len(self.shown) > 1 and self.mode == 'wider')
        values = np.stack([features(i, width) for i in ids])
        names = [f'unit{n}' for n in range(width)]
        if self.mode == 'renamed' and len(self.shown) > 1:
            names = names[::-1]
        if self.mode == 'nan':
            values[0, 0] = np.nan
        if self.mode == 'shuffled':
            ids, values = ids[::-1], values[::-1]
        if self.mode == 'other-id':
            ids = ids[:-1] + ['sub-01_ses-004_task-shinobi_run-01_level-1_rep-000_recording_0001']
        coords = {'stimulus_id': ('presentation', ids), 'neuroid_id': ('neuroid', names)}
        if self.bins is None:
            response = NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords=coords)
        else:
            spread = np.stack([values - 1, values + 1] if self.bins == 2 else [values], axis=2)
            if self.mode in ('pad', 'pad-reference'):     # the second bin of the first row: a pad, or its first bin
                spread[0, :, 1] = np.nan if self.mode == 'pad' else spread[0, :, 0]
            end = 1490 if self.mode != 'late-bin' else 3000
            response = NeuroidAssembly(spread, dims=['presentation', 'neuroid', 'time_bin'], coords={
                **coords, 'time_bin_start': ('time_bin', [0, 745][:self.bins]),
                'time_bin_end': ('time_bin', [745, end][:self.bins])})
        session.respond(StreamEvent('neural:cortex', response, None, {}))


def expected(package, role):
    """The score from the files by a separate path: the feature sum of the row t - 6 predicts each parcel."""
    intervals = pd.read_csv(package / 'intervals.csv')
    means = []
    for participant in splits.participants(GAME):
        x, y = [], []
        for _, session in _visits(participant, (role,)):
            rows = intervals[(intervals['participant'] == participant) & (intervals['session'] == session)]
            rows = rows.sort_values('video_scan')
            scans = xr.open_dataarray(package / participant / f'{session}.nc').load()
            for t in range(6, len(rows)):
                x.append(features(rows['stimulus_id'].iloc[t - 6]).astype(np.float64).sum())
                y.append(scans.values[rows['scan'].iloc[t]])
        prediction = np.asarray(x, np.float64)[:, None] + 1e-3 * np.arange(scoring.N_PARCELS)
        r = [np.corrcoef(np.asarray(y)[:, p], prediction[:, p])[0, 1] for p in range(scoring.N_PARCELS)]
        means.append(np.mean(r))
    return float(np.mean(means))


def test_the_folder_registers_three_benchmarks_lazily_and_builds_with_no_data(tmp_path, monkeypatch):
    code = ('import sys, brainscore; f = brainscore.benchmark_registry["Algonauts2027-fMRI-mario-cortex"]; '
            'print("brainscore.benchmarks.algonauts2027.benchmark" in sys.modules, "sklearn" in sys.modules)')
    assert subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                          check=True).stdout.split() == ['False', 'False']
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    for identifier in IDENTIFIERS:
        benchmark = brainscore.benchmark_registry[identifier]()
        assert (benchmark.identifier, benchmark.version, benchmark.trial_memory) == (identifier, 1, 'none')
        assert benchmark.requested_output_channels == {'neural:cortex'}
        assert benchmark.required_input_channels == {'vision:video', 'vision:image', 'audio'}
        with pytest.raises(TypeError):
            brainscore.benchmark_registry[identifier](root=tmp_path)
        with pytest.raises(LocalDataMissing):
            benchmark(Player())


@pytest.mark.parametrize('game, identifier', [('zelda', 'Algonauts2027-fMRI-zelda-cortex'), ('mario', IDENTIFIER)])
def test_a_wrong_game_or_identifier_is_refused(game, identifier):
    with pytest.raises(ValueError, match='Algonauts2027-fMRI-<game>-cortex'):
        Algonauts2027Game(game, identifier=identifier)


def test_the_registered_score_fits_on_fit_and_scores_the_test_visits(package, stub_ridge):
    player = Player()
    score = Algonauts2027Game(GAME, identifier=IDENTIFIER, root=package)(player)
    assert float(score) == pytest.approx(expected(package, 'test'), abs=1e-6)
    assert (score.attrs['role'], score.attrs['evaluation'], score.attrs['normalized']) == ('test', 'registered test',
                                                                                           False)
    assert 'leaderboard_eligible' not in score.attrs and np.isnan(float(score.attrs['ceiling']))
    assert score.attrs['participants'] == list(splits.participants(GAME))
    for participant, facts in score.attrs['per_participant'].items():
        fit, test = (len(splits.visits(GAME, participant, role)) for role in ('fit', 'test'))
        rows = score.attrs['unit_scores'].sel(unit=score.attrs['unit_scores']['participant'] == participant)
        assert (facts['alpha'], facts['undefined'], rows.sizes) == (ALPHA, 0, {'fold': 1, 'unit': scoring.N_PARCELS})
        assert list(rows['index'].values) == list(range(scoring.N_PARCELS)) and rows['counted'].values.all()
        assert (facts['n_fit_intervals'], facts['n_fit_responses']) == (10 * fit, RESPONSES * fit)
        assert (facts['n_evaluation_intervals'], facts['n_evaluation_responses']) == (10 * test, RESPONSES * test)
        assert facts['evaluation_sessions'] == list(splits.visits(GAME, participant, 'test'))
    assert [fit.rows for fit in stub_ridge] == [RESPONSES * len(splits.visits(GAME, p, 'fit'))
                                               for p in splits.participants(GAME)]
    assert not {'prediction', 'predictions', 'targets'} & set(score.attrs)
    assert region_score(score) == float(score)        # the number from the table, to the bit
    assert score.attrs['scored_inputs'] == ['vision:video', 'audio'] and score.attrs['input_adaptation'] is None
    assert score.attrs['protocol']['alpha_grid'] == [0.1, 1, 10, 100, 1000, 10000]
    assert score.attrs['versions']['visits'] == 'v1' and score.attrs['feature_width'] == 3
    assert {columns for columns in player.columns} == {('stimulus_id', 'video_path', 'audio_path')}
    names = [name for name, _ in player.shown]
    assert len(set(names)) == len(names) == 2 * len(splits.participants(GAME))
    for name, ids in player.shown:
        participant, role = ids[0].split('_')[0], 'fit' if '-fit-' in name else 'test'
        assert name.startswith(f'Algonauts2027-shinobi-{participant}-{role}-')
        assert name.endswith('-2000-batch0001of0001-video_path-audio_path') and {i.split('_')[1] for i in ids} <= set(
            splits.visits(GAME, participant, role))


def test_validation_reads_no_test_file_and_is_not_the_registered_score(fresh):
    for participant in splits.participants(GAME):
        for session in splits.visits(GAME, participant, 'test'):
            (fresh / participant / f'{session}.nc').unlink()
        media_folder = fresh / 'media' / participant / 'test'
        for path in sorted(media_folder.rglob('*'), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        media_folder.rmdir()
    benchmark, player = Algonauts2027Game(GAME, identifier=IDENTIFIER, root=fresh), Player()
    score = benchmark.validate(player)
    assert float(score) == pytest.approx(expected(fresh, 'validation'), abs=1e-6)
    assert (score.attrs['role'], score.attrs['leaderboard_eligible']) == ('validation', False)
    assert score.attrs['evaluation'] == 'validation: not the registered score'
    assert benchmark.identifier == IDENTIFIER
    shown = {tuple(i.split('_')[:2]) for _, ids in player.shown for i in ids}
    assert not shown & {(p, s) for p in splits.participants(GAME) for s in splits.visits(GAME, p, 'test')}
    with pytest.raises(LocalDataMissing):
        benchmark(Player())


def test_an_image_only_subject_gets_the_middle_frame_and_the_score_records_it(package):
    player = Player(inputs=('vision:image',))
    score = Algonauts2027Game(GAME, identifier=IDENTIFIER, root=package)(player)
    assert {columns for columns in player.columns} == {('stimulus_id', 'image_path')}
    assert score.attrs['scored_inputs'] == ['vision:image']
    assert score.attrs['input_adaptation']['kind'] == 'frames_from_clip'
    assert score.attrs['input_adaptation']['sample_times_ms'] == [745.0]


def test_rows_in_another_order_and_small_batches_give_the_same_score(package):
    whole = float(Algonauts2027Game(GAME, identifier=IDENTIFIER, root=package)(Player()))
    assert float(Algonauts2027Game(GAME, identifier=IDENTIFIER, root=package)(Player(mode='shuffled'))) == whole
    player = Player()
    assert float(Algonauts2027Game(GAME, identifier=IDENTIFIER, root=package, rows_per_session=7)(player)) == whole
    names = [name for name, _ in player.shown]
    assert len(set(names)) == len(names) and any(re.search(r'-7-batch0002of00\d\d-video_path-audio_path$', name)
                                                 for name in names)
    # As in the class before the move: each session has its own row index from 0 and the paths of its rows only.
    for (_, ids), (index, paths, events) in zip(player.shown, player.sessions):
        assert index == events == list(range(len(ids))) and paths == sorted(ids)


@pytest.mark.parametrize('mode, message', [('other-id', 'exactly once'), ('renamed', 'differ in identity'),
                                           ('wider', 'differ in identity'), ('nan', '')])
def test_altered_identifiers_or_units_are_refused(package, mode, message):
    with pytest.raises(ValueError, match=message):
        Algonauts2027Game(GAME, identifier=IDENTIFIER, root=package)(Player(mode=mode))


def test_time_bins_inside_the_scan_are_averaged_and_stated(package):
    benchmark = Algonauts2027Game(GAME, identifier=IDENTIFIER, root=package)
    score = benchmark(Player(bins=2))
    assert score.attrs['time_bins_averaged'] == 2      # float32 mean of the two bins: roundoff only
    assert float(score) == pytest.approx(float(benchmark(Player())), rel=1e-5)
    with pytest.raises(ValueError, match=r'outside the asked time bins \(0 to 1490 ms\)'):
        benchmark(Player(bins=2, mode='late-bin'))


def test_a_pad_time_bin_is_left_out_of_the_mean_as_in_each_voxel_benchmark(package):
    """A bin with every unit NaN (a pad, which core accepts) is left out of the mean (the rule of VoxelBenchmark);
    the class before the move refused such an answer and gave no score."""
    benchmark = Algonauts2027Game(GAME, identifier=IDENTIFIER, root=package)
    padded, reference = benchmark(Player(bins=2, mode='pad')), benchmark(Player(bins=2, mode='pad-reference'))
    assert float(padded) == float(reference) and padded.attrs['time_bins_averaged'] == 2


def test_an_absent_visit_or_interval_is_refused(fresh):
    benchmark = Algonauts2027Game(GAME, identifier=IDENTIFIER, root=fresh)
    first = splits.visits(GAME, 'sub-01', 'validation')[0]
    intervals = pd.read_csv(fresh / 'intervals.csv')
    intervals[~((intervals['participant'] == 'sub-01') & (intervals['session'] == first))].to_csv(
        fresh / 'intervals.csv', index=False)
    with pytest.raises(ValueError, match='no interval of the visits'):
        benchmark.validate(Player())
    path = fresh / 'sub-01' / f'{splits.visits(GAME, "sub-01", "fit")[0]}.nc'
    path.unlink()
    with pytest.raises(LocalDataMissing, match='not packaged') as caught:
        benchmark(Player())
    assert str(path) in str(caught.value) and f'python -m brainscore.data package Algonauts2027-{GAME}' in str(
        caught.value)


@pytest.mark.parametrize('empty', ['no game folder', 'empty game folder'])
@pytest.mark.parametrize('identifier', IDENTIFIERS)
def test_each_registered_benchmark_states_missing_prepared_files_as_local_data_missing(identifier, empty, tmp_path,
                                                                                         monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    dataset = f'Algonauts2027-{identifier.split("-")[2]}'
    if empty == 'empty game folder':
        (tmp_path / dataset.lower()).mkdir()
    benchmark = brainscore.benchmark_registry[identifier]()
    for step in (benchmark, benchmark.validate, lambda subject: benchmark.execution_plan):
        with pytest.raises(LocalDataMissing, match=f'python -m brainscore.data package {dataset}') as caught:
            step(Player())
        assert isinstance(caught.value, brainscore.LoadError)


def _remove_manifest(package, role):
    (package / 'media' / 'sub-01' / role / 'manifest.csv').unlink()


def _remove_one_clip(package, role):
    next((package / 'media' / 'sub-01' / role).rglob('*.mkv')).unlink()


@pytest.mark.parametrize('remove, match', [(_remove_manifest, 'manifest.csv does not exist'),
                                           (_remove_one_clip, '1 video_path files are absent')])
@pytest.mark.parametrize('role', ['fit', 'test'])
def test_missing_prepared_media_name_the_command_that_makes_them(fresh, remove, match, role):
    remove(fresh, role)
    benchmark = Algonauts2027Game(GAME, identifier=IDENTIFIER, root=fresh)
    with pytest.raises(LocalDataMissing, match=match) as caught:
        benchmark(Player())
    text = str(caught.value)
    assert 'python -m brainscore.benchmarks.algonauts2027.media prepare' in text
    assert f'--package {fresh} --game {GAME} --participant sub-01 --role {role}' in text
    if role == 'test':      # validation reads no test media
        assert benchmark.validate(Player()).attrs['role'] == 'validation'
    with pytest.raises(FileNotFoundError, match=match) as plain:     # the media command stays independent
        media.audit(fresh, GAME, 'sub-01', role)
    assert not isinstance(plain.value, brainscore.LoadError)


def test_a_malformed_manifest_stays_a_data_error(fresh):
    path = fresh / 'media' / 'sub-01' / 'fit' / 'manifest.csv'
    pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns='fps').to_csv(path, index=False)
    with pytest.raises(ValueError, match='has no column fps') as caught:
        Algonauts2027Game(GAME, identifier=IDENTIFIER, root=fresh)(Player())
    assert not isinstance(caught.value, (brainscore.LoadError, FileNotFoundError))


def test_the_media_module_imports_no_brainscore_package():
    import ast
    tree = ast.parse(open(media.__file__, encoding='utf-8').read())
    modules = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names} | {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 0}
    assert not {module.split('.')[0] for module in modules} & {'brainscore', 'brainscore_core'}


def test_the_plan_counts_the_largest_participant_and_four_times_the_width(package):
    benchmark = Algonauts2027Game(GAME, identifier=IDENTIFIER, root=package)
    plan = benchmark.execution_plan
    sessions = max(len(splits.visits(GAME, p, 'fit')) + len(splits.visits(GAME, p, 'test'))
                   for p in splits.participants(GAME))
    assert plan.resolved_metric_feature_width(300) == 1200
    assert (plan.n_extraction_presentations, plan.metric_observations) == (10 * sessions, RESPONSES * sessions)
    assert (plan.n_targets, plan.metric_category, plan.runs_ceiling_metric) == (1134, 'ridgecv', False)
    probe = plan.probe_stimuli(Player(inputs=('vision:image', 'audio')))
    assert list(probe.columns) == ['stimulus_id', 'image_path', 'audio_path'] and len(probe) == 1
    assert probe.identifier.startswith('Algonauts2027-shinobi-sub-01-fit-')
    assert probe.identifier.endswith('-image_path-audio_path')

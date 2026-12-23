"""The Algonauts 2027 score and fixed visits on tiny synthetic arrays: no files, no model and no fit on real data."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore.benchmarks.algonauts2027 import scoring, splits
from brainscore.benchmarks.algonauts2027.scoring import (
    N_PARCELS, ParticipantScore, RoleData, aggregate, assemble, pearson_per_parcel, role_intervals,
    score_participant)

# sha256 of the compact JSON of game -> participant -> role -> session numbers, computed from the private selection
# files (phase3c <game>-sessions-v1.json) when the lists were transcribed.
VISITS_SHA256 = '3d51eee7cd9b9b927330924d69d3e681d06c918d9dede92292da9890e23a8daf'
GAME, PERSON = 'shinobi', 'sub-01'      # fit ses-002 005..011, validation ses-003 012, test ses-004 013


def _video(session, run, rep, participant=PERSON, game=GAME):
    return f'{participant}_{session}_task-{game}_run-{run:02d}_level-1_rep-{rep:03d}_recording'


def make_intervals(videos, participant=PERSON):
    """``videos``: (session, run, trial, first scan, intervals); one interval row for each whole scan."""
    rows = []
    for session, run, trial, first, count in videos:
        video = _video(session, run, trial, participant)
        rows += [dict(stimulus_id=f'{video}_{j:04d}', participant=participant, session=session, run=run,
                      scan=first + j, scan_id=scoring.scan_id(participant, session, run, first + j), trial=trial,
                      video=video, video_scan=j, offset=1.0 * j) for j in range(count)]
    return pd.DataFrame(rows)


def all_visits(count=8, participant=PERSON):
    return [(session, 1, 0, 2, count) for role in splits.ROLES
            for session in splits.visits(GAME, participant, role)]


def make_scans(intervals, extra=3):
    """Every scan of each run of ``intervals`` (with ``extra`` scans outside the videos), with the coordinates of a
    packaged session; the value of parcel
    ``p`` of a scan is ``1000 * row + p``."""
    coords = {name: [] for name in ('participant', 'session', 'run', 'scan', 'scan_id')}
    for (participant, session, run), part in intervals.groupby(['participant', 'session', 'run']):
        for scan in range(part['scan'].max() + 1 + extra):
            for name, value in zip(coords, (participant, session, run, scan,
                                            scoring.scan_id(participant, session, run, scan))):
                coords[name].append(value)
    values = (1000.0 * np.arange(len(coords['scan']))[:, None] + np.arange(N_PARCELS)).astype(np.float64)
    return xr.DataArray(values, dims=('presentation', 'neuroid'), coords={
        **{name: ('presentation', np.asarray(value)) for name, value in coords.items()},
        'time': ('presentation', 1.49 * np.asarray(coords['scan'])),
        'neuroid_id': ('neuroid', np.arange(N_PARCELS)), 'atlas': ('neuroid', ['cneuromod2026'] * N_PARCELS)})


def features_of(table, width=2):
    """Feature rows that name their interval: row ``i`` of ``table`` is ``[i, i + 0.5, ...]``."""
    ids = table['stimulus_id'].tolist()
    return (np.arange(len(ids))[:, None] + 0.5 * np.arange(width)).astype(np.float64), ids


def build(intervals, role, scans=None):
    table = role_intervals(intervals, GAME, PERSON, role)
    features, ids = features_of(table)
    return assemble(intervals, make_scans(intervals) if scans is None else scans, features, ids, GAME, PERSON,
                    role)


class TestVisits:
    def test_the_lists_are_the_frozen_selection(self):
        compact = {game: {p: {r: [int(s[4:]) for s in sessions] for r, sessions in roles.items()}
                          for p, roles in people.items()} for game, people in splits.VISITS.items()}
        text = json.dumps(compact, sort_keys=True, separators=(',', ':'))
        assert hashlib.sha256(text.encode()).hexdigest() == VISITS_SHA256
        totals = {game: [sum(len(splits.visits(game, p, role)) for p in splits.participants(game))
                         for role in splits.ROLES] for game in splits.GAMES}
        assert totals == {'mario': [76, 20, 23], 'mario3': [55, 15, 19], 'shinobi': [23, 6, 6]}
        assert sum(map(sum, totals.values())) == 243
        assert [len(splits.participants(game)) for game in splits.GAMES] == [5, 5, 3]

    def test_the_lists_cannot_change(self):
        with pytest.raises(TypeError):
            splits.VISITS['mario']['sub-01']['fit'] = ('ses-004',)

    @pytest.mark.parametrize('change, message', [
        (lambda s: s['shinobi']['sub-01'].update(test=(3, 4)), 'in validation and in test'),
        (lambda s: s['shinobi']['sub-01'].pop('test'), 'roles'),
        (lambda s: s['shinobi'].pop('sub-06'), '2 participants, not 3'),
        (lambda s: s.pop('mario3'), 'the games'),
        (lambda s: s['shinobi']['sub-01'].update(fit=(5, 2)), 'increasing')])
    def test_a_bad_selection_is_refused(self, change, message):
        sessions = {game: {p: {r: tuple(int(s[4:]) for s in v) for r, v in roles.items()}
                           for p, roles in people.items()} for game, people in splits.VISITS.items()}
        change(sessions)
        with pytest.raises(ValueError, match=message):
            splits.validate_visits(sessions)

    @pytest.mark.parametrize('args', [('zelda', PERSON, 'fit'), (GAME, 'sub-03', 'fit'), (GAME, PERSON, 'train')])
    def test_unknown_names_are_refused(self, args):
        with pytest.raises(ValueError, match='is not a'):
            splits.visits(*args)


class TestRows:
    def test_each_role_holds_only_its_visits_in_time_order(self):
        intervals = make_intervals(all_visits()).sample(frac=1, random_state=0)
        for role in splits.ROLES:
            table = role_intervals(intervals, GAME, PERSON, role)
            assert list(dict.fromkeys(table['session'])) == list(splits.visits(GAME, PERSON, role))
            assert table.equals(table.sort_values(['session', 'run', 'trial', 'video_scan']).reset_index(drop=True))

    def test_the_window_is_t_minus_6_to_t_minus_3_oldest_first_and_restarts_in_each_video(self):
        # ses-003 run 1: a video of 9 intervals, one of 6 (too short) and one of 7; ses-012: 8 intervals
        videos = [v for v in all_visits() if v[0] not in ('ses-003', 'ses-012')] + [
            ('ses-003', 1, 0, 1, 9), ('ses-003', 1, 1, 12, 6), ('ses-003', 1, 2, 20, 7), ('ses-012', 2, 0, 0, 8)]
        data = build(make_intervals(videos), 'validation')
        assert data.targets['stimulus_id'].tolist() == [
            f'{_video("ses-003", 1, 0)}_{t:04d}' for t in (6, 7, 8)] + [f'{_video("ses-003", 1, 2)}_0006'] + [
            f'{_video("ses-012", 2, 0)}_{t:04d}' for t in (6, 7)]
        # feature row i is [i, i + 0.5]; rows 0-8 are the first video, 9-14 the short one, 15-21 the third
        assert data.x[0].tolist() == [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]
        assert data.x[2].tolist() == [2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5]
        assert data.x[3].tolist() == [15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5]
        assert data.x.dtype == data.y.dtype == np.float32 and data.y.shape == (6, N_PARCELS)

    def test_rows_are_matched_by_identifier_not_by_position(self):
        intervals = make_intervals(all_visits())
        scans = make_scans(intervals)
        ordered = build(intervals, 'fit', scans)
        table = role_intervals(intervals, GAME, PERSON, 'fit')
        features, ids = features_of(table)
        shuffle = np.random.default_rng(0).permutation(len(ids))
        mixed = assemble(intervals.iloc[::-1], scans.isel(presentation=np.random.default_rng(1).permutation(
            scans.sizes['presentation'])), features[shuffle], [ids[i] for i in shuffle], GAME, PERSON, 'fit')
        assert np.array_equal(ordered.x, mixed.x) and np.array_equal(ordered.y, mixed.y)
        assert ordered.targets.equals(mixed.targets)
        from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
        packaged = assemble(intervals, NeuroidAssembly(scans), features, ids, GAME, PERSON, 'fit')  # load_dataset form
        assert np.array_equal(ordered.y, packaged.y)
        first = ordered.targets.iloc[0]
        row = list(scans['scan_id'].values).index(first['scan_id'])
        assert ordered.y[0].tolist() == (1000.0 * row + np.arange(N_PARCELS)).tolist()

    def test_the_text_dtype_of_pandas_3_gives_the_same_rows(self):
        """pandas 2.3 has that dtype behind an option."""
        expected = build(make_intervals(all_visits()), 'test')
        with pd.option_context('future.infer_string', True):
            intervals = make_intervals(all_visits())
            found = build(intervals, 'test')
            scans = make_scans(intervals)
            scans['session'] = ('presentation', np.full(scans.sizes['presentation'], 'ses-999'))
            with pytest.raises(ValueError, match='differ from the intervals in session'):
                build(intervals, 'test', scans)
        assert isinstance(intervals['session'].dtype, pd.StringDtype)
        assert np.array_equal(found.x, expected.x) and np.array_equal(found.y, expected.y)
        assert found.targets.to_dict('list') == expected.targets.to_dict('list')

    def test_a_measured_end_is_kept_without_padding(self):
        # the last video ends at the last scan of its run: no extra scan exists after it
        intervals = make_intervals(all_visits())
        data = build(intervals, 'test', make_scans(intervals, extra=0))
        assert data.targets.groupby('session')['video_scan'].max().tolist() == [7, 7]


def _bad_interval(column, value, row=80):     # row 80: the first of test visit ses-004
    def change(table):
        table.loc[row, column] = value
        return table
    return change


class TestRefusals:
    @pytest.mark.parametrize('change, message', [
        (lambda t: pd.concat([t, t.iloc[:1]], ignore_index=True), 'duplicate stimulus_id'),
        (lambda t: t.drop(index=83).reset_index(drop=True), 'gap or a repeat'),
        (_bad_interval('session', 'ses-099'), 'have no role'),
        (lambda t: t[t['session'] != 'ses-013'], 'no interval of the visits'),
        (_bad_interval('participant', 'sub-02'), 'one participant at a time'),
        (_bad_interval('scan_id', 'sub-01_ses-002_run-01_scan-0099'), 'do not name'),
        (lambda t: t.assign(video=t['video'].str.replace('shinobi', 'mario'),
                            stimulus_id=t['stimulus_id'].str.replace('shinobi', 'mario')), 'do not name'),
        (lambda t: t.drop(columns='video_scan'), 'no column video_scan')])
    def test_bad_intervals(self, change, message):
        with pytest.raises(ValueError, match=message):
            role_intervals(change(make_intervals(all_visits())), GAME, PERSON, 'test')

    def test_trials_out_of_time_order(self):
        videos = [v for v in all_visits() if v[0] != 'ses-004'] + [('ses-004', 1, 0, 10, 8), ('ses-004', 1, 1, 2, 8)]
        with pytest.raises(ValueError, match='time order'):
            role_intervals(make_intervals(videos), GAME, PERSON, 'test')

    def test_bad_features(self):
        intervals = make_intervals(all_visits())
        table = role_intervals(intervals, GAME, PERSON, 'test')
        features, ids = features_of(table)
        scans = make_scans(intervals)
        for values, names, message in [
                (features[1:], ids[1:], 'absent'), (features, ids[:-1] + [ids[0]], 'duplicate'),
                (np.where(np.arange(len(ids))[:, None] == 3, np.nan, features), ids, 'not finite'),
                (features[:, 0], ids, 'shape')]:
            with pytest.raises(ValueError, match=message):
                assemble(intervals, scans, values, names, GAME, PERSON, 'test')
        with pytest.raises(ValueError, match='of other intervals'):
            assemble(intervals, scans, np.vstack([features, features[:1]]), ids + [ids[0] + 'x'], GAME, PERSON,
                     'test')

    @pytest.mark.parametrize('change, message', [
        (lambda s: s.assign_coords(neuroid_id=('neuroid', np.arange(N_PARCELS)[::-1])), 'neuroid_id 0 to'),
        (lambda s: s.isel(neuroid=slice(0, 10)), 'neuroid_id 0 to'),
        (lambda s: s.where(s['scan'] != 9), 'not finite'),
        (lambda s: s.isel(presentation=(s['scan_id'] != 'sub-01_ses-004_run-01_scan-0009').values), 'no scan'),
        (lambda s: s.assign_coords(run=('presentation', s['run'].values + 1)), 'differ from the intervals in run'),
        (lambda s: s.rename(neuroid='parcel'), 'dimensions')])
    def test_bad_scans(self, change, message):
        intervals = make_intervals(all_visits())
        with pytest.raises(ValueError, match=message):
            build(intervals, 'test', change(make_scans(intervals)))

    def test_only_too_short_videos(self):
        with pytest.raises(ValueError, match='more than 6 intervals'):
            build(make_intervals(all_visits(count=6)), 'test')


class _Spy:
    """Stands in for ``RidgeCV``: records its settings and inputs, fits nothing."""
    seen = {}

    def __init__(self, **kwargs):
        self.seen.update(kwargs=kwargs)
        self.alpha_ = 100.0

    def fit(self, x, y):
        self.seen.update(x=x, y=y)
        return self

    def predict(self, x):
        self.seen.update(predict=x)
        return np.tile(np.arange(len(x), dtype=np.float64)[:, None], (1, N_PARCELS))


class TestFit:
    @pytest.fixture
    def roles(self, monkeypatch):
        import sklearn.linear_model
        monkeypatch.setattr(sklearn.linear_model, 'RidgeCV', _Spy)     # where the encoding factory looks it up
        intervals = make_intervals(all_visits(count=10))
        return build(intervals, 'fit'), build(intervals, 'validation')

    def test_the_kit_ridge_settings(self, roles):
        fit, validation = roles
        result = score_participant(fit, validation)
        kwargs = _Spy.seen['kwargs']
        assert set(kwargs) == {'alphas', 'cv', 'scoring'} and kwargs['scoring'] == 'r2'
        assert kwargs['alphas'] == [0.1, 1, 10, 100, 1000, 10000]
        assert kwargs['cv'].get_n_splits() == 5 and kwargs['cv'].shuffle is False
        assert _Spy.seen['x'].dtype == _Spy.seen['y'].dtype == np.float64
        assert np.array_equal(_Spy.seen['x'], fit.x) and np.array_equal(_Spy.seen['y'], fit.y)
        assert _Spy.seen['predict'] is validation.x
        assert result.alpha == 100.0 and result.targets.equals(validation.targets)
        assert result.r.dtype == np.float32 and result.undefined == 0

    def test_the_evaluation_never_enters_the_fit(self, roles):
        fit, validation = roles
        for first, second in [(validation, fit), (fit, fit), (fit, RoleData(GAME, 'sub-02', 'validation',
                                                                            validation.x, validation.y,
                                                                            validation.targets))]:
            with pytest.raises(ValueError):
                score_participant(first, second)
        mixed = RoleData(GAME, PERSON, 'validation', fit.x, fit.y, fit.targets)
        with pytest.raises(ValueError, match='another role'):
            score_participant(fit, mixed)


def test_the_fit_and_the_memory_plan_use_one_new_ridge_each_time():
    from sklearn.linear_model import RidgeCV
    from brainscore.benchmarks.algonauts2027.benchmark import Algonauts2027Game
    from brainscore.metrics import encoding
    benchmark = Algonauts2027Game(GAME, identifier=f'Algonauts2027-fMRI-{GAME}-cortex')
    planned, again = benchmark._similarity_metric, benchmark._similarity_metric
    assert type(planned) is RidgeCV and planned is not again and not hasattr(planned, 'alpha_')
    assert list(planned.alphas) == scoring.ALPHAS == [0.1, 1, 10, 100, 1000, 10000]
    assert len(planned.alphas) == 6 and 'consecutive_fold_ridgecv' in encoding.__all__
    public, other = encoding.consecutive_fold_ridgecv(scoring.ALPHAS, 5), encoding.consecutive_fold_ridgecv(
        scoring.ALPHAS, 5)
    assert type(public) is RidgeCV and public is not other and not hasattr(public, 'alpha_')
    assert list(public.alphas) == scoring.ALPHAS and public.alphas is not scoring.ALPHAS
    assert planned.get_params()['fit_intercept'] is True and planned.scoring == 'r2'
    assert planned.cv.get_n_splits() == 5 and planned.cv.shuffle is False
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((40, 3)).astype(np.float32), rng.standard_normal((40, 2)).astype(np.float32)
    first, second = scoring.fit_ridge(x, y), scoring.fit_ridge(x, y)
    assert first is not second and first is not planned and first.coef_.dtype == np.float64
    assert list(first.alphas) == list(planned.alphas) and first.alpha_ in scoring.ALPHAS
    assert first.get_params(deep=False).keys() == planned.get_params(deep=False).keys()
    assert {k: v for k, v in first.get_params(deep=False).items() if k != 'cv'} == {
        k: v for k, v in planned.get_params(deep=False).items() if k != 'cv'}


def test_the_rows_build_with_no_brain_score(tmp_path):
    """``scoring.py`` and ``splits.py`` alone in a folder ``algonauts2027/``: import and build the rows."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    folder = tmp_path / 'algonauts2027'
    folder.mkdir()
    (folder / '__init__.py').write_text('')
    for name in ('scoring.py', 'splits.py'):
        shutil.copy(Path(scoring.__file__).parent / name, folder / name)
    code = (f'import sys; sys.path.insert(0, {str(tmp_path)!r}); from algonauts2027 import scoring; '
            'print(sorted(m for m in sys.modules if m.split(".")[0] in ("brainscore", "brainscore_core", '
            '"sklearn")), scoring.ALPHAS, scoring.N_PARCELS)')
    out = subprocess.run([sys.executable, '-I', '-c', code], capture_output=True, text=True,
                         check=True).stdout.split(maxsplit=1)
    assert out[0] == '[]' and out[1].split() == ['[0.1,', '1,', '10,', '100,', '1000,', '10000]', '1134']


def test_an_undefined_r_stays_nan_and_counted():
    y = np.array([[1, 2], [2, 2], [3, 2]], dtype=np.float32)
    r = pearson_per_parcel(y, np.array([[1, 1], [2, 2], [4, 3]], dtype=np.float64))
    assert r.dtype == np.float32 and np.isnan(r[1]) and r[0] == pytest.approx(0.9819805)


def _score(participant, mean_r, role='test'):
    return ParticipantScore(GAME, participant, role, 1.0, np.zeros((1, 1)), np.zeros(1), mean_r, 0, pd.DataFrame())


def test_each_participant_weighs_the_same():
    assert aggregate([_score('sub-01', 0.1), _score('sub-02', 0.2), _score('sub-06', 0.6)]) == pytest.approx(0.3)
    assert np.isnan(aggregate([_score('sub-01', np.nan), _score('sub-02', 0.2), _score('sub-06', 0.6)]))
    for scores in ([_score('sub-01', 0.1), _score('sub-02', 0.2)],
                   [_score('sub-01', 0.1), _score('sub-01', 0.2), _score('sub-06', 0.6)],
                   [_score('sub-01', 0.1), _score('sub-02', 0.2), _score('sub-06', 0.6, 'validation')]):
        with pytest.raises(ValueError):
            aggregate(scores)

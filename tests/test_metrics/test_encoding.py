"""Tests for ``brainscore.metrics.encoding``, the one encoding fit.

Three kinds of test:

- correctness: each solver setting against scikit-learn or the textbook
  closed form, on small data;
- no leak: the rows of a held-out split never reach the fit;
- identity: every benchmark family gives exactly the numbers of the code it
  replaced (``tests/_encoding_reference.py``, copied from commit 97fce99), on
  synthetic data of realistic shape. Equality is ``np.array_equal``, never
  ``allclose``, and the chosen penalties must match too.
"""
from functools import partial

import numpy as np
import pandas as pd
import pytest

from tests import _encoding_reference as old
from brainscore_core.metrics import per_unit_pearson
from brainscore.metrics.encoding import (
    NormalEquations,
    SklearnRidge,
    _fixed,
    cross_validated_r,
    grid_search,
    group_kfold,
    held_out_r,
    penalty_grid,
    random_group_split,
    ridge,
    row_kfold,
    summarize,
)

pytestmark = pytest.mark.unit


def _data(n=120, p=6, k=4, seed=0, offset=3.0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)) + offset
    Y = X @ rng.standard_normal((p, k)) + rng.standard_normal((n, k)) + 10.0
    return X.astype(dtype), Y.astype(dtype)


def _same(a, b):
    """Bit-for-bit equal arrays (NaN equal to NaN), same shape."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    assert np.array_equal(a, b, equal_nan=True)


# -- Correctness -------------------------------------------------------------

class TestSolvers:

    def test_sklearn_ridge_is_sklearn(self):
        from sklearn.linear_model import Ridge
        X, Y = _data()
        pred, chosen = ridge(2.0, SklearnRidge())(X[:90], Y[:90], X[90:])
        _same(pred, Ridge(alpha=2.0).fit(X[:90], Y[:90]).predict(X[90:]))
        assert chosen.shared == (2.0,)

    def test_intercept_matches_sklearn(self):
        from sklearn.linear_model import Ridge
        X, Y = _data()
        pred, _ = ridge(5.0, NormalEquations(centre='both'))(X[:90], Y[:90], X[90:])
        expected = Ridge(alpha=5.0).fit(X[:90], Y[:90]).predict(X[90:])
        np.testing.assert_allclose(pred, expected, rtol=1e-9, atol=1e-9)

    @pytest.mark.parametrize('centre', ['none', 'features'])
    def test_no_intercept_matches_sklearn(self, centre):
        from sklearn.linear_model import Ridge
        X, Y = _data()
        X_train, X_test = X[:90], X[90:]
        if centre == 'features':
            mean = X_train.mean(0)
            X_train, X_test = X_train - mean, X_test - mean
        pred, _ = ridge(5.0, NormalEquations(centre=centre))(X[:90], Y[:90], X[90:])
        expected = Ridge(alpha=5.0, fit_intercept=False).fit(X_train, Y[:90]).predict(X_test)
        np.testing.assert_allclose(pred, expected, rtol=1e-9, atol=1e-9)

    def test_banded_penalty_is_the_textbook_solution(self):
        X, Y = _data(p=7)
        bands = [X[:, :3], X[:, 3:]]
        lam = np.array([1.0] * 3 + [100.0] * 4)
        pred, _ = ridge(grid_search([(1.0, 100.0)], random_group_split),
                        NormalEquations(centre='none'))(
            [b[:90] for b in bands], Y[:90], [b[90:] for b in bands])
        expected = X[90:] @ np.linalg.solve(X[:90].T @ X[:90] + np.diag(lam),
                                            X[:90].T @ Y[:90])
        np.testing.assert_allclose(pred, expected, rtol=1e-9, atol=1e-9)

    @pytest.mark.parametrize('n,p', [(200, 50), (50, 200), (80, 80)])
    def test_shape_aware_is_the_same_estimator(self, n, p):
        X, Y = _data(n=n + 15, p=p, k=40)
        plain = ridge(3.0, NormalEquations(centre='features'))(X[:n], Y[:n], X[n:])[0]
        aware = ridge(3.0, NormalEquations(centre='features', shape_aware=True))(
            X[:n], Y[:n], X[n:])[0]
        np.testing.assert_allclose(aware, plain, rtol=1e-8, atol=1e-8)

    def test_wide_features_take_the_dual_form(self, monkeypatch):
        """Guard the cost: no (p, p) solve when p is much larger than n."""
        X, Y = _data(n=45, p=500, k=3)
        seen, original = [], np.linalg.solve
        monkeypatch.setattr(np.linalg, 'solve',
                            lambda a, b: (seen.append(a.shape), original(a, b))[1])
        ridge(1.0, NormalEquations(centre='features', shape_aware=True))(X[:40], Y[:40], X[40:])
        assert seen == [(40, 40)]

    def test_solve_dtype(self):
        X, Y = _data(dtype=np.float32)
        kept = ridge(1.0, NormalEquations(centre='features', solve_dtype=None))(X, Y, X)[0]
        upcast = ridge(1.0, NormalEquations(centre='features'))(X, Y, X)[0]
        assert kept.dtype == np.float32 and upcast.dtype == np.float64

    def test_sklearn_refuses_a_search(self):
        X, Y = _data()
        with pytest.raises(ValueError, match='one fixed penalty'):
            ridge(grid_search([(1.0,), (10.0,)], random_group_split), SklearnRidge())(X, Y, X)

    def test_unknown_centre(self):
        with pytest.raises(ValueError, match='centre'):
            NormalEquations(centre='targets')


class TestChoosers:

    def test_grid_search_picks_the_best_candidate(self):
        """The chosen penalty is the one with the best mean r on the check rows."""
        from sklearn.linear_model import Ridge
        rng = np.random.default_rng(1)
        X = rng.standard_normal((150, 30))
        Y = X[:, :2] @ rng.standard_normal((2, 5)) + 2.0 * rng.standard_normal((150, 5))
        grid = [(a,) for a in (1e-3, 1.0, 1e2, 1e4)]
        split = partial(random_group_split, fraction=0.3, seed=4)
        chosen = grid_search(grid, split)(NormalEquations(), [X], Y, None)
        (fit_rows, check_rows), = split(np.arange(150))
        means = [np.mean(per_unit_pearson(
            Y[check_rows], Ridge(alpha=a).fit(X[fit_rows], Y[fit_rows]).predict(X[check_rows])))
            for (a,) in grid]
        assert chosen.shared == grid[int(np.argmax(means))]

    def test_per_target_choice(self):
        """A noisy target takes a stronger penalty than a clean one."""
        rng = np.random.default_rng(2)
        groups = np.repeat(np.arange(10), 20)
        X = rng.standard_normal((200, 40))
        clean = X[:, :5].sum(1)
        noisy = 0.2 * X[:, 5] + 5.0 * rng.standard_normal(200)
        Y = np.stack([clean, noisy], axis=1)
        grid = [(a,) for a in (1e-2, 1e1, 1e4)]
        chosen = grid_search(grid, partial(group_kfold, n_splits=4), per_target=True)(
            NormalEquations(), [X], Y, groups)
        alphas = chosen.per_target()[:, 0]
        assert alphas[1] > alphas[0]
        with pytest.raises(ValueError, match='not one'):
            chosen.shared

    def test_constant_target_zero_or_skip(self):
        X, Y = _data(k=1)
        both = np.concatenate([Y, np.full_like(Y, 7.0)], axis=1)
        grid = [(a,) for a in (1e-2, 1.0, 1e2, 1e4)]
        for undefined in ('zero', 'skip'):
            choose = grid_search(grid, random_group_split, undefined_r=undefined)
            alone = choose(NormalEquations(), [X], Y, None).shared
            assert choose(NormalEquations(), [X], both, None).shared == alone

    def test_fixed(self):
        chosen = _fixed(3.0)(None, [np.zeros((4, 2)), np.zeros((4, 1))], np.zeros((4, 5)), None)
        assert chosen.shared == (3.0, 3.0)
        _same(chosen.per_target(), np.full((5, 2), 3.0))

    def test_penalty_grid(self):
        grid = [10.0 ** e for e in range(-2, 9)]
        assert len(penalty_grid(grid, 1, 60)) == 11
        assert penalty_grid(grid, 2) == list(__import__('itertools').product(grid, repeat=2))
        tuples = penalty_grid(grid, 4, 60, 0)
        assert len(tuples) == 60 and tuples == penalty_grid(grid, 4, 60, 0)
        assert all((a,) * 4 in tuples for a in grid)

    @pytest.mark.parametrize('values, n_bands, n_candidates, words', [
        (np.array([1.0, 1.0, 2.0]), 2, 5, r'distinct penalty values.* got \[1\.0, 1\.0, 2\.0\]'),  # 4 distinct tuples: a draw for 5 never ends
        ([], 2, None, r'distinct penalty values.* got \[\]'),
        ([1.0, 2.0], 0, None, 'n_bands'),
        ([1.0, 2.0], 2, 0, 'n_candidates'),
    ])
    def test_penalty_grid_refuses_a_grid_it_cannot_give(self, values, n_bands, n_candidates, words):
        with pytest.raises(ValueError, match=words):
            penalty_grid(values, n_bands, n_candidates)


class TestSplits:

    def test_group_kfold_keeps_groups_together_and_covers_each_row_once(self):
        groups = np.repeat([f's{i}' for i in range(10)], 7)
        counts = np.zeros(len(groups), dtype=int)
        for train, test in group_kfold(groups, n_splits=5):
            assert not set(groups[train]) & set(groups[test])
            counts += test
        assert (counts == 1).all()
        assert len(list(group_kfold(groups, n_splits=5, n_used=1))) == 1

    @pytest.mark.parametrize('dtype', [float, object])
    def test_group_kfold_refuses_a_nan_group_label(self, dtype):
        groups = np.array([np.nan, 1.0, 1.0, 2.0, 2.0, 3.0], dtype=dtype)
        with pytest.raises(ValueError, match='group label is missing'):
            next(group_kfold(groups, n_splits=2))

    @pytest.mark.parametrize('missing', [None, pd.NA])
    def test_group_kfold_refuses_a_none_group_label(self, missing):
        groups = np.array([missing, 'a', 'a', 'b', 'b', 'c'], dtype=object)
        with pytest.raises(ValueError, match='group label is missing'):
            next(group_kfold(groups, n_splits=2))

    def test_row_kfold_is_sklearn(self):
        from sklearn.model_selection import KFold
        expected = KFold(4, shuffle=True, random_state=7).split(np.arange(12))
        for (a, b), (c, d) in zip(row_kfold(12, 4, 7), expected):
            _same(a, c)
            _same(b, d)

    def test_random_group_split_holds_out_whole_groups(self):
        groups = np.repeat(np.arange(8), 5)
        (fit, check), = random_group_split(groups, fraction=0.25, seed=3)
        assert len(set(groups[check])) == 2
        assert not set(groups[fit]) & set(groups[check])


class TestNoLeak:

    def test_held_out_targets_never_reach_the_fit(self):
        X, Y = _data(n=100)
        groups = np.repeat(np.arange(10), 10)
        folds = list(group_kfold(groups, n_splits=5))
        fit = ridge(grid_search([(1.0,), (100.0,)], partial(group_kfold, n_splits=4)),
                    NormalEquations())

        def run(targets):
            seen = []

            def capturing(*args):
                predictions, chosen = fit(*args)
                seen.append(predictions)
                return predictions, chosen
            cross_validated_r(X, targets, folds, capturing, groups=groups)
            return seen

        changed = Y.copy()
        changed[folds[0][1]] = 1e6 * np.random.default_rng(9).standard_normal(
            (int(folds[0][1].sum()), Y.shape[1]))
        _same(run(Y)[0], run(changed)[0])

    def test_the_inner_split_sees_only_training_groups(self):
        X, Y = _data(n=100)
        groups = np.repeat(np.arange(10), 10)
        seen = []

        def split(train_groups):
            pairs = list(group_kfold(train_groups, n_splits=4))
            for fit_rows, check_rows in pairs:
                assert not set(train_groups[fit_rows]) & set(train_groups[check_rows])
            seen.append(set(train_groups))
            return pairs

        folds = list(group_kfold(groups, n_splits=5))
        cross_validated_r(X, Y, folds, ridge(grid_search([(1.0,)], split), NormalEquations()),
                          groups=groups)
        for (train, test), train_groups in zip(folds, seen):
            assert train_groups == set(groups[train])
            assert not train_groups & set(groups[test])


class TestScores:

    def test_rows_without_a_prediction_are_left_out(self):
        rng = np.random.default_rng(3)
        Y = rng.standard_normal((20, 4))
        P = Y.copy()
        P[:5] = np.nan
        np.testing.assert_allclose(held_out_r(Y, P), np.ones(4))
        assert np.isnan(held_out_r(Y, np.full_like(Y, np.nan))).all()

    def test_summarize_drops_nan(self):
        finite, median, mean = summarize(np.array([1.0, np.nan, 0.5]))
        _same(finite, [1.0, 0.5])
        assert (median, mean) == (0.75, 0.75)

    def test_summarize_drops_infinite_values_and_keeps_every_finite_one(self):
        finite, median, mean = summarize(np.array([np.inf, 1.0, np.nan, -np.inf, 0.5]))
        _same(finite, [1.0, 0.5])
        assert (median, mean) == (0.75, 0.75)
        r = np.random.default_rng(0).uniform(-1, 1, 1000)
        r[::7] = np.nan
        finite, median, mean = summarize(r)
        _same(finite, r[~np.isnan(r)])
        assert (median, mean) == (float(np.median(r[~np.isnan(r)])), float(np.mean(r[~np.isnan(r)])))


# -- Identity with the replaced code -----------------------------------------

def _neural(n, k, seed, fortran=False, dtype=np.float64):
    rng = np.random.default_rng(seed)
    Y = rng.standard_normal((n, k)).astype(dtype)
    return np.asfortranarray(Y) if fortran else Y


class TestIdentityLahnerGLM:
    """``Lahner2024-fMRI-naturalistic`` and ``-visualROI``: scikit-learn ridge,
    penalty 1, 5 shuffled folds over videos."""

    @pytest.mark.parametrize('fortran', [False, True])
    @pytest.mark.parametrize('dtype', [np.float32, np.float64])
    def test_kfold_ridge(self, fortran, dtype):
        rng = np.random.default_rng(0)
        features = rng.standard_normal((205, 48)).astype(dtype)
        neural = _neural(205, 700, 1, fortran=fortran, dtype=dtype)
        # The whole-cortex variant takes the transposed assembly as it is (F order).
        neural[:, 3] = 2.0                       # a constant voxel
        ref_r, ref_median, ref_mean = old.lahner_glm_score(features, neural)
        r, _ = cross_validated_r(features, neural, row_kfold(len(features), n_splits=5,
                                                             random_state=0),
                                 ridge(1.0, SklearnRidge()))
        finite, median, mean = summarize(r)
        _same(finite, ref_r)
        assert (median, mean) == (ref_median, ref_mean)

    def test_split_half_pearson(self):
        rng = np.random.default_rng(2)
        A, B = rng.standard_normal((300, 500)), rng.standard_normal((300, 500))
        A[:, 7] = 1.0
        _same(np.nan_to_num(per_unit_pearson(A, B), nan=0.0), old.lahner_split_half_pearson(A, B))


def _tr_data(n_runs=20, per_run=60, n_feat=48, n_vox=4500, n_participants=4, seed=4):
    rng = np.random.default_rng(seed)
    n = n_runs * per_run
    X = rng.standard_normal((n, n_feat)).astype(np.float32)
    Y = (X[:, :4] @ rng.standard_normal((4, n_vox))
         + 3.0 * rng.standard_normal((n, n_vox))).astype(np.float32)
    run_idx = np.repeat(np.arange(n_runs), per_run).astype(np.int32)
    participants = np.repeat([f'p{i}' for i in range(n_participants)],
                             n // n_participants).astype(object)
    return X, Y, run_idx, participants


def _rows_of(X, run_idx):
    """``features_for`` of a fixed design: the rows of the scope runs."""
    return lambda train_runs, scope_runs: X[np.isin(run_idx, scope_runs)]


class TestIdentityLahnerTimeResolved:
    """``Lahner2024BOLDMoments_timeresolved`` (not registered): scikit-learn ridge at
    penalty 1, voxel batches of 2000, through the two fold rules."""

    def test_run_blocks(self):
        from brainscore.benchmarks.lahner2024.benchmark_timeresolved import RunBlocks
        X, Y, run_idx, participants = _tr_data()
        new = RunBlocks(4).per_voxel_r(_rows_of(X, run_idx), Y, run_idx, participants)
        _same(new, old.tr_cross_validated_ridge(X, Y, run_idx, n_held_out=4))
        assert new.dtype == np.float32

    def test_run_blocks_within_participant(self):
        from brainscore.benchmarks.lahner2024.benchmark_timeresolved import ParticipantRunBlocks
        X, Y, run_idx, participants = _tr_data()
        new = ParticipantRunBlocks(2).per_voxel_r(_rows_of(X, run_idx), Y, run_idx, participants)
        _same(new, old.tr_cross_validated_ridge_within_participant(
            X, Y, run_idx, participants, n_held_out_per_participant=2))


def _stories(n_stories=8, per_story=30, n_feat=40, n_targets=400, seed=5):
    rng = np.random.default_rng(seed)
    n = n_stories * per_story
    X = rng.standard_normal((n, n_feat)).astype(np.float32)
    signal = X[:, :3] @ rng.standard_normal((3, n_targets))
    noise = rng.standard_normal((n, n_targets)) * np.linspace(0.3, 30.0, n_targets)
    Y = (signal + noise).astype(np.float32)
    Y[:, 11] = 0.0                                 # a constant vertex
    stories = np.repeat([f's{i}' for i in range(n_stories)], per_story)
    return X, Y, stories


class TestIdentityLeBel:
    """``LeBel2023-UTS03-encoding{,-smoke,-contextwindow,-languagemask}``: story
    folds, a penalty shared by all vertices chosen on held-out stories, float32,
    dual form for wide features. ``per_voxel_alpha`` is a constructor option."""

    @pytest.mark.parametrize('n_feat', [40, 400])       # primal, dual
    @pytest.mark.parametrize('per_voxel_alpha', [False, True])
    def test_folds(self, n_feat, per_voxel_alpha):
        from brainscore.benchmarks.lebel2023.benchmark import DEFAULT_ALPHA_GRID, _encoding_fit
        X, Y, stories = _stories(n_feat=n_feat)
        grid = (1e-2, 1e0, 1e2, 1e3, 1e4) if n_feat == 40 else DEFAULT_ALPHA_GRID
        (ref_r, ref_median, ref_mean), ref_alphas = old.lebel_folds(
            X, Y, stories, grid, per_voxel_alpha)
        r, chosen = cross_validated_r(X, Y, group_kfold(stories, 5, 0),
                                      _encoding_fit(grid, per_voxel_alpha, 0), groups=stories)
        finite, median, mean = summarize(r)
        _same(finite, ref_r)
        assert (median, mean) == (ref_median, ref_mean)
        assert [np.median(fold.per_target()[:, 0]).item() for fold in chosen] == ref_alphas
        if per_voxel_alpha:
            assert any(len(np.unique(fold.index)) > 1 for fold in chosen)


def _algonauts_synth(n_stimuli=12, per_stimulus=25, seed=0):
    rng = np.random.default_rng(seed)
    n = n_stimuli * per_stimulus
    groups = np.repeat([f's{i}' for i in range(n_stimuli)], per_stimulus)
    A = (rng.standard_normal((n, 30)) + 5.0).astype(np.float32)
    B = (rng.standard_normal((n, 20)) - 2.0).astype(np.float32)
    Y = (A[:, :4] @ rng.standard_normal((4, 50)) + 3.0 * rng.standard_normal((n, 50))
         + 100.0).astype(np.float32)
    Y[:, 5] = 7.0                                  # a constant parcel
    return {'A': (A, None), 'B': (B, None)}, Y, groups


def _window(Z):
    """A two-row stimulus window, like the benchmark's ``stack``."""
    return np.concatenate([Z, np.roll(Z, 1, axis=0)], axis=1)


class TestIdentityAlgonauts:
    """Courtois NeuroMod Friends (``Algonauts2025-friends-*``, version 2):
    the preparation per fold, the penalty tuple on the first inner fold of
    stimuli, a banded ridge with an intercept."""

    @pytest.mark.parametrize('names,n_candidates', [(['A'], 60), (['A', 'B'], None),
                                                    (['A', 'B'], 7)])
    def test_score_banded(self, names, n_candidates):
        from brainscore.benchmarks.algonauts2025.benchmark import Algonauts2025
        from brainscore.benchmarks.algonauts2025.scoring import score_banded
        bands, Y, groups = _algonauts_synth()
        bands = {name: bands[name] for name in names}
        keep = np.ones(len(groups), dtype=bool)
        keep[::25] = False
        kwargs = dict(dim_cap=12, alpha_grid=Algonauts2025.BANDED_ALPHA_GRID,
                      n_candidates=n_candidates)
        new_r, new_info = score_banded(bands, Y, groups, keep, _window, **kwargs)
        ref_r, ref_info = old.algonauts_score_banded(bands, Y, groups, keep, _window, **kwargs)
        _same(new_r, ref_r)
        assert new_info == ref_info

    def test_fit_predict_banded(self):
        from brainscore.benchmarks.algonauts2025.benchmark import Algonauts2025
        from brainscore.benchmarks.algonauts2025.scoring import fit_predict_banded
        bands, Y, groups = _algonauts_synth()
        new_bands, _, _ = _algonauts_synth(seed=8)
        keep = np.ones(len(groups), dtype=bool)
        kwargs = dict(dim_cap=12, alpha_grid=Algonauts2025.BANDED_ALPHA_GRID,
                      n_candidates=60)
        new = fit_predict_banded(bands, Y, groups, keep, _window, new_bands, _window, **kwargs)
        ref = old.algonauts_fit_predict_banded(bands, Y, groups, keep, _window, new_bands,
                                               _window, **kwargs)
        _same(new[0], ref[0])
        assert new[1] == ref[1]


class TestSmallFolds:
    """Twelve stimuli: where a fold is too small for a correlation, and where it is not."""

    def _twelve(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((12, 4))
        Y = X @ rng.standard_normal((4, 3)) + 0.1 * rng.standard_normal((12, 3))
        return X, Y

    def test_inner_check_fold_of_two_rows_is_refused(self):
        X, Y = self._twelve()
        # 6 outer folds leave 10 training rows; 5 inner folds check on 2 rows each.
        fit = ridge(grid_search([(1.0,), (10.0,)], partial(group_kfold, n_splits=5)),
                    NormalEquations())
        with pytest.raises(ValueError, match='inner check fold holds 2 rows'):
            cross_validated_r(X, Y, row_kfold(12, n_splits=6), fit)

    def test_inner_check_fold_of_three_rows_runs(self):
        X, Y = self._twelve()
        fit = ridge(grid_search([(1.0,), (10.0,)], partial(group_kfold, n_splits=3)),
                    NormalEquations())
        r, _ = cross_validated_r(X, Y, row_kfold(12, n_splits=6), fit)
        assert np.isfinite(r).all()

    def test_outer_folds_of_two_rows_pool_their_predictions(self):
        """The outer r is taken over all held-out rows at once, so a small outer fold is fine."""
        X, Y = self._twelve()
        r, _ = cross_validated_r(X, Y, row_kfold(12, n_splits=6), ridge(1.0, NormalEquations()))
        assert np.all(np.abs(r) < 1.0) and np.all(r > 0.5)


def _bands_of(seed=0, rows=40):
    rng = np.random.default_rng(seed)
    X = [rng.standard_normal((rows, 5)), 30 * rng.standard_normal((rows, 8))]
    Y = X[0] @ rng.standard_normal((5, 6)) + X[1] @ rng.standard_normal((8, 6)) / 30 + rng.standard_normal((rows, 6))
    return X, Y


def _products_of(X):
    from brainscore.metrics.encoding import layer_products
    add, finish = layer_products(len(X[0]))
    add(np.concatenate(X, axis=1), np.repeat([f'layer{k}' for k in range(len(X))], [x.shape[1] for x in X]),
        np.arange(len(X[0])))
    return finish()


def test_the_banded_ridge_reads_the_test_rows_only_for_their_prediction():
    pytest.importorskip('himalaya')
    from brainscore.metrics.encoding import banded_ridge
    X, Y = _bands_of()
    kernels, _ = _products_of(X)
    train, test = np.arange(40) < 30, np.arange(40) >= 30
    first, _ = banded_ridge(kernels, Y[train], train, test, alphas=[0.1, 1, 10])
    changed = kernels.copy()
    changed[30:, :, 30:] = 99.0                         # products among test rows: never read
    changed[35, :, :30] *= 3                            # one test row against the training rows: only its prediction
    second, _ = banded_ridge(changed, Y[train], train, test, alphas=[0.1, 1, 10])
    assert np.array_equal(np.delete(first, 5, axis=0), np.delete(second, 5, axis=0))
    assert not np.allclose(first[5], second[5])
    assert np.array_equal(first, banded_ridge(kernels, Y[train], train, test, alphas=[0.1, 1, 10])[0])   # seed fixed


def test_the_products_of_each_layer_are_its_centred_rows_multiplied_in_blocks_or_whole():
    from brainscore.metrics.encoding import layer_products
    X, _ = _bands_of()
    products, names = _products_of(X)
    assert list(names) == ['layer0', 'layer1'] and products.shape == (40, 2, 40)
    for index, x in enumerate(X):
        centred = x - x.mean(axis=0)
        assert np.allclose(products[:, index], centred @ centred.T)
    add, finish = layer_products(40, centre=np.arange(40) < 30, block=3, dtype=np.float32)
    add(np.concatenate(X, axis=1), np.repeat(names, [5, 8]), np.arange(40))
    blocked, _ = finish()
    assert blocked.dtype == np.float32
    for index, x in enumerate(X):       # centred on other rows: equal after the centring of the fit
        centre = np.eye(40) - 1 / 40
        assert np.allclose(centre @ blocked[:, index] @ centre, products[:, index], rtol=1e-5, atol=1e-3)
    with pytest.raises(ValueError, match='twice'):
        add(X[0], np.array(['layer0'] * 5), np.arange(40))
    reverse_add, reverse_finish = layer_products(40)            # the layers in reverse order: the same result
    for index in (1, 0):
        reverse_add(X[index], np.array([f'layer{index}'] * X[index].shape[1]), np.arange(40))
    reversed_products, reversed_names = reverse_finish()
    assert list(reversed_names) == ['layer0', 'layer1'] and np.array_equal(reversed_products, products)


def test_each_band_is_scaled_to_the_same_total_variance_on_the_training_rows_and_a_constant_one_left_out():
    from brainscore.metrics.encoding import _scaled_features, _scaled_kernels
    X, _ = _bands_of()
    constant = np.full((40, 3), 2.0)
    constant[35] = 9.0                  # a test row: still constant on the training rows
    products, _ = _products_of(X + [constant])
    train, test = np.flatnonzero(np.arange(40) < 30), np.flatnonzero(np.arange(40) >= 30)
    fit, held, _ = _scaled_kernels(products, train, test, np.float64)
    features, features_held, _ = _scaled_features(X + [constant], train, test, np.float64)
    assert len(fit) == len(features) == 2
    centre = np.eye(30) - 1 / 30
    for kernel, band, x in zip(fit, features, X):
        assert np.trace(centre @ kernel @ centre) / 30 == pytest.approx(1.0)
        assert np.allclose(centre @ kernel @ centre, centre @ band @ band.T @ centre)
    with pytest.raises(ValueError, match='constant'):
        _scaled_kernels(_products_of([constant])[0], train, test, np.float64)


def test_the_kernel_form_and_the_feature_form_are_one_estimator(monkeypatch):
    pytest.importorskip('himalaya')
    from brainscore.metrics import encoding
    X, Y = _bands_of(1, rows=60)
    train, test = np.arange(60) < 45, np.arange(60) >= 45
    kernel, chosen = encoding.banded_ridge(_products_of(X)[0], Y[train], train, test, alphas=[0.1, 1, 10, 100])
    small, _ = encoding.banded_ridge(X, Y[train], train, test, alphas=[0.1, 1, 10, 100])     # few rows: kernel form
    monkeypatch.setattr(encoding, '_KERNEL_BYTES', 0)           # the kernels too large: the feature form
    feature, of_features = encoding.banded_ridge(X, Y[train], train, test, alphas=[0.1, 1, 10, 100])
    assert np.allclose(kernel, feature, atol=1e-6) and np.allclose(kernel, small, atol=1e-6)
    assert np.allclose(chosen['band_weights'], of_features['band_weights'], atol=1e-6)


def test_the_inner_folds_keep_the_rows_of_a_group_on_one_side(monkeypatch):
    pytest.importorskip('himalaya')
    import himalaya.kernel_ridge
    from brainscore.metrics.encoding import banded_ridge
    seen = []

    class Recorded(himalaya.kernel_ridge.MultipleKernelRidgeCV):
        def fit(self, *args, **kwargs):
            seen.extend(self.cv)
            return super().fit(*args, **kwargs)
    monkeypatch.setattr(himalaya.kernel_ridge, 'MultipleKernelRidgeCV', Recorded)
    X, Y = _bands_of()
    groups = np.repeat(np.arange(10), 3)            # the 30 training rows in 10 groups of 3
    banded_ridge(_products_of(X)[0], Y[:30], np.arange(30), np.arange(30, 40), alphas=[1.0], groups=groups)
    assert len(seen) == 5
    for fit_rows, check_rows in seen:
        assert not set(groups[fit_rows]) & set(groups[check_rows])
        assert len(fit_rows) + len(check_rows) == 30


def test_the_memory_settings_of_the_banded_ridge_reach_himalaya_and_leave_the_default_call_as_it_was(monkeypatch):
    """With no memory setting, himalaya gets the settings of the stored whole-brain values (no n_alphas_batch, 8192
    targets a batch, the kernels on the device); a setting given reaches its solver, and the predictions stay those
    of the default call (numpy backend)."""
    pytest.importorskip('himalaya')
    import himalaya.kernel_ridge
    from brainscore.metrics.encoding import banded_ridge
    seen = []

    class Recorded(himalaya.kernel_ridge.MultipleKernelRidgeCV):
        def fit(self, *args, **kwargs):
            seen.append(dict(self.solver_params))
            return super().fit(*args, **kwargs)
    monkeypatch.setattr(himalaya.kernel_ridge, 'MultipleKernelRidgeCV', Recorded)
    X, Y = _bands_of()
    kernels, train, test = _products_of(X)[0], np.arange(40) < 30, np.arange(40) >= 30
    default, _ = banded_ridge(kernels, Y[train], train, test, alphas=[0.1, 1, 10])
    batched, _ = banded_ridge(kernels, Y[train], train, test, alphas=[0.1, 1, 10],
                              memory={'n_alphas_batch': 1, 'n_targets_batch': 3, 'Ks_in_cpu': True})
    assert not {'n_alphas_batch', 'Ks_in_cpu'} & set(seen[0]) and seen[0]['n_targets_batch'] == 8192
    assert seen[1]['n_alphas_batch'] == 1 and seen[1]['n_targets_batch'] == 3 and seen[1]['Ks_in_cpu']
    assert np.allclose(default, batched, rtol=1e-9, atol=1e-12)
    with pytest.raises(ValueError, match='n_alphas_batch'):
        banded_ridge(kernels, Y[train], train, test, alphas=[0.1], memory={'n_iter': 3})


def test_the_banded_ridge_states_the_share_of_penalties_at_the_ends_and_the_mean_band_weights():
    pytest.importorskip('himalaya')
    from brainscore.metrics.encoding import banded_ridge
    rng = np.random.default_rng(3)
    signal, noise = rng.standard_normal((60, 4)), rng.standard_normal((60, 6))
    Y = np.concatenate([signal @ rng.standard_normal((4, 5)),       # 5 targets driven by the first band
                        rng.standard_normal((60, 5))], axis=1)       # 5 targets of noise only
    constant = np.ones((60, 3))
    kernels, _ = _products_of([signal, noise, constant])
    train, test = np.arange(60) < 45, np.arange(60) >= 45
    alphas = [1e-3, 1e-1, 10, 1e3, 1e5]
    _, chosen = banded_ridge(kernels, Y[train], train, test, alphas=alphas)
    assert set(chosen) == {'penalty_at_lowest', 'penalty_at_highest', 'band_weights'}
    assert len(chosen['band_weights']) == 3 and chosen['band_weights'][2] == 0          # the constant band is left out
    assert sum(chosen['band_weights']) == pytest.approx(1.0)        # the weights of each target sum to 1
    # the 5 targets of the first band have no noise: the smallest penalty; some targets of noise only: the largest
    assert chosen['penalty_at_lowest'] == 0.5 and 0 < chosen['penalty_at_highest'] <= 0.5
    _, narrow = banded_ridge(kernels, Y[train], train, test, alphas=[1e-3])        # one penalty: every target at both ends
    assert narrow['penalty_at_lowest'] == narrow['penalty_at_highest'] == 1.0


def test_the_share_at_an_end_counts_only_the_penalty_of_that_end(monkeypatch):
    pytest.importorskip('himalaya')
    import himalaya.kernel_ridge
    from brainscore.metrics.encoding import banded_ridge
    alphas = [1e-10, 1e-9, 1e-8, 1e3, 1e4]
    chosen_penalties = np.array([1e-10, 1e-9, 1e-8, 1e4])      # the 2nd and 3rd within 1e-8 of the lowest

    class Search:           # himalaya's search, with the penalty of each target given
        def __init__(self, **settings):
            pass

        def fit(self, bands, Y):
            self.best_alphas_ = chosen_penalties
            self.deltas_ = np.log(0.5 / np.tile(chosen_penalties, (2, 1)))     # two bands, equal weights

        def predict(self, bands):
            return np.zeros((15, len(chosen_penalties)))
    monkeypatch.setattr(himalaya.kernel_ridge, 'MultipleKernelRidgeCV', Search)
    rng = np.random.default_rng(0)
    kernels, _ = _products_of([rng.standard_normal((60, 4)), rng.standard_normal((60, 6))])
    train, test = np.arange(60) < 45, np.arange(60) >= 45
    _, chosen = banded_ridge(kernels, rng.standard_normal((45, 4)), train, test, alphas=alphas)
    assert chosen['penalty_at_lowest'] == 0.25 and chosen['penalty_at_highest'] == 0.25


def test_the_banded_ridge_of_one_band_at_one_penalty_is_the_kernel_ridge_of_sklearn_with_an_intercept():
    pytest.importorskip('himalaya')
    from sklearn.kernel_ridge import KernelRidge
    from brainscore.metrics.encoding import banded_ridge
    X, Y = _bands_of(2, rows=50)
    train, test = np.arange(50) < 40, np.arange(50) >= 40
    predicted, _ = banded_ridge([X[1]], Y[train], train, test, alphas=[3.0])
    # The band scaled to a total variance of 1 on the training rows, the band and the targets centred there.
    centred = X[1] - X[1][train].mean(axis=0)
    band = centred / np.sqrt((centred[train] ** 2).sum() / train.sum())
    expected = KernelRidge(alpha=3.0, kernel='linear').fit(band[train], Y[train] - Y[train].mean(axis=0)).predict(
        band[test]) + Y[train].mean(axis=0)
    np.testing.assert_allclose(predicted, expected, rtol=1e-9, atol=1e-9)


def test_the_bytes_of_the_banded_ridge_hold_the_measured_peak_of_himalaya_on_the_numpy_backend(monkeypatch):
    pytest.importorskip('himalaya')
    import tracemalloc
    from brainscore.metrics import encoding
    monkeypatch.setattr(encoding, '_himalaya_backend', lambda: 'numpy')
    monkeypatch.setitem(encoding._HIMALAYA_SEARCH, 'n_iter', 5)
    rng = np.random.default_rng(4)
    for rows, bands, targets in ((150, 6, 3000), (300, 24, 500)):        # many targets; many bands
        X = rng.standard_normal((rows, bands * 20))
        kernels, _ = _products_of([X[:, 20 * band:20 * (band + 1)] for band in range(bands)])
        train, test = np.arange(rows) < rows * 4 // 5, np.arange(rows) >= rows * 4 // 5
        Y = rng.standard_normal((int(train.sum()), targets))
        encoding.banded_ridge(kernels[:20, :, :20], Y[:16, :3], np.arange(16), np.arange(16, 20), alphas=[1.0])
        tracemalloc.start()             # after a first call: the imports are not counted
        encoding.banded_ridge(kernels, Y, train, test, alphas=[0.1, 1, 10, 100])
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        scaled = bands * train.sum() * rows * 8         # the scaled kernels of banded_ridge: the caller counts them
        counted = encoding.banded_ridge_bytes(int(train.sum()), int(test.sum()), bands, 4, targets)
        assert peak - scaled <= counted <= 2 * (peak - scaled)


def test_without_himalaya_what_a_banded_score_states_is_an_error_that_names_the_install(monkeypatch):
    import sys
    from brainscore.metrics.encoding import banded_ridge_stated
    monkeypatch.setitem(sys.modules, 'himalaya', None)        # the import fails
    with pytest.raises(ImportError, match='pip install himalaya==0.4.11'):
        banded_ridge_stated([1.0])          # a benchmark calls it when it is made: before any model pass


def test_feature_projection_validates_basis_and_preserves_no_compression():
    from brainscore.metrics.encoding import FeatureProjection
    projection = FeatureProjection(5)
    features = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError, match='training data'):
        projection.transform(features)
    np.testing.assert_array_equal(projection.fit(features, ['a', 'b']).transform(
        features, ['a', 'b']), features)
    with pytest.raises(ValueError, match='identities/order'):
        projection.transform(features, ['b', 'a'])
    with pytest.raises(ValueError, match='width'):
        projection.transform(np.ones((2, 3)))

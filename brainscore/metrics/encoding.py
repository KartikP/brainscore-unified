"""Fit a linear map from features to recorded data, and score it per target.

This is the one encoding fit of the repository. Every benchmark that maps model
features to recorded responses with a ridge uses it. A target is one column of
the recorded data: a voxel, a vertex or a parcel.

A fit has three parts, and the benchmark hands in each one:

- a solver, the arithmetic of one ridge solve: ``SklearnRidge`` or
  ``NormalEquations``;
- a penalty: a number, or a chooser that ``grid_search`` builds from a list of
  candidates and an inner split;
- the outer folds, a list of ``(train_rows, test_rows)``.

``ridge(penalty, solver)`` joins a penalty and a solver into a fit.
``cross_validated_r(features, Y, folds, fit)`` runs the fit on each fold and
returns the Pearson r of each target on the held-out rows. The Pearson r is
``brainscore_core.metrics.per_unit_pearson``; this module has no second one.

Features are one 2-D array, or a list of 2-D arrays (bands) with the same rows.
A banded penalty has one value per band. ``prepare_bands`` centres, reduces
(``FeatureProjection``) and scales each band on the training rows (Algonauts2025,
Paugam2025 cortex).

``banded_ridge`` is the fit of the whole-brain benchmarks (owner, 2026-12-08): the
banded ridge of the himalaya package (random search), one band per layer, each
band scaled to the same total variance on the training rows, the band weights and
the penalty chosen per target on inner folds of the training rows. Its kernel form
takes the products of the rows of each layer (``layer_products``); its feature
form takes the bands themselves.

The settings of the solvers and choosers exist to keep existing scores
bit-for-bit (Contract Rules 10). Each one reproduces the arithmetic of one
benchmark; the docstrings name the benchmark. A new benchmark takes the
defaults: ``NormalEquations()`` (an intercept, float64 solves) with penalties
chosen on held-out groups (``group_kfold``).
"""
from dataclasses import dataclass
from itertools import islice, product
from numbers import Real
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from brainscore_core.metrics import per_unit_pearson

__all__ = [
    'FeatureProjection', 'NormalEquations', 'SklearnRidge',
    'consecutive_fold_ridgecv', 'cross_validated_r', 'grid_search', 'group_kfold',
    'held_out_r', 'penalty_grid', 'prepare_bands', 'random_group_split',
    'banded_ridge', 'banded_ridge_bytes', 'banded_ridge_stated', 'layer_products', 'ridge', 'row_kfold', 'summarize',
]


# -- Penalties chosen ----------------------------------------------------------

@dataclass(frozen=True, eq=False)
class _Chosen:
    """The penalties of one fit: the candidates and the index chosen for each target."""

    candidates: Tuple[Tuple[float, ...], ...]
    index: np.ndarray

    def per_target(self) -> np.ndarray:
        """``(n_targets, n_bands)``: the penalties of each target."""
        return np.asarray(self.candidates, dtype=float)[self.index]

    @property
    def shared(self) -> Tuple[float, ...]:
        """The penalty tuple, when every target has the same one."""
        distinct = np.unique(self.index)
        if len(distinct) != 1:
            raise ValueError(f'{len(distinct)} penalty tuples were chosen, not one.')
        return self.candidates[int(distinct[0])]


# -- Splits ------------------------------------------------------------------

def row_kfold(n_rows: int, n_splits: int = 5, random_state: int = 0):
    """Shuffled KFold over rows; yields ``(train_positions, test_positions)``."""
    from sklearn.model_selection import KFold

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    yield from kf.split(np.arange(n_rows))


def group_kfold(groups, n_splits: int = 5, random_state: int = 0,
                n_used: Optional[int] = None):
    """Shuffled KFold over the distinct groups; yields boolean ``(train, test)`` masks.

    All rows of one group (a run, a story, a stimulus) stay on one side.
    ``n_used`` keeps only the first folds: Algonauts chooses its penalties on
    the first fold alone.
    """
    groups = np.asarray(groups)
    if pd.isna(groups).any():             # NaN, None and pd.NA all leave a row without a fold
        raise ValueError('A group label is missing (NaN or None): its rows would be on neither the training nor '
                         'the test side. Give every row a group label.')
    distinct = np.unique(groups)
    folds = row_kfold(len(distinct), n_splits=n_splits, random_state=random_state)
    for train_pos, test_pos in islice(folds, n_used):
        yield (np.isin(groups, distinct[train_pos]),
               np.isin(groups, distinct[test_pos]))


def random_group_split(groups, fraction: float = 0.25, seed: int = 0):
    """One split that holds out a random ``fraction`` of the groups (at least one)."""
    groups = np.asarray(groups)
    distinct = np.unique(groups)
    n_check = max(1, int(len(distinct) * fraction))
    check_groups = np.random.default_rng(seed).choice(distinct, n_check, replace=False)
    check = np.isin(groups, check_groups)
    return [(~check, check)]


# A Pearson r on two rows is always +1 or -1; on three it can be anything.
_MIN_CHECK_ROWS = 3


def _row_count(rows) -> int:
    rows = np.asarray(rows)
    return int(rows.sum()) if rows.dtype == bool else int(rows.size)


def _empty(rows) -> bool:
    rows = np.asarray(rows)
    return not rows.any() if rows.dtype == bool else rows.size == 0


# -- Solvers -----------------------------------------------------------------

def _as_bands(features) -> List[np.ndarray]:
    return list(features) if isinstance(features, (list, tuple)) else [features]


def _stack(bands: Sequence[np.ndarray]) -> np.ndarray:
    return bands[0] if len(bands) == 1 else np.concatenate(bands, axis=1)


def _project(gram, cross, target):
    """``cross @ gram⁻¹ @ target``, solved against whichever side is narrower.

    ``gram`` is symmetric, so the product may be grouped either way. Voxelwise
    encoding has far more targets than held-out rows, so solving against
    ``cross.T`` is cheaper there (measured 1.3-1.8x). Near parity the copy for
    LAPACK costs more than it saves; the 3x threshold comes from that
    measurement. The two groupings round differently.
    """
    if target.shape[1] >= 3 * cross.shape[0]:
        return np.linalg.solve(gram, cross.T).T @ target
    return cross @ np.linalg.solve(gram, target)


class SklearnRidge:
    """scikit-learn's ``Ridge`` with an intercept, at one fixed penalty.

    The Lahner2024 benchmarks fit with it at a penalty of 1. scikit-learn's
    solver rounds differently from ``NormalEquations``, so it stays a solver of
    its own. It does not take part in a grid search.
    """

    def prepare(self, train_bands, Y_train, test_bands):
        return _SklearnFit(_stack(train_bands), Y_train, _stack(test_bands))


# Targets of one block of ``_sklearn_ridge_in_blocks``; the last block also takes the rest (fewer than this many), so
# no block is smaller: the math library can solve and multiply a narrow block in another order (measured: blocks of
# 7 to 64 targets moved the last bit, blocks of 512 and more did not).
_TARGET_BLOCK = 2048


class _SklearnFit:
    y_mean = None

    def __init__(self, X, Y, X_test):
        self._X, self._Y, self._X_test = X, Y, X_test

    def predict(self, penalties, columns=None, centred=False):
        if centred or len(set(penalties)) != 1:
            raise ValueError('SklearnRidge takes one fixed penalty for all features; '
                             'use NormalEquations for a grid search or a banded penalty.')
        from sklearn.linear_model import Ridge
        Y = self._Y if columns is None else self._Y[:, columns]
        if _in_blocks(self._X, Y, self._X_test, penalties[0]):
            predicted = _sklearn_ridge_in_blocks(self._X, Y, self._X_test, penalties[0])
            if predicted is not None:
                return predicted
        return Ridge(alpha=penalties[0]).fit(self._X, Y).predict(self._X_test)


def _in_blocks(X, Y, X_test, alpha) -> bool:
    """True when the fit of ``Ridge`` takes its dual path (more features than rows) on finite float arrays of one
    type, with two blocks of targets or more: the case in which the weights of all targets do not fit in memory.
    Every other input (no test rows, rows that differ, a penalty that is not a positive number) is fitted by
    ``Ridge``, so that its errors are those of scikit-learn."""
    import numbers
    arrays = (X, Y, X_test)
    return (isinstance(alpha, numbers.Real) and not isinstance(alpha, bool) and np.isfinite(alpha) and alpha > 0
            and all(isinstance(array, np.ndarray) and array.ndim == 2 and array.shape[0] > 0 for array in arrays)
            and Y.shape[0] == X.shape[0]
            and X.dtype in (np.float32, np.float64) and all(array.dtype == X.dtype for array in arrays)
            and X.shape[1] > X.shape[0] and Y.shape[1] >= 2 * _TARGET_BLOCK and X_test.shape[1] == X.shape[1]
            and all(np.isfinite(array).all() for array in arrays))


def _sklearn_ridge_in_blocks(X, Y, X_test, alpha):
    """``Ridge(alpha).fit(X, Y).predict(X_test)`` of scikit-learn 1.7, with the weights made for ``_TARGET_BLOCK``
    targets at a time (the last block with the rest), bit for bit equal to it on the machines measured; None when
    its solve fails (the caller then fits with ``Ridge``).

    The steps of scikit-learn's dense ``cholesky`` path with an intercept and more features than rows: centre the
    features and the targets on their means, the rows by rows products ``K = X Xᵀ``, the solve of ``K + αI`` for the
    dual weights, the weights ``Xᵀ dual``, the intercept, the prediction. Each block solves against its own copy of
    ``K``, so every block sees the same matrix. A new scikit-learn that changes these steps shows in the tests.
    """
    from scipy import linalg
    X = np.array(X, copy=True)
    X_offset = np.asarray(np.average(X, axis=0)).astype(X.dtype, copy=False)
    X -= X_offset
    K = X @ X.T
    alpha = np.asarray(alpha, dtype=X.dtype)
    predicted = np.empty((X_test.shape[0], Y.shape[1]), dtype=np.result_type(X_test, X))
    starts = list(range(0, Y.shape[1] - _TARGET_BLOCK + 1, _TARGET_BLOCK))
    for start, end in zip(starts, starts[1:] + [Y.shape[1]]):
        y = np.array(Y[:, start:end], dtype=X.dtype, copy=True)
        y_offset = np.asarray(np.average(y, axis=0))
        y -= y_offset
        gram = K.copy()
        gram.flat[::K.shape[0] + 1] += alpha
        try:
            dual = linalg.solve(gram, y, assume_a='pos', overwrite_a=False)
        except np.linalg.LinAlgError:
            return None
        coef = (X.T @ dual).T / np.ones(X.shape[1], dtype=X.dtype)
        intercept = y_offset - X_offset @ coef.T
        predicted[:, start:end] = X_test @ coef.T + intercept
    return predicted


def consecutive_fold_ridgecv(alphas: Sequence[float], n_splits: int):
    """A new, unfitted scikit-learn ``RidgeCV`` with an intercept, for a fit that chooses its penalty by R2 on
    consecutive row folds (the Algonauts 2027 authors' kit).

    ``alphas``: the candidate penalties; one is chosen for all targets together.
    ``n_splits``: the number of consecutive, unshuffled row folds (``KFold(shuffle=False)``) of the fit rows.

    ``fit`` chooses the penalty with the highest mean R2 over the folds, then refits on all rows with it. Each call
    gives a fresh estimator, so a fit never changes the estimator of another caller. The caller gives float64 rows.
    This is not ``grid_search``, which chooses by Pearson r."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    return RidgeCV(alphas=list(alphas), cv=KFold(n_splits=n_splits, shuffle=False), scoring='r2')


class NormalEquations:
    """Ridge solved in closed form, ``(XᵀX + diag(λ)) W = XᵀY``, with one λ per band.

    The Gram matrix is computed once per fit; only its diagonal changes from one
    penalty to the next.

    Args:
        centre: what is centred on the training rows. ``'both'`` centres the
            features and the targets and adds the target mean back: a ridge with
            an unpenalized intercept (Algonauts2025). ``'features'`` centres
            only the features and fits no intercept (LeBel2023). ``'none'``
            centres nothing (the former Lahner2024 ``banded`` analysis).
        solve_dtype: the precision of the solve. The Gram matrix is computed in
            the precision of the inputs and then converted. ``None`` keeps the
            input precision (LeBel2023 solves in float32).
        shape_aware: solve in the cheaper form for the shape: the dual form
            ``X(XᵀX + αI)⁻¹ = (XXᵀ + αI)⁻¹X`` when features outnumber rows, and
            ``_project`` for many targets. Same estimator, other rounding
            (LeBel2023). The dual form takes one penalty for all features.
    """

    CENTRES = ('none', 'features', 'both')

    def __init__(self, *, centre: str = 'both', solve_dtype=np.float64,
                 shape_aware: bool = False):
        if centre not in self.CENTRES:
            raise ValueError(f'centre must be one of {self.CENTRES}; got {centre!r}.')
        self.centre = centre
        self.solve_dtype = solve_dtype
        self.shape_aware = shape_aware

    def prepare(self, train_bands, Y_train, test_bands):
        return _NormalFit(self, train_bands, Y_train, test_bands)


class _NormalFit:
    def __init__(self, solver: NormalEquations, train_bands, Y, test_bands):
        X, X_test = _stack(train_bands), _stack(test_bands)
        self._widths = [band.shape[1] for band in train_bands]
        self._solver = solver
        self.y_mean = None
        if solver.centre != 'none':
            x_mean = X.mean(0)
            X, X_test = X - x_mean, X_test - x_mean
        if solver.centre == 'both':
            self.y_mean = Y.mean(0)
            Y = Y - self.y_mean
        self._X, self._Y = X, Y
        self._dual = solver.shape_aware and X.shape[1] > X.shape[0]
        if self._dual:
            self._gram, self._cross = X @ X.T, X_test @ X.T
        else:
            self._gram, self._cross = X.T @ X, X_test
        self._full_target = None

    def _target(self, columns):
        if columns is None:
            if self._full_target is None:
                self._full_target = self._Y if self._dual else self._X.T @ self._Y
            return self._full_target
        Y = self._Y[:, columns]
        return Y if self._dual else self._X.T @ Y

    def _penalty_diagonal(self, penalties, dtype):
        if self._dual:
            if len(set(penalties)) != 1:
                raise ValueError('The dual form takes one penalty for all features.')
            return np.full(self._gram.shape[0], penalties[0], dtype=dtype)
        return np.concatenate([np.full(width, penalty, dtype=dtype)
                               for width, penalty in zip(self._widths, penalties)])

    def predict(self, penalties, columns=None, centred=False):
        """Predictions of the test rows for one penalty tuple.

        ``centred=True`` leaves out the target mean; the inner choice compares
        such predictions with targets centred the same way.
        """
        dtype = self._solver.solve_dtype
        gram = self._gram.astype(dtype) if dtype is not None else self._gram.copy()
        gram[np.diag_indices_from(gram)] += self._penalty_diagonal(penalties, gram.dtype)
        target = self._target(columns)
        if self._solver.shape_aware:
            predictions = _project(gram, self._cross, target)
        else:
            predictions = self._cross @ np.linalg.solve(gram, target)
        if not centred and self.y_mean is not None:
            predictions = predictions + (self.y_mean if columns is None
                                         else self.y_mean[columns])
        return predictions


# -- Bands prepared -------------------------------------------------------------

class FeatureProjection:
    """Truncated SVD to at most ``feature_cap`` components.

    A band with ``feature_cap`` units or fewer is kept as it is. ``transform``
    refuses features of another width or another unit order than the fit.
    """

    def __init__(self, feature_cap):
        self.feature_cap = feature_cap
        self.n_features_in_ = None
        self.feature_ids_ = None
        self.svd_ = None

    def fit(self, features, feature_ids=None):
        self.n_features_in_ = features.shape[1]
        self.feature_ids_ = None if feature_ids is None else np.array(feature_ids, copy=True)
        self.svd_ = None
        if self.n_features_in_ > self.feature_cap:
            from sklearn.decomposition import TruncatedSVD
            self.svd_ = TruncatedSVD(
                n_components=min(self.feature_cap, features.shape[0]), random_state=0)
            self.svd_.fit(features)
        return self

    def transform(self, features, feature_ids=None):
        if self.n_features_in_ is None:
            raise ValueError('Fit the feature projection on training data before prediction.')
        if features.shape[1] != self.n_features_in_:
            raise ValueError('Prediction feature width differs from the training feature basis.')
        if self.feature_ids_ is not None and (
                feature_ids is None or not np.array_equal(self.feature_ids_, feature_ids)):
            raise ValueError('Prediction feature identities/order differ from the training feature basis.')
        return (self.svd_.transform(features) if self.svd_ is not None
                else np.asarray(features, dtype=np.float64))


def prepare_bands(bands, fit_rows, dim_cap, prepared=None):
    """Centre, reduce and standardize each band; return ``(prepared, fitted)``.

    ``fitted[band]`` is ``(mean, projection, component mean, band scale)``,
    fitted on ``bands[band][fit_rows]`` unless ``prepared`` gives fitted ones.
    """
    out, fitted = {}, {}
    for name, (features, feature_ids) in bands.items():
        features = np.asarray(features, dtype=np.float64)
        if prepared is None:
            mean = features[fit_rows].mean(0)
            projection = FeatureProjection(dim_cap).fit(features[fit_rows] - mean, feature_ids)
            components = projection.transform(features[fit_rows] - mean, feature_ids)
            # One scale for the band, not one for each component.
            c_mean = components.mean(0)
            c_scale = float(np.sqrt(components.var(0).mean())) or 1.0
        else:
            mean, projection, c_mean, c_scale = prepared[name]
        components = projection.transform(features - mean, feature_ids)
        out[name] = (components - c_mean) / c_scale
        fitted[name] = (mean, projection, c_mean, c_scale)
    return out, fitted


# -- Penalty choosers --------------------------------------------------------

def penalty_grid(values: Sequence[float], n_bands: int,
                 n_candidates: Optional[int] = None, random_state: int = 0):
    """The penalty tuples to try: the full grid, or a random sample of it.

    With many bands the full grid is too large (11 values and 2 bands give 121
    tuples). A random search, as himalaya's ``solver='random_search'`` does,
    tries ``n_candidates`` tuples: every tuple with one shared penalty, then
    random draws from the grid.
    """
    values = list(values)
    if n_candidates is None or len(values) ** n_bands <= n_candidates:
        return list(product(values, repeat=n_bands))
    rng = np.random.default_rng(random_state)
    tuples = {(value,) * n_bands for value in values}
    while len(tuples) < n_candidates:
        tuples.add(tuple(float(a) for a in rng.choice(values, size=n_bands)))
    return sorted(tuples)


def _fixed(alpha: float):
    """A chooser that gives every band and every target the penalty ``alpha``."""
    def choose(solver, train_bands, Y_train, groups):
        return _Chosen(((alpha,) * len(train_bands),),
                       np.zeros(Y_train.shape[1], dtype=int))
    return choose


def grid_search(candidates: Iterable[Sequence[float]], split: Callable, *,
                per_target: bool = False, undefined_r: str = 'zero'):
    """A chooser that picks the candidate with the best Pearson r on an inner split.

    Args:
        candidates: penalty tuples, one value per band, tried in this order;
            the first best one wins.
        split: ``split(groups) -> [(fit_rows, check_rows), ...]`` over the
            training rows. ``groups`` has one label per training row (row
            numbers when the benchmark gives none). The score of a candidate is
            its r on the check rows, averaged over the splits.
        per_target: one candidate per target (LeBel2023 ``per_voxel_alpha``)
            instead of one for all targets.
        undefined_r: a target without a correlation (a constant column) counts
            as r = 0 (``'zero'``) or is left out of the mean over targets
            (``'skip'``, Algonauts2025).
    """
    candidates = tuple(tuple(c) for c in candidates)
    if undefined_r not in ('zero', 'skip'):
        raise ValueError(f"undefined_r must be 'zero' or 'skip'; got {undefined_r!r}.")

    def choose(solver, train_bands, Y_train, groups):
        groups = np.arange(len(Y_train)) if groups is None else groups
        total, n_splits = None, 0
        for fit_rows, check_rows in split(groups):
            if _empty(fit_rows) or _empty(check_rows):
                continue
            n_check = _row_count(check_rows)
            if n_check < _MIN_CHECK_ROWS:
                raise ValueError(
                    f'An inner check fold holds {n_check} rows; a Pearson r on fewer than '
                    f'{_MIN_CHECK_ROWS} rows is meaningless (on two rows it is always +1 or -1). '
                    f'Give the inner split fewer folds or a larger held-out fraction, or score '
                    f'more stimuli.')
            prepared = solver.prepare([band[fit_rows] for band in train_bands],
                                      Y_train[fit_rows],
                                      [band[check_rows] for band in train_bands])
            Y_check = Y_train[check_rows]
            if prepared.y_mean is not None:
                Y_check = Y_check - prepared.y_mean
            scores = np.full((len(candidates), Y_train.shape[1]) if per_target
                             else len(candidates), np.nan)
            for i, penalties in enumerate(candidates):
                try:
                    predictions = prepared.predict(penalties, centred=True)
                except np.linalg.LinAlgError:
                    continue                      # left NaN: never chosen
                r = per_unit_pearson(Y_check, predictions)
                if undefined_r == 'zero':
                    r = np.nan_to_num(r, nan=0.0)
                if per_target:
                    scores[i] = r
                else:
                    scores[i] = np.mean(r) if undefined_r == 'zero' else np.nanmean(r)
            total = scores if total is None else total + scores
            n_splits += 1
        if n_splits == 0:
            raise ValueError('The inner split gave no pair of non-empty fit and check rows.')
        ranked = total / n_splits
        ranked = np.where(np.isnan(ranked), -np.inf, ranked)
        if not np.isfinite(ranked).any():
            raise np.linalg.LinAlgError('No penalty candidate gave a usable fit.')
        if per_target:
            index = np.argmax(ranked, axis=0)
        else:
            index = np.full(Y_train.shape[1], int(np.argmax(ranked)))
        return _Chosen(candidates, index)

    return choose


# -- Fits ----------------------------------------------------------------------

def ridge(penalty, solver):
    """A fit: choose the penalties on the training rows, then refit and predict.

    ``penalty`` is a number (one penalty for every band and target) or a chooser
    (``grid_search``). The returned fit is ``fit(train_bands, Y_train, test_bands, groups=None) ->
    (predictions, _Chosen)``. Targets with different penalties are refitted in
    groups, one solve per distinct tuple.
    """
    choose = _fixed(penalty) if isinstance(penalty, Real) else penalty

    def fit(train_bands, Y_train, test_bands, groups=None):
        train_bands, test_bands = _as_bands(train_bands), _as_bands(test_bands)
        chosen = choose(solver, train_bands, Y_train, groups)
        prepared = solver.prepare(train_bands, Y_train, test_bands)
        distinct = np.unique(chosen.index)
        if len(distinct) == 1:
            return prepared.predict(chosen.candidates[int(distinct[0])]), chosen
        predictions = None
        for index in distinct:
            columns = np.flatnonzero(chosen.index == index)
            part = prepared.predict(chosen.candidates[int(index)], columns=columns)
            if predictions is None:
                predictions = np.empty((part.shape[0], Y_train.shape[1]), dtype=part.dtype)
            predictions[:, columns] = part
        return predictions, chosen

    return fit


# -- The banded ridge of himalaya ------------------------------------------------

_HIMALAYA_SEARCH = {'n_iter': 100, 'concentration': (0.1, 1.0), 'inner_folds': 5, 'random_state': 0,
                   'local_alpha': True, 'score': 'l2_neg_loss'}
_TARGET_BATCH = 8192        # targets of one product in the search; a fixed batch keeps the rounding fixed
_KERNEL_BYTES = 2 ** 30     # bands given as features take the kernel form when their kernels hold at most this
_SEARCH_LIMITS = (
    'Limit: the random search tries 100 draws of band weights; with many bands it can miss a better one. '
    'Limit: the band weights and the penalty of one target are not stable at 100 draws: with 300 draws the r of one '
    'vertex moved by up to 0.47 while the value moved by 0.003 (ViT_L_32_imagenet1k, 24 layers, '
    'Allen2022-fMRI-nsd-cortex-shared515, 2026-12-08); read a map of the targets as the result of one search, not as '
    'the best fit of each target.')


def _himalaya():
    """The himalaya package, or an error that names the install (raised before any model pass by the benchmarks
    that fit with it)."""
    try:
        import himalaya
    except ImportError as error:
        raise ImportError('The whole-brain benchmarks fit with the himalaya package: '
                          'pip install himalaya==0.4.11') from error
    return himalaya


def banded_ridge_stated(alphas: Sequence[float]) -> dict:
    """What a score of ``banded_ridge`` states: the himalaya version, the backend and the search that ran (read when
    the score is made), the penalties tried and the limits of the search (``_SEARCH_LIMITS``). A benchmark calls it
    when it is made, too: without himalaya it is refused before any model pass."""
    return {'himalaya_version': _himalaya().__version__, 'fit_backend': _himalaya_backend(),
            'fit_search': {**_HIMALAYA_SEARCH, 'alphas': list(alphas)}, 'fit_limits': _SEARCH_LIMITS,
            'fit_choice': 'per participant: penalty_at_lowest and penalty_at_highest, the share of targets whose chosen '
                          'penalty is the lowest or the highest of fit_search alphas (a large share at an end says the '
                          'list is too narrow); band_weights, the mean over the targets of the chosen weight of each '
                          'layer (0 for a layer constant over the training rows)'}


def _himalaya_backend() -> str:
    """The himalaya backend of ``banded_ridge``: ``torch_cuda`` (float32) with a CUDA device, else ``numpy``
    (float64)."""
    try:
        import torch
    except ImportError:
        return 'numpy'
    return 'torch_cuda' if torch.cuda.is_available() else 'numpy'


def layer_products(n_rows: int, *, centre=None, block: Optional[int] = None, dtype=np.float64) -> tuple:
    """``(add, finish)`` of a benchmark's ``consume``: the products of the rows of each layer, the kernel form of
    ``banded_ridge`` (one band per layer).

    ``add(features, layers, positions)`` takes the response of all ``n_rows`` rows, one or more layers at a time,
    and keeps the products of each layer (rows x rows); the layer is then dropped, so no layer is cut and the fit does
    not grow with the width of a layer. Each layer is centred on the rows ``centre`` (default: all rows) and multiplied
    in float64, ``block`` units at a time (default: the whole layer); the product is kept in ``dtype``. The centring
    only keeps the rounding small: the fit centres each kernel on its own training rows (an intercept). ``finish()``
    returns rows x layers x rows and the layer names, the layers in the order of their names: the random search draws
    the band weights by the place of a band, so the order in which the parts of a response come does not change the
    value. A layer given twice is an error."""
    centre = np.ones(n_rows, dtype=bool) if centre is None else np.asarray(centre)
    products, names = [], []

    def add(features, layers, positions):
        if len(positions) != n_rows:
            raise ValueError(f'the products of rows need the response of all {n_rows} rows at once; '
                             f'got {len(positions)}.')
        for name in dict.fromkeys(layers):
            if name in names:       # two parts with one layer name, or two parts without a layer coordinate
                raise ValueError(f'the response gave layer {name!r} twice (a response without a layer coordinate '
                                 'is one layer, named response).')
            names.append(name)
            columns = np.flatnonzero(layers == name)
            of_layer, step = np.zeros((n_rows, n_rows)), block or len(columns)
            for first in range(0, len(columns), step):
                layer = np.asarray(features[:, columns[first:first + step]], dtype=np.float64)
                layer -= layer[centre].mean(axis=0)
                of_layer += layer @ layer.T
                del layer                   # one float64 copy of the layer (or of its block) at a time
            products.append(of_layer.astype(dtype, copy=False))

    def finish():
        if not names:
            raise ValueError('the response gave no layer: nothing to fit.')
        order = sorted(range(len(names)), key=names.__getitem__)
        kept = np.empty((n_rows, len(products), n_rows), dtype=dtype)
        for place, index in enumerate(order):       # each product freed as it is copied: one copy at a time
            kept[:, place] = products[index]
            products[index] = None
        return kept, np.array([names[index] for index in order])
    return add, finish


def banded_ridge(bands, Y_train: np.ndarray, train, test, *, alphas: Sequence[float],
                 groups=None, target_weights: bool = False,
                 memory: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
    """``(predictions, chosen)``: the predictions of the ``test`` rows by a banded ridge fitted on the ``train`` rows,
    and what the search chose (``_chosen``).

    Args:
        bands: the kernel form, rows x bands x rows (the products of the rows of each band, ``layer_products``); or a
            list of rows x columns arrays, one per band. Both are the same estimator and search: the cost of the
            kernel form grows with the rows, that of the feature form with the columns. Bands given as arrays take
            the kernel form when their kernels hold at most ``_KERNEL_BYTES`` (1 GiB in float64), else the feature
            form (many rows: a kernel of the rows would not fit in memory).
        Y_train: ``(train rows, targets)``, the targets of the training rows.
        train, test: the rows of the fit and of the prediction (masks or positions).
        alphas: the penalties tried for each draw of band weights.
        groups: a label per training row; the inner folds keep the rows of a label on one side (None: each row
            alone).
        target_weights: also give the weight of each band for each target (``_chosen``).
        memory: how himalaya holds its work, ``_MEMORY_SETTINGS``; ``None``: as the whole-brain forms fit (every
            penalty at once, ``_TARGET_BATCH`` targets a product, the kernels on the device). ``n_alphas_batch``:
            the penalties solved at one time (the refit holds one train x train matrix per penalty).
            ``n_targets_batch``: the targets of one product in the search; in float32 a product with another count
            of targets can round differently and so choose other band weights for a target near a tie, so a
            benchmark that fits the targets of several participants in one call gives each participant's targets
            as one batch. ``Ks_in_cpu``: the kernels of the bands stay on the host and only their weighted sum of a
            draw goes to the device (the device holds one copy of each band, not three). Each changes where and in
            what groups the same steps run; on a GPU the rounding can differ, so a benchmark keeps one setting.

    Each band is first scaled to the same total variance on the training rows: the trace of its training kernel,
    centred there, over the training rows (for features: the sum of the variances of its columns there). A band
    constant there is left out; when every band is, it is an error. himalaya's ``MultipleKernelRidgeCV`` (kernel
    form) or ``GroupRidgeCV`` (feature form), ``solver='random_search'`` (``_HIMALAYA_SEARCH``): 100 draws of band
    weights (the first: equal weights), every penalty for each; the weights and the penalty chosen per target by
    5 inner folds of the training rows (shuffled, seed 0); an intercept (each band and target centred on the
    training rows of each inner fold, then of the fit). The test rows enter only the prediction.
    """
    _himalaya()
    from himalaya.backend import get_backend, set_backend
    from himalaya.kernel_ridge import MultipleKernelRidgeCV
    from himalaya.ridge import GroupRidgeCV
    train, test = _positions(train), _positions(test)
    kernel_form = not isinstance(bands, (list, tuple))
    if not kernel_form and len(bands[0]) ** 2 * len(bands) * 8 <= _KERNEL_BYTES:
        bands, kernel_form = _kernels_of(bands, train), True
    name = _himalaya_backend()
    given = bands.dtype if kernel_form else np.result_type(*bands)
    dtype = np.float32 if name == 'torch_cuda' or given == np.float32 else np.float64
    fit_bands, test_bands, kept = (_scaled_kernels if kernel_form else _scaled_features)(bands, train, test, dtype)
    search = _HIMALAYA_SEARCH
    if groups is None:
        inner = list(row_kfold(len(train), search['inner_folds'], search['random_state']))
    else:
        inner = [(np.flatnonzero(a), np.flatnonzero(b))
                 for a, b in group_kfold(groups, search['inner_folds'], search['random_state'])]
    settings = dict(solver='random_search', fit_intercept=True, cv=inner, random_state=search['random_state'],
                    solver_params=dict(n_iter=search['n_iter'], concentration=list(search['concentration']),
                                       alphas=np.asarray(alphas, dtype=dtype), local_alpha=search['local_alpha'],
                                       progress_bar=False, **{'n_targets_batch': _TARGET_BATCH, **_memory(memory)}))
    previous = get_backend().name
    backend = set_backend(name)
    try:
        model = (MultipleKernelRidgeCV(kernels='precomputed', **settings) if kernel_form
                 else GroupRidgeCV(groups='input', **settings))
        model.fit(fit_bands, np.asarray(Y_train, dtype=dtype))
        predictions = model.predict(test_bands)
        return (np.asarray(backend.to_numpy(predictions), dtype=np.float64),
                _chosen(backend.to_numpy(model.deltas_), backend.to_numpy(model.best_alphas_), kept, alphas,
                        target_weights))
    finally:
        set_backend(previous)


_MEMORY_SETTINGS = ('n_alphas_batch', 'n_targets_batch', 'Ks_in_cpu')


def _memory(memory: Optional[dict]) -> dict:
    """The himalaya settings of ``banded_ridge``'s ``memory``, or an error that names the allowed ones."""
    memory = dict(memory or {})
    if set(memory) - set(_MEMORY_SETTINGS):
        raise ValueError(f'banded_ridge memory takes {list(_MEMORY_SETTINGS)}; got {sorted(memory)}')
    return memory


def _chosen(deltas, best_alphas, kept: np.ndarray, alphas: Sequence[float], target_weights: bool = False) -> dict:
    """What the search chose, over the targets: ``penalty_at_lowest`` and ``penalty_at_highest``, the share of
    targets whose penalty is the lowest or the highest of ``alphas`` (a large share at an end says the list is too
    narrow), and ``band_weights``, the mean over the targets of the weight of each band given (0 for a band left out as
    constant). himalaya states ``deltas = log(weight / penalty)`` per band and target, the weights summing to 1, and
    ``best_alphas`` the penalty of each target. With ``target_weights``, ``target_band_weights`` holds the weight of
    each band for each target (bands x targets, float32)."""
    deltas, best = np.asarray(deltas, dtype=np.float64), np.asarray(best_alphas, dtype=np.float64)
    deltas, best = deltas.reshape(len(deltas), -1), best.reshape(-1)
    of_targets = np.zeros((len(kept), deltas.shape[1]))
    of_targets[kept] = np.exp(deltas) * best
    weights = of_targets.mean(axis=1)
    ends = np.asarray(alphas, dtype=np.float64)
    # No absolute tolerance: with the default (1e-8) every penalty below 1e-8 would count as the lowest.
    return {'penalty_at_lowest': float(np.isclose(best, ends.min(), rtol=1e-4, atol=0).mean()),
            'penalty_at_highest': float(np.isclose(best, ends.max(), rtol=1e-4, atol=0).mean()),
            'band_weights': weights.tolist(),
            **({'target_band_weights': of_targets.astype(np.float32)} if target_weights else {})}


def banded_ridge_bytes(train_rows: int, test_rows: int, bands: int, alphas: int, targets: int, *,
                       columns: Optional[int] = None, itemsize: int = 8) -> int:
    """The bytes of host memory that ``banded_ridge`` allocates beside the arrays the caller gives (and beside the
    scaled bands, which the caller counts), for a memory plan. Read in the himalaya 0.4.11 source.

    On both backends himalaya keeps on the host the score of each draw (draws x targets;
    ``kernel_ridge/_random_search.py:168``, ``ridge/_random_search.py:181``), the refit weights (train x targets, in
    the feature form columns x targets; ``kernel_ridge/_random_search.py:183``, ``ridge/_random_search.py:189``) and
    their new values at a draw that improves targets (as large; ``kernel_ridge/_random_search.py:289``,
    ``ridge/_random_search.py:279``), and the predictions come back to the host and are copied to float64 (test x
    targets). With a CUDA device these are float32 and the rest is on the GPU. On the numpy backend (float64, or the
    ``itemsize`` given) it also allocates, in the kernel form: the copies of the training kernels and of the targets
    that its intercept centres (``kernel_ridge/_solvers.py:575`` and ``:582``: bands x train x train, train x
    targets), the centred test kernels (bands x test x train), the weighted sum of the training kernels of each draw
    (``kernel_ridge/_random_search.py:211``: the weighted kernels, bands x train x train, before their sum, train x
    train), and the refit with every penalty at once (penalties x train x train, penalties x train x targets of one
    batch of at most 8,192, the targets of the batch and the weights it picks: 2 x train x batch). In the feature form
    (``columns``: the columns of all bands, when their kernels would not fit ``_KERNEL_BYTES``): the bands joined and
    centred on the inner training rows (2 x train x columns; ``ridge/_random_search.py:128``), and for each draw and
    inner fold the decomposition for every penalty (penalties x columns x inner training rows) and its product with
    the inner test rows (penalties x inner test x inner training rows), with the predictions of one batch of
    targets."""
    batch = min(targets, _TARGET_BATCH)
    feature_form = columns is not None and (train_rows + test_rows) ** 2 * bands * 8 > _KERNEL_BYTES
    weights = columns if feature_form else train_rows
    numpy = _himalaya_backend() == 'numpy'
    size = itemsize if numpy else 4
    kept = size * targets * (_HIMALAYA_SEARCH['n_iter'] + 2 * weights + test_rows) + 8 * test_rows * targets
    if not numpy:
        return kept
    if feature_form:
        inner_train, inner_test = train_rows - train_rows // 5, train_rows // 5 + 1
        return kept + size * (2 * train_rows * columns
                              + alphas * (columns * inner_train + inner_test * (inner_train + batch)))
    return kept + size * (bands * train_rows * (train_rows + test_rows) + train_rows * targets
                          + (bands + 1) * train_rows ** 2 + alphas * train_rows * (train_rows + batch)
                          + 2 * train_rows * batch)


def _kernels_of(bands, train: np.ndarray) -> np.ndarray:
    """Rows x bands x rows: the products of the rows of each band (``layer_products``, in the order given), each band
    centred on the training rows (the fit centres each kernel again on its own training rows; this centring only
    keeps the rounding small)."""
    widths = [np.shape(band)[1] for band in bands]
    add, finish = layer_products(len(bands[0]), centre=train)
    add(np.concatenate([np.asarray(band, dtype=np.float64) for band in bands], axis=1),
        np.repeat([f'{index:09d}' for index in range(len(bands))], widths), np.arange(len(bands[0])))
    return finish()[0]


def _positions(rows) -> np.ndarray:
    rows = np.asarray(rows)
    return np.flatnonzero(rows) if rows.dtype == bool else rows


def _scaled_kernels(kernels: np.ndarray, train: np.ndarray, test: np.ndarray, dtype) -> tuple:
    """``(training kernels, test kernels, kept)``: bands x train x train and bands x test x train in ``dtype``, each
    band divided by its total variance on the training rows; a band constant there is left out (``kept``: false;
    ``banded_ridge``)."""
    fit = np.empty((kernels.shape[1], len(train), len(train)), dtype=dtype)
    held = np.empty((kernels.shape[1], len(test), len(train)), dtype=dtype)
    kept = np.zeros(kernels.shape[1], dtype=bool)
    for band in range(kernels.shape[1]):
        block = kernels[:, band][np.ix_(train, train)]
        spread = (np.trace(block) - block.sum() / len(block)) / len(block)
        if spread > 0:
            fit[kept.sum()] = block / spread
            held[kept.sum()] = kernels[:, band][np.ix_(test, train)] / spread
            kept[band] = True
        del block
    if not kept.any():
        raise ValueError('every layer of the response is constant over the training rows: nothing to fit.')
    return fit[:kept.sum()], held[:kept.sum()], kept


def _scaled_features(bands, train: np.ndarray, test: np.ndarray, dtype) -> tuple:
    """``(training bands, test bands, kept)``: each band's rows in ``dtype``, divided by the square root of its total
    variance on the training rows (its kernel then has the scale of ``_scaled_kernels``); a band constant there is
    left out."""
    fit, held, kept = [], [], []
    for band in bands:
        band = np.asarray(band, dtype=np.float64)
        spread = float(((band[train] - band[train].mean(axis=0)) ** 2).sum()) / len(train)
        kept.append(spread > 0)
        if spread > 0:
            fit.append((band[train] / np.sqrt(spread)).astype(dtype))
            held.append((band[test] / np.sqrt(spread)).astype(dtype))
    if not fit:
        raise ValueError('every layer of the response is constant over the training rows: nothing to fit.')
    return fit, held, np.array(kept)


# -- Scores ------------------------------------------------------------------

def held_out_r(Y, predictions) -> np.ndarray:
    """Per-target Pearson r over the rows that received a prediction.

    Rows without one hold NaN. When every row has one, the arrays are used as
    they are, so the result does not depend on a copy.
    """
    predicted = ~np.isnan(predictions[:, 0])
    if predicted.all():
        return per_unit_pearson(Y, predictions)
    if not predicted.any():
        return np.full(Y.shape[1], np.nan, dtype=np.float32)
    return per_unit_pearson(Y[predicted], predictions[predicted])


def cross_validated_r(features, Y, folds, fit, *, groups=None,
                      target_batch: Optional[int] = None):
    """Held-out Pearson r of each target, and the penalties chosen in each fit.

    Args:
        features: ``(n_rows, n_features)`` or a list of bands with the same rows;
            or a function of the fold's position that returns either (features
            prepared on that fold's training rows). It is called once per fold
            and target batch, so it must remember what it built.
        Y: ``(n_rows, n_targets)`` recorded data.
        folds: ``(train_rows, test_rows)`` pairs, as masks or positions.
        fit: from ``ridge``.
        groups: one label per row, handed to the inner split (stories, stimuli).
        target_batch: fit the targets in batches of this size, to bound memory.
            A chooser then chooses per batch, so a shared penalty depends on
            the batch. The Lahner2024 time-resolved benchmark
            batches at a fixed penalty, where the batch changes only float32
            rounding (``SklearnRidge``).

    Returns ``(r, chosen)``: ``r`` has one value per target (NaN without a
    correlation); ``chosen`` lists what each fit returned, batch by batch and
    fold by fold.
    """
    per_fold = callable(features)
    bands = None if per_fold else _as_bands(features)
    folds = list(folds)
    n_targets = Y.shape[1]
    if target_batch is None:
        batches = [None]
    else:
        batches = [slice(start, min(start + target_batch, n_targets))
                   for start in range(0, n_targets, target_batch)]
    r, chosen = None, []
    for columns in batches:
        Y_part = Y if columns is None else Y[:, columns]
        held = np.full_like(Y_part, np.nan)
        for position, (train, test) in enumerate(folds):
            fold_bands = _as_bands(features(position)) if per_fold else bands
            predictions, fold_chosen = fit(
                [band[train] for band in fold_bands], Y_part[train],
                [band[test] for band in fold_bands],
                None if groups is None else groups[train])
            held[test] = predictions
            chosen.append(fold_chosen)
        part = held_out_r(Y_part, held)
        if columns is None:
            return part, chosen
        if r is None:
            r = np.empty(n_targets, dtype=part.dtype)
        r[columns] = part
    return r, chosen


def summarize(r) -> Tuple[np.ndarray, float, float]:
    """The finite values of ``r``, their median and their mean.

    With no finite value there is no score: a constant prediction (for example a subject that gives
    the same response for every row) has no correlation, and a value that is not a number is an
    error of the run, never a score.
    """
    finite = r[np.isfinite(r)]
    if not finite.size:
        raise ValueError(
            f'no target of {len(r)} has a finite held-out correlation: the predictions are constant '
            '(a response that is the same for every row has no correlation), so there is no score')
    return finite, float(np.median(finite)), float(np.mean(finite))

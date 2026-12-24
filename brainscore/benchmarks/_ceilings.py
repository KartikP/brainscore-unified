"""The functions that make a measured ceiling, and the statement each ceiling carries.

A ceiling of a unified benchmark comes from one of three functions: :func:`across_trial_variance` (a reliability,
estimated from the repeated trials of the scored rows), :func:`reference_ceiling` (a number that is not a
reliability, such as the accuracy of people) and ``not_estimated`` (no ceiling). Each writes on the ceiling what the
number is, in its ``attrs``:

- ``status``: ``'unbiased'`` or ``'lower_bound'`` (a reliability), ``'reference'``, ``'not_estimated'``;
- ``estimator``: ``'across_trial_variance'``, on a reliability;
- ``trials``: ``'repetition'`` or ``'participant'``, on a reliability;
- ``reference``: what the number or the raw value is read against, on the other two;
- ``bound_to``: a digest of the numbers that the statement is made for (:func:`digest`). Arithmetic on a later xarray
  and ``copy(data=...)`` keep the statement on another number; ``benchmark_score`` then refuses the ceiling. The
  ceiling on a score does not show this mark.

:func:`restated` puts the statement on a number that a benchmark derives from the estimates, such as their median.

A score whose ceiling is a ``lower_bound`` states an ``interval`` (:func:`value_interval`).
"""
import hashlib
import math
from numbers import Real

import numpy as np

from brainscore_core.metrics import Score

# What a trial is -> what the estimate is, for a model that predicts the mean over the trials (Maier et al. 2026,
# Table 2): with repetitions under equal conditions the estimate is unbiased; participants differ in their signal too,
# so the true ceiling is at or above it.
_STATUS = {'repetition': 'unbiased', 'participant': 'lower_bound'}
CEILING_STATUSES = (*_STATUS.values(), 'reference', 'not_estimated')      # benchmark_score refuses another one
_BLOCK = 512        # units computed at a time: the float64 copies of the trials hold one block


def digest(values) -> str:
    """The first 16 hex characters of the SHA-256 of ``values`` (one number, or one for each unit) as float64, in C
    order: the ``bound_to`` of a ceiling."""
    return hashlib.sha256(np.asarray(values, dtype=np.float64).tobytes()).hexdigest()[:16]


def across_trial_variance(trials, *, trials_are: str) -> Score:
    """The reliability of the mean over the trials, for each unit: the share of the variance of the target that is not
    noise, estimated from the variance across the trials (Maier et al. 2026, eq. 61 and 62, without the root).

    Args:
        trials: rows x trials x units, or rows x trials for one unit: the trials that make the target. Give the scored
            rows only, with the units and the steps of the target (the same scale, the same selection), so that the mean
            over the second axis is the target that the model is compared with.
        trials_are: what a trial is: ``'repetition'`` (the same participant again) or ``'participant'``.

    Returns:
        A ``Score`` with one value from 0 to 1 for each unit (one number for one unit) and the statement of the ceiling
        in its ``attrs`` (module docstring). It is a share of variance: a correlation r against the target is read as
        ``sign(r) * r ** 2 / F``. For many units take the median, ``restated(F, F.median())``, never the mean: the values
        stop at 0, so the mean of weak units is too high.

    With x the trials less their mean over the rows, n trials and T rows: ``noise`` is the variance over the trials
    (n - 1), averaged over the rows; ``total`` the variance over the rows (T) of the mean over the trials; ``F = max(0,
    1 - noise / (n * total))``, 0 where the mean over the trials is constant. With few rows the estimate is too high by
    a term of the size 1 / T.
    """
    if trials_are not in _STATUS:
        raise ValueError(f'trials_are says what a trial is, one of {list(_STATUS)}; got {trials_are!r}')
    trials = np.asarray(trials)
    if trials.ndim not in (2, 3) or trials.dtype.kind not in 'fiub':
        raise ValueError(f'trials holds numbers, rows x trials x units (or rows x trials for one unit); got the shape '
                         f'{trials.shape} and the dtype {trials.dtype}')
    rows, n = trials.shape[:2]
    if n < 2 or rows < 2:
        raise ValueError(f'the variance across trials needs at least 2 trials of each row and 2 rows; got {rows} rows '
                         f'and {n} trials. Data with one trial of each row has no such ceiling: not_estimated(reference)')
    cube = trials.reshape(rows, n, -1)
    reliability = np.empty(cube.shape[2])
    for first in range(0, cube.shape[2], _BLOCK):
        x = cube[:, :, first:first + _BLOCK].astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError('trials holds a value that is not a number: a row without one of its trials has another '
                             'reliability. Give the rows with every trial, or leave the unit out')
        x -= x.mean(axis=0)
        target = x.mean(axis=1)
        noise = (((x - target[:, None]) ** 2).sum(axis=1) / (n - 1)).mean(axis=0)
        total = target.var(axis=0)
        total[np.ptp(target, axis=0) == 0] = 0          # constant: the rounding of its mean is no variance
        with np.errstate(divide='ignore', invalid='ignore'):
            reliability[first:first + _BLOCK] = np.where(total > 0, np.maximum(0, 1 - noise / (n * total)), 0)
    ceiling = Score(reliability[0]) if trials.ndim == 2 else Score(reliability, dims=['unit'])
    ceiling.attrs.update(status=_STATUS[trials_are], estimator='across_trial_variance', trials=trials_are,
                         bound_to=digest(ceiling))
    return ceiling


def reference_ceiling(value: float, reference: str) -> Score:
    """A number that the raw value is divided by and that is not a reliability: the accuracy of people, the agreement
    of two people, the rate of an oracle. A model can be above it, so its status is ``'reference'`` and the score has
    no interval. ``reference`` says what the number is, in the benchmark's own words."""
    if not isinstance(reference, str) or not reference.strip():
        raise TypeError('reference_ceiling states what the number is: pass reference, a sentence that names the people, '
                        'the oracle or the criterion')
    if isinstance(value, bool) or not isinstance(value, (Real, Score)) or not math.isfinite(float(value)):
        raise ValueError(f'the value of a reference is one finite number; got {value!r}. With no number to divide by, '
                         'give not_estimated(reference)')
    ceiling = Score(float(value))
    ceiling.attrs.update(status='reference', reference=reference, bound_to=digest(ceiling))
    return ceiling


def restated(ceiling: Score, value) -> Score:
    """``value`` with the statement of ``ceiling``: the ceiling for a number that the benchmark derives from the
    estimates, such as ``restated(F, F.median())``, the mean of the medians of the folds or a selection ``F[mask]``.

    ``value`` is one number, or one for each unit. ``benchmark_score`` refuses a ceiling whose number changed after its
    statement was made, so each step from the estimates to another number is a call of this function. ``ceiling`` does
    not change.

    Limits: this function does not check that ``value`` is a correct reduction of the estimates, or that it comes from
    them at all. It makes the step visible in the code of the benchmark, where a reviewer can see it. A selection has
    other numbers than the whole, so a benchmark that scores a selection restates it.
    """
    statement = dict(getattr(ceiling, 'attrs', {}))
    if statement.get('status') not in CEILING_STATUSES:
        raise ValueError(f'the first argument of restated is a ceiling that says what it is (status '
                         f'{statement.get("status")!r}, not one of {list(CEILING_STATUSES)}): the result of '
                         'across_trial_variance(trials, trials_are=...) or reference_ceiling(value, reference). '
                         'float(), np.median and np.asarray drop what it says: give the ceiling itself')
    numbers = np.asarray(value)
    if numbers.ndim > 1 or not numbers.size or numbers.dtype.kind not in 'fiu' or not np.isfinite(numbers).all():
        raise ValueError(f'the value of a restated ceiling is one finite number, or one for each unit; got {value!r}. '
                         'With no number to divide by, give not_estimated(reference)')
    numbers = numbers.astype(np.float64)
    stated = Score(numbers, dims=['unit']) if numbers.ndim else Score(float(numbers))
    stated.attrs.update(statement, bound_to=digest(numbers))
    return stated


def value_interval(raw: float, ceiling: float) -> tuple:
    """``(low, high)`` of a value normalized by a ``lower_bound``, ascending. The true ceiling is between the estimate C
    and 1, so the value is between ``u = sign(m) * m ** 2`` (a ceiling of 1) and ``min(1, u / C)``: the interval
    ``[r, min(1, r / NC)]`` of Maier et al. 2026 under the signed square."""
    u = float(np.sign(raw)) * float(raw) ** 2
    if math.isnan(u):
        return u, u
    return tuple(sorted((u, min(1.0, u / float(ceiling)))))

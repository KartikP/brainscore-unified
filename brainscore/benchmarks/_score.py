"""The attributes every unified benchmark score carries, written in one place.

A benchmark builds its score with :func:`benchmark_score`; ``score()`` then adds
what pre-flight and the run know. A reader finds the same facts under the same
keys on every unified score:

- ``raw``: a ``Score``, the metric value before any ceiling normalization;
- ``ceiling``: a ``Score``, the reference the benchmark holds. Its ``attrs`` state what the number is
  (``status``, ``estimator``, ``trials``, ``reference``; ``brainscore.benchmarks._ceilings``). When no ceiling
  is measured it is :func:`not_estimated` (NaN, ``attrs['status'] ==
  'not_estimated'``); a ceiling of 1.0 never means "none";
- ``interval``: ``(low, high)``, written only when the ceiling is a lower bound (its trials are participants): the
  value for a ceiling of 1 and for the estimate, not above 1. The value of the score is not limited to it;
- ``reference``: written when the ceiling is :func:`not_estimated`: what the raw
  value is read against (human data, a criterion or reference models), in the
  benchmark's own words (Contract Rule 5.13);
- ``normalized``: ``True`` when the score is the raw value normalized by a measured
  ceiling (``raw / ceiling`` by default; a voxel score takes the unit of
  :func:`voxel_score`, stated in its ``unit``), ``False`` when the score is the raw
  value (Communication Rule C2.4: the two never share a column). It follows from the
  ceiling;
- ``metric``: what was measured;
- ``benchmark_version``: the benchmark's version;
- ``leaderboard_eligible``: written when the benchmark declares it (a benchmark for
  local use only declares ``leaderboard_eligible = False``); storage refuses such a
  score.

A behavior score also carries what its metric did with each trial (Contract Rule
6.2). The benchmark passes its stored answers (``answers=``) and its policy in one
sentence (``answer_policy=``); :func:`benchmark_score` reads the state core gave each
trial (``response_state``) and writes:

- ``n_trials``, ``n_valid``, ``n_invalid``, ``n_missing``: the counts of the states,
  summed over the answers; ``counts_by_condition`` when the answers are given by
  condition;
- ``answer_policy``: what the metric does with an invalid and a missing trial;
- ``result_validity``: ``'no limit stated'`` when the benchmark passes no
  ``invalid_limit`` (the default; no check was made). With a limit: ``'invalid'``
  when the share of invalid and missing trials is above it or when there is no
  trial, and ``result_validity_reason`` then gives the share and the limit or says
  that no trial was answered; ``'valid'`` otherwise. Such a result is returned, not
  raised.

A metric selects its valid rows with ``answer['response_state'].values == 'valid'``;
:func:`chosen_labels` gives the label of each trial of a choice answer (``None`` for an
invalid or a missing one).

``score()`` adds ``benchmark_identifier``, ``model_identifier``,
``compatibility``, ``trial_memory`` and the channel provenance. A benchmark keeps
its own extra attributes beside these.

The voxel benchmarks share :func:`voxel_score` (the median r over the
voxels, normalized with :func:`_signed_explained_variance` when a reliability is measured:
the one unit of a normalized voxel score, ``_NORMALIZED_UNIT``).

A benchmark that scores many brain units (voxels, surface vertices or parcels) states the result of each unit in
one table, ``unit_scores``, and the rule that makes its number from the table, ``unit_rule``
(``docs/reference/scores.md``):

- ``unit_scores``: an xarray Dataset with the dimensions ``fold`` and ``unit`` (one row for each unit of each
  participant). Values: ``r`` (the held-out r, NaN where undefined), ``ceiling`` (the reliability of the unit, NaN
  where none is measured) and ``counted`` (the unit is in the number of that fold). Coordinates on ``unit``:
  ``participant``, ``space`` (the space the authors released the data in), ``index`` (the place of the unit in that
  space), and ``hemisphere`` and ``region`` where they apply. ``fold`` names the folds of the number; a benchmark
  whose number has no folds has one, ``all``. :func:`unit_rows` makes the rows of one participant.
- ``unit_rule``: plain fields (:func:`unit_rule`): the value of one participant in one fold (``unit_value``, the
  median or the mean of r over the counted units; ``ceiling`` and ``normalization``, how it is normalized), then
  the mean over the folds (``folds``), then the mean over the participants (``participants``).

:func:`region_score` applies the rule to the table, on every unit or on the units a mask selects: with no mask it
gives the number of the score, to the bit.
"""
import math
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Real
from typing import Optional

import numpy as np
import xarray as xr

from brainscore_core.metrics import Score
from ._ceilings import CEILING_STATUSES, digest, value_interval


# The attributes benchmark_score writes; a caller cannot set them.
_DERIVED = ('raw', 'ceiling', 'normalized', 'metric', 'benchmark_version', 'leaderboard_eligible',
            'n_trials', 'n_valid', 'n_invalid', 'n_missing', 'counts_by_condition',
            'answer_policy', 'result_validity', 'result_validity_reason', 'reference', 'interval')
_STATES = ('valid', 'invalid', 'missing')


def not_estimated(reference: str) -> Score:
    """The ceiling of a benchmark that measures none: the score is the raw value.

    ``reference`` states what the raw value is read against: human data, a criterion or
    reference models, in the benchmark's own words (Contract Rule 5.13). Each score of the
    benchmark carries it as ``reference``.
    """
    if not isinstance(reference, str) or not reference.strip():
        raise TypeError('not_estimated states what the raw value is read against: pass reference, '
                        'a sentence that names the human data, the criterion or the reference models')
    ceiling = Score(float('nan'))
    ceiling.attrs['status'] = 'not_estimated'
    ceiling.attrs['reference'] = reference
    ceiling.attrs['bound_to'] = digest(ceiling)
    return ceiling


def _state_counts(answer) -> dict:
    if isinstance(answer, Score):
        # A behavior score of a benchmark this benchmark runs: its counts were read
        # from the states of its own answer.
        try:
            return {key: int(answer.attrs[key]) for key in ('n_trials', 'n_valid', 'n_invalid', 'n_missing')}
        except KeyError:
            raise ValueError('a behavior score passed as answers carries n_trials, n_valid, '
                             'n_invalid and n_missing') from None
    try:
        states = [str(state) for state in answer['response_state'].values]
    except KeyError:
        raise ValueError('a stored behavior answer has a response_state for each trial; this '
                         'answer has none (bare behavior has no states)') from None
    unknown = sorted(set(states) - set(_STATES))
    if unknown:
        raise ValueError(f'unknown trial states {unknown}; the states are {_STATES}')
    return {'n_trials': len(states), **{f'n_{state}': states.count(state) for state in _STATES}}


def _answer_attrs(answers, answer_policy, invalid_limit) -> dict:
    """The counts, the policy and the result validity of a behavior score."""
    if not answer_policy or not isinstance(answer_policy, str):
        raise TypeError('a behavior score states its answer_policy: what its metric does '
                        'with an invalid and with a missing trial')
    if invalid_limit is not None and not (
            isinstance(invalid_limit, Real) and not isinstance(invalid_limit, bool)
            and 0 <= invalid_limit <= 1):
        raise ValueError(f'invalid_limit is a share of the trials: pass a number from 0 to 1 '
                         f'(or None for no limit), not {invalid_limit!r}')
    by_condition = None
    if isinstance(answers, Mapping):
        by_condition = {str(condition): _state_counts(answer) for condition, answer in answers.items()}
        parts = list(by_condition.values())
    else:
        parts = [_state_counts(answer) for answer in
                 (answers if isinstance(answers, (list, tuple)) else [answers])]
    attrs = {key: sum(part[key] for part in parts)
             for key in ('n_trials', 'n_valid', 'n_invalid', 'n_missing')}
    if by_condition is not None:
        attrs['counts_by_condition'] = by_condition
    attrs['answer_policy'] = answer_policy
    attrs['result_validity'] = 'no limit stated' if invalid_limit is None else 'valid'
    if invalid_limit is not None and not attrs['n_trials']:
        # A check against the limit needs answered trials; with none it did not run.
        attrs['result_validity'] = 'invalid'
        attrs['result_validity_reason'] = 'no trial was answered: the answers hold zero trials'
    elif invalid_limit is not None:
        share = (attrs['n_invalid'] + attrs['n_missing']) / attrs['n_trials']
        if share > invalid_limit:
            attrs['result_validity'] = 'invalid'
            attrs['result_validity_reason'] = (
                f'{share:g} of the trials are invalid or missing, above the limit {invalid_limit:g}')
    return attrs


def score_interval(raw: float, ceiling, value: float, given: Optional[tuple]) -> Optional[tuple]:
    """The interval of a score (:func:`benchmark_score`): ``None`` unless the ceiling is a lower bound."""
    if getattr(ceiling, 'attrs', {}).get('status') != 'lower_bound':
        if given is not None:
            raise ValueError('an interval is for a ceiling that is a lower bound (its trials are participants)')
        return None
    if given is not None:
        low, high = (float(end) for end in given)
        if low > high:
            raise ValueError(f'an interval is (low, high); got {given}')
        return low, high
    unit = float(_signed_explained_variance(raw, float(ceiling)))
    if not (math.isnan(raw) or math.isclose(value, unit, rel_tol=1e-6)):
        raise ValueError(f'the value {value} is not sign(raw) * raw ** 2 / ceiling ({unit}), the value of a correlation '
                         'read against a reliability. Pass that value; for a mean of such values pass interval too, the '
                         'same means of its two ends')
    return value_interval(raw, float(ceiling))


def checked_status(benchmark, ceiling) -> str:
    """The status of ``ceiling`` (one number, or one for each unit) when its statement is whole and made for its
    numbers, else the error that says what is wrong. Each function that reads a ceiling checks it before it takes a
    median or a mean of it: the new number gets a new mark."""
    status = getattr(ceiling, 'attrs', {}).get('status')
    if status not in CEILING_STATUSES:
        raise ValueError(
            f'the ceiling of {benchmark.identifier} does not say what it is (status {status!r}, not one of '
            f'{list(CEILING_STATUSES)}). Make it with across_trial_variance(trials, trials_are=...), '
            'reference_ceiling(value, reference) or not_estimated(reference). float() and np.median drop what it '
            'says: give a number that you derive from a ceiling as restated(ceiling, value).')
    number = f'{float(ceiling)}' if not ceiling.ndim else f'one for each of {ceiling.size} units'
    if not ceiling.ndim and (status != 'not_estimated') == math.isnan(float(ceiling)):
        raise ValueError(f'the ceiling of {benchmark.identifier} is {number} and says {status!r}: a benchmark '
                         'that measures no ceiling gives not_estimated(reference), and only that one is NaN')
    if ceiling.attrs.get('bound_to') != digest(ceiling):
        raise ValueError(
            f'the statement ({status!r}) of the ceiling of {benchmark.identifier} is not made for its number, '
            f'{number}: the number changed after the statement was made (arithmetic, a reduction, a selection '
            'and copy(data=...) can keep the old statement), or the ceiling comes from a score. Give a number that you '
            'derive from a ceiling as restated(ceiling, value), of brainscore.benchmarks.')
    return status


def benchmark_score(benchmark, *, raw: float, metric: str, ceiling: Optional[Score] = None,
                    value: Optional[float] = None, answers=None, answer_policy: Optional[str] = None,
                    invalid_limit: Optional[float] = None, interval: Optional[tuple] = None, **attrs) -> Score:
    """The score of ``benchmark`` with the common attributes, then ``attrs``.

    The value is ``raw / ceiling`` when the ceiling is measured and ``raw`` when
    it is :func:`not_estimated`; ``normalized`` says which. ``ceiling`` defaults
    to ``benchmark.ceiling``; pass it only when the score used another reference
    (for example the median of per-voxel reliabilities). Pass ``value`` only when
    the value is not ``raw / ceiling`` (for example the normalized value of
    :func:`voxel_score`, or a mean over participants); it needs a measured
    ceiling. ``attrs`` cannot hold the attributes this function writes (``normalized``, ``benchmark_version``, ...), and a NaN ceiling
    must be :func:`not_estimated`. A ceiling whose number changed after its statement was made is refused: a number
    that the benchmark derives from a ceiling is ``restated(ceiling, value)``.

    With a ceiling that is a lower bound (``across_trial_variance(..., trials_are='participant')``) the score
    states its ``interval``, made from ``raw`` and the ceiling when the value is ``sign(raw) * raw ** 2 / ceiling``. A
    value that is a mean of such values (over participants or folds) passes ``interval``, the same means of the two
    ends.

    ``answers`` (a stored behavior answer, a list of them, or a mapping of condition to
    answer; a behavior score of a benchmark this benchmark runs stands for its answer)
    adds the counts of the trial states, ``answer_policy`` (required with it)
    and ``result_validity`` against ``invalid_limit`` (a share; none by default, and
    then ``result_validity`` is ``'no limit stated'``).

    ``unit_scores`` with ``unit_rule`` (a benchmark of many brain units, module docstring) give the table of the units
    and its rule: the rows as plain values, one mapping (``participant``, ``r``, ``counted``, ``space``, ``index``, and
    ``ceiling``, ``fold``, ``hemisphere``, ``region`` where they apply) or a list of mappings, one for each
    participant in the order of the mean; or the table itself. The rule is a mapping of its plain fields. Both are
    checked against each other (:func:`checked_table`) and stated in their complete form.
    """
    reserved = sorted(set(attrs) & set(_DERIVED))
    if reserved:
        raise TypeError(f'benchmark_score writes {reserved} itself; do not pass them')
    if ('unit_scores' in attrs) != ('unit_rule' in attrs):
        raise TypeError('a table of the units (unit_scores) comes with the rule that makes the number from it '
                        '(unit_rule), and the rule with its table: pass both')
    if 'unit_rule' in attrs:
        attrs['unit_scores'], attrs['unit_rule'] = checked_table(_as_table(attrs['unit_scores']), attrs['unit_rule'])
    if ceiling is None:
        ceiling = benchmark.ceiling
    normalized = checked_status(benchmark, ceiling) != 'not_estimated'
    if value is None:
        value = float(raw) / float(ceiling) if normalized else float(raw)
    elif not normalized:
        raise ValueError('value is for a normalized score; it needs a measured ceiling')
    interval = score_interval(float(raw), ceiling, float(value), interval)
    score = Score(value)
    score.attrs['raw'] = raw if isinstance(raw, Score) else Score(float(raw))
    shown = ceiling.copy(deep=True)         # the caller keeps its own object: its number and its mark
    shown.attrs = {key: said for key, said in ceiling.attrs.items() if key != 'bound_to'}
    score.attrs['ceiling'] = shown
    score.attrs['normalized'] = normalized
    score.attrs['metric'] = metric
    score.attrs['benchmark_version'] = benchmark.version
    if not normalized:
        score.attrs['reference'] = ceiling.attrs['reference']
    if interval is not None:
        score.attrs['interval'] = interval
    eligible = getattr(benchmark, 'leaderboard_eligible', None)
    if eligible is not None:
        score.attrs['leaderboard_eligible'] = eligible
    if answers is not None:
        score.attrs.update(_answer_attrs(answers, answer_policy, invalid_limit))
    elif answer_policy is not None or invalid_limit is not None:
        raise TypeError('answer_policy and invalid_limit describe the answers; pass answers=')
    score.attrs.update(attrs)
    return score


def chosen_labels(answers) -> list:
    """The label of each trial of a stored choice answer (one row per trial, a ``choice``
    column for each label): the label whose column holds the largest value for a valid trial
    (the first one at a tie; a NaN is never the largest), ``None`` for an invalid or a missing
    trial (its ``response_state``, set by core)."""
    labels = list(answers['choice'].values)
    valid = answers['response_state'].values == 'valid'
    picked = np.nan_to_num(answers.values, nan=-1).argmax(axis=1)
    return [labels[index] if ok else None for index, ok in zip(picked, valid)]


# The one unit of a normalized voxel score: brainscore_vision's ``explained_variance`` with the sign of r
# kept. Lahner2024 and StLaurent2026 normalize through voxel_score. Allen2022 cortex gives the same unit
# from its own code, because its rule for a reliability of 0 differs (it keeps such a vertex).
_NORMALIZED_UNIT = 'sign(m) * m ** 2 / reliability, m the median r over the voxels that count'
_RAW_UNIT = 'Pearson r (median over the voxels that count)'


def _signed_explained_variance(r, reliability):
    """``sign(r) * r ** 2 / reliability``: r squared over a reliability (a share of variance), as brainscore_vision's
    ``explained_variance``, with the sign of r kept. brainscore_vision squares without the sign, so a negative r
    scores above an r of 0 there; here it stays negative."""
    r = np.asarray(r, dtype=float)
    return np.sign(r) * r ** 2 / np.asarray(reliability, dtype=float)


def voxel_counted(r, reliability: Optional[np.ndarray] = None) -> np.ndarray:
    """The voxels that count in :func:`voxel_score`: a finite r and, given ``reliability``, a finite
    reliability. The reliability comes from the scored rows, so its size selects no voxel: one at 0 counts."""
    counted = np.isfinite(np.asarray(r))
    if reliability is not None:
        counted &= np.isfinite(np.asarray(reliability, dtype=float))
    return counted


def voxel_units(r, reliability: Optional[np.ndarray] = None) -> dict:
    """``r``, ``ceiling`` and ``counted`` of :func:`unit_rows` as :func:`voxel_score` reads them: the reliability in
    float64 (its median is taken in float64), the voxels that count by :func:`voxel_counted`."""
    return {'r': np.asarray(r), 'counted': voxel_counted(r, reliability),
            'ceiling': None if reliability is None else np.asarray(reliability, dtype=float)}


def voxel_rule(benchmark, per_voxel: bool) -> dict:
    """The :func:`unit_rule` of :func:`voxel_score`: the median r over the counted voxels, normalized by the median
    reliability of the same voxels (``per_voxel``), else by ``benchmark.ceiling`` when it is measured, else not."""
    if per_voxel:
        return unit_rule('median', ceiling=_MEDIAN_CEILING, normalization=_TIMES_ITSELF)
    if math.isnan(float(benchmark.ceiling)):
        return unit_rule('median')
    return unit_rule('median', ceiling=_SCALAR_CEILING, ceiling_value=float(benchmark.ceiling),
                     normalization=_TIMES_ITSELF)


_OF_ONE_PARTICIPANT = ContextVar('brainscore_score_of_one_participant', default=False)


@contextmanager
def participant_score():
    """In this block a :func:`voxel_score` is the score of one participant, an input of the mean of a
    :class:`VoxelBenchmark`: its ceiling keeps the mark ``bound_to``. A finished score does not show it."""
    token = _OF_ONE_PARTICIPANT.set(True)
    try:
        yield
    finally:
        _OF_ONE_PARTICIPANT.reset(token)


def voxel_score(benchmark, per_voxel_r, reliability_per_voxel: Optional[np.ndarray] = None, *,
                units: Optional[Mapping] = None) -> Score:
    """The score of a voxel benchmark from the held-out r of each scored voxel.

    ``per_voxel_r`` holds one value per scored voxel, in voxel order. One rule
    for the voxels of Lahner2024 and StLaurent2026: a voxel
    counts when its r is finite and, given ``reliability_per_voxel``, its reliability is
    finite. A voxel with a constant response has no correlation: it is
    left out of every median and counted in ``n_voxels_excluded``,
    as the Algonauts2025 benchmark leaves out a constant parcel (:func:`voxel_counted`).
    A voxel with a reliability of 0 stays in both medians (as in Allen2022): the
    reliability is measured on the scored rows, and a rule that reads them selects voxels
    by the noise of the score. Select voxels on other rows, before this function.
    ``units`` (the coordinates of :func:`unit_rows` but ``r``, ``ceiling`` and ``counted``:
    ``participant``, ``space``, ``index`` and the others that apply) puts the table of every
    scored voxel on the score (``unit_scores``, NaN where r is undefined) with its rule
    (``unit_rule``, :func:`voxel_rule`); a :class:`VoxelBenchmark` makes its table from its
    ``units`` part instead. Allen2022 cortex takes only the median r and the counts from
    here (it gives no ``reliability_per_voxel``) and normalizes by its own median
    reliability (module docstring of its benchmark).

    A reliability is a share of variance (a split-half reliability with the
    Spearman-Brown step, or :func:`across_trial_variance`), never its
    square root. With ``reliability_per_voxel`` the score is
    ``_signed_explained_variance(m, C)``: m the median r and C the median reliability
    over the same voxels (the order of brainscore_vision: median, then normalize).
    Give the reliability as :func:`across_trial_variance` returns it, and a selection of it as
    ``restated(F, F[mask])``: a vector whose numbers changed after its statement was made is
    refused, as in :func:`benchmark_score`. The ceiling of the score then states what it is.
    In the value step of a :class:`VoxelBenchmark` this is the score of one participant: its
    ceiling keeps the mark ``bound_to``, which the class checks before it takes the mean.
    The median over the voxels of ``_signed_explained_variance(r_i, c_i)`` is stated
    beside it (``median_of_voxel_values``; a voxel with a reliability at or below 0 has no
    value of its own and is not in that median). Without it the median r is normalized the
    same way by ``benchmark.ceiling`` when that is measured, and is the score when it
    is not. ``benchmark.ceiling`` must then be a reliability, a share of variance: a
    bound in correlation units (its square root) gives a wrong value, and this
    function cannot tell the two apart.

    No voxel that counts is an error, and so is a median reliability that is not above 0:
    the message names the cause.
    """
    r = np.asarray(per_voxel_r)
    if units is not None and r.ndim != 1:          # one median over the voxels: one fold, as its rule states
        raise ValueError(f'per_voxel_r holds one r for each voxel (one fold) when units are given; got the shape '
                         f'{r.shape}')
    if reliability_per_voxel is not None:
        checked_status(benchmark, reliability_per_voxel)
    counts = voxel_counted(r, reliability_per_voxel)
    table = {} if units is None else {           # checked with the score, as every table (benchmark_score)
        'unit_scores': unit_rows(**voxel_units(r, reliability_per_voxel), **units),
        'unit_rule': voxel_rule(benchmark, reliability_per_voxel is not None)}
    if reliability_per_voxel is not None:
        statement = dict(reliability_per_voxel.attrs)       # what the ceiling is (_ceilings)
        reliability_per_voxel = np.asarray(reliability_per_voxel, dtype=float)
    kept = r[counts]
    if not kept.size:
        raise ValueError(
            f'no voxel counts: of {r.size} scored voxels, {int(np.isfinite(r).sum())} have a finite r'
            + ('' if reliability_per_voxel is None else
               f' and {int(counts.sum())} of those also a finite reliability')
            + '; there is nothing to take the median of.')
    median_r = float(np.median(kept))
    if reliability_per_voxel is not None:
        reliability = reliability_per_voxel[counts]
        ceiling = float(np.median(reliability))
        ceiling = Score(ceiling, attrs={**statement, 'bound_to': digest(ceiling)})
        if not float(ceiling) > 0:
            raise ValueError(f'the median reliability of the {kept.size} voxels that count is {float(ceiling):g}: there '
                             'is no ceiling to divide by. Select reliable voxels on rows that are not scored.')
        own = reliability > 0
        score = benchmark_score(
            benchmark, value=float(_signed_explained_variance(median_r, float(ceiling))),
            raw=median_r, metric='median_per_voxel_pearson_r', ceiling=ceiling,
            ceiling_aggregation='median_over_voxels', unit=_NORMALIZED_UNIT,
            median_of_voxel_values=float(np.median(
                _signed_explained_variance(kept[own], reliability[own]))), **table)
    else:
        measured = not math.isnan(float(benchmark.ceiling))
        score = benchmark_score(
            benchmark, raw=median_r, metric='median_per_voxel_pearson_r',
            value=float(_signed_explained_variance(median_r, float(benchmark.ceiling))) if measured else None,
            ceiling_aggregation='scalar', unit=_NORMALIZED_UNIT if measured else _RAW_UNIT, **table)
    if _OF_ONE_PARTICIPANT.get():
        score.attrs['ceiling'].attrs['bound_to'] = digest(score.attrs['ceiling'])
    score.attrs['mean_r'] = float(np.mean(kept))
    score.attrs['n_voxels_scored'] = int(counts.sum())
    score.attrs['n_voxels_excluded'] = int(r.size - counts.sum())
    return score


# The fields of a unit rule. The two forms of the normalization are one formula; the square is computed in two
# ways, which differ in the last bit of about one value in a thousand, so the rule names the one its benchmark uses.
_MEDIAN_CEILING = 'median of the counted units'
_SCALAR_CEILING = 'the ceiling of the benchmark (ceiling_value)'
_TIMES_ITSELF = 'sign(m) * m * m / C'           # numpy: the square of a 0-d array is m * m (voxel_score)
_POWER = 'sign(m) * pow(m, 2) / C'              # Python floats: m ** 2 is pow(m, 2) (Allen2022)
_NORMALIZATIONS = {
    'none': None,
    _TIMES_ITSELF: lambda m, c: float(_signed_explained_variance(m, c)),
    _POWER: lambda m, c: float(np.sign(m)) * m ** 2 / c,
}
_FOLDS = 'mean of the fold values'
_PARTICIPANTS = 'mean of the participant values'


def unit_rule(unit_value: str, *, ceiling: str = 'none', normalization: str = 'none',
              ceiling_value: Optional[float] = None) -> dict:
    """The rule that makes the number of a score from its ``unit_scores``, as plain fields.

    For each participant and each fold, over the units that count (``counted``): ``unit_value`` m, the
    ``'median'`` or the ``'mean'`` of r; with a ``normalization`` (``'sign(m) * m * m / C'`` or
    ``'sign(m) * pow(m, 2) / C'``) the value is m normalized by C, the ``ceiling``: the median ceiling of the same
    units (``'median of the counted units'``) or one number for the benchmark (``ceiling_value``). Then the mean
    over the folds, then the mean over the participants.
    """
    if unit_value not in ('median', 'mean'):
        raise ValueError(f"unit_value is 'median' or 'mean', not {unit_value!r}")
    if normalization not in _NORMALIZATIONS:
        raise ValueError(f'normalization is one of {list(_NORMALIZATIONS)}, not {normalization!r}')
    if (normalization == 'none') != (ceiling == 'none') or ceiling not in ('none', _MEDIAN_CEILING, _SCALAR_CEILING):
        raise ValueError(f"ceiling is 'none' (with normalization 'none'), {_MEDIAN_CEILING!r} or {_SCALAR_CEILING!r}; "
                         f'got ceiling {ceiling!r} with normalization {normalization!r}')
    if (ceiling == _SCALAR_CEILING) != (ceiling_value is not None):
        raise ValueError('ceiling_value is the ceiling of the benchmark: give it with that ceiling only')
    if ceiling_value is not None and (isinstance(ceiling_value, (bool, np.bool_)) or not isinstance(
            ceiling_value, (int, float, np.integer, np.floating)) or not math.isfinite(ceiling_value)
            or not ceiling_value > 0):
        raise ValueError(f'ceiling_value is the divisor of the rule, a finite number above 0; got {ceiling_value!r}')
    return {'unit_value': unit_value, 'ceiling': ceiling, 'ceiling_value': ceiling_value,
            'normalization': normalization, 'folds': _FOLDS, 'participants': _PARTICIPANTS}


def checked_rule(rule: Mapping) -> dict:
    """``rule`` given as plain fields (``unit_value``, and ``ceiling``, ``normalization`` and ``ceiling_value`` where
    they apply; ``folds`` and ``participants`` may be left out), checked and completed as :func:`unit_rule` gives it."""
    fields = ('unit_value', 'ceiling', 'ceiling_value', 'normalization', 'folds', 'participants')
    unknown = sorted(set(rule) - set(fields))
    if unknown or 'unit_value' not in rule:
        raise ValueError(f'a unit rule has the fields {list(fields)} (unit_value required); got {sorted(rule)}')
    whole = unit_rule(rule['unit_value'], ceiling=rule.get('ceiling', 'none'),
                      normalization=rule.get('normalization', 'none'), ceiling_value=rule.get('ceiling_value'))
    for field in ('folds', 'participants'):
        if field in rule and rule[field] != whole[field]:
            raise ValueError(f'{field} of a unit rule is {whole[field]!r}, not {rule[field]!r}')
    return whole


def _text_labels(values) -> np.ndarray:
    """``np.asarray(values).astype(str)`` for the labels of a response, on numpy 2 too: a MultiIndex level made of a
    text column of pandas 3 has the variable-width text of numpy 2 (kind 'T'), which casts to a fixed width only
    through objects."""
    labels = np.asarray(values)
    return (labels.astype(object) if labels.dtype.kind == 'T' else labels).astype(str)


def _unit_array(name: str, value, shape: tuple, kinds: str, expected: str) -> np.ndarray:
    """``value`` as an array of exactly ``shape`` and of a dtype kind in ``kinds``, else an error that names the field,
    the expected shape and type, and what was given. Nothing is broadcast, cast or rounded."""
    array = np.asarray(value)
    # Text also comes as objects, and as the variable-width text of numpy 2 ('T': a label of a pandas 3 table).
    if array.dtype.kind in 'OT' and kinds == 'U' and array.size and all(isinstance(item, str) for item in array.flat):
        array = _text_labels(array)
    if array.shape != shape:
        raise ValueError(f'{name} holds {expected}, the shape {shape}; got the shape {array.shape}')
    if array.dtype.kind not in kinds:
        raise ValueError(f'{name} holds {expected}; got the dtype {array.dtype}')
    return array


def unit_rows(participant: str, r, *, space: str, index, counted, ceiling=None, fold=None, hemisphere=None,
              region=None) -> xr.Dataset:
    """The rows of ``unit_scores`` of one participant (module docstring).

    ``r`` (floats), ``counted`` (booleans) and ``ceiling`` (numbers) hold one value for each unit (one fold, ``all``),
    or folds x units with the labels ``fold``; ``counted`` and ``ceiling`` have the shape of ``r``, or ``counted`` is
    one ``True`` or ``False`` for every unit. ``r`` keeps its dtype: the number is computed in it. ``ceiling`` None:
    NaN (none measured). ``index`` (integers at or above 0: the place of each unit in ``space``), ``hemisphere`` and
    ``region`` (strings) hold one value for each unit. A value of another shape or type is an error that names its
    field: nothing is broadcast, cast or rounded.
    """
    for name, value in (('participant', participant), ('space', space)):
        if not isinstance(value, str) or not value:
            raise ValueError(f'{name} is a name (a string); got {value!r}')
    given = np.asarray(r)
    if given.ndim not in (1, 2) or given.dtype.kind != 'f':
        raise ValueError(f'r holds floats, one for each unit or folds x units; got the shape {given.shape} and the '
                         f'dtype {given.dtype}')
    shape, r = given.shape, (given[None] if given.ndim == 1 else given)
    n_units = r.shape[1]
    fold = ('all',) if fold is None else tuple(fold)
    if len(fold) != r.shape[0] or len(set(fold)) != len(fold) or not all(isinstance(label, str) for label in fold):
        raise ValueError(f'fold holds {r.shape[0]} different labels (strings), one for each fold of r; got {fold!r}')
    if isinstance(counted, (bool, np.bool_)):          # one value for every unit, given as one
        counted = np.full(r.shape, bool(counted))
    else:
        counted = _unit_array('counted', counted, shape, 'b', 'booleans in the shape of r').reshape(r.shape)
    if ceiling is None:
        ceiling = np.full(r.shape, np.nan, dtype=r.dtype)
    else:
        ceiling = _unit_array('ceiling', ceiling, shape, 'fiu', 'numbers in the shape of r').reshape(r.shape)
    index = _unit_array('index', index, (n_units,), 'iu', 'one integer for each unit')
    if index.size and index.min() < 0:
        raise ValueError(f'index holds places in the space, at or above 0; got {int(index.min())}')
    coords = {'participant': np.full(n_units, participant), 'space': np.full(n_units, space),
              'index': index.astype(np.int64)}
    coords.update({name: _unit_array(name, value, (n_units,), 'U', 'one string for each unit')
                   for name, value in (('hemisphere', hemisphere), ('region', region)) if value is not None})
    return xr.Dataset({name: (('fold', 'unit'), value) for name, value in
                       (('r', r), ('ceiling', ceiling), ('counted', counted))},
                      coords={'fold': list(fold), **{name: ('unit', value) for name, value in coords.items()}})


_UNIT_COORDS, _OPTIONAL_COORDS = ('participant', 'space', 'index'), ('hemisphere', 'region')
_ROW_FIELDS = ('participant', 'r', 'counted', 'space', 'index')
_OPTIONAL_ROW_FIELDS = ('ceiling', 'fold', *_OPTIONAL_COORDS)


def _as_table(rows):
    """The table of ``unit_scores`` given as plain rows (one mapping, or a list of mappings in the order of the
    participants) or as the table itself; any other value is left for :func:`checked_table` to refuse."""
    if isinstance(rows, xr.Dataset):
        return rows
    if isinstance(rows, Mapping):
        rows = [rows]
    if not isinstance(rows, (list, tuple)) or not rows or not all(isinstance(row, Mapping) for row in rows):
        return rows
    for row in rows:
        missing = [field for field in _ROW_FIELDS if field not in row]
        unknown = sorted(set(row) - set(_ROW_FIELDS) - set(_OPTIONAL_ROW_FIELDS))
        if missing or unknown:
            raise ValueError(f'the rows of unit_scores have the fields {list(_ROW_FIELDS)} and where they apply '
                             f'{list(_OPTIONAL_ROW_FIELDS)}; missing {missing}, unknown {unknown}')
    return join_unit_rows([unit_rows(**row) for row in rows])


def checked_table(table, rule: Mapping) -> tuple:
    """``(table, rule)`` of a score, checked against each other: ``table`` is the Dataset of :func:`unit_rows` and
    :func:`join_unit_rows` (``r``, ``ceiling`` and ``counted`` on ``fold`` x ``unit``, the fold labels, the unit
    coordinates ``participant``, ``space``, ``index`` and where they apply ``hemisphere`` and ``region``), each
    participant has a counted unit in each fold, and a rule that normalizes by the median ceiling has a finite ceiling
    at each counted unit. ``rule`` is completed by :func:`checked_rule`. Every path to a score with a table
    (``benchmark_score``) goes through here, so ``region_score`` can read every table it is given."""
    rule = checked_rule(rule)
    if not isinstance(table, xr.Dataset):
        raise ValueError(f'unit_scores is an xarray Dataset (unit_rows, join_unit_rows); got {type(table).__name__}')
    if sorted(table.data_vars) != ['ceiling', 'counted', 'r']:
        raise ValueError(f'unit_scores holds the variables r, ceiling and counted; got {sorted(table.data_vars)}')
    for name, kinds, expected in (('r', 'f', 'floats'), ('ceiling', 'f', 'floats'), ('counted', 'b', 'booleans')):
        if table[name].dims != ('fold', 'unit') or table[name].dtype.kind not in kinds:
            raise ValueError(f'unit_scores {name} holds {expected} on (fold, unit); got {table[name].dims} '
                             f'of the dtype {table[name].dtype}')
    names = set(table.coords)
    if not {'fold', *_UNIT_COORDS} <= names or not names <= {'fold', *_UNIT_COORDS, *_OPTIONAL_COORDS}:
        raise ValueError(f'unit_scores has the coordinates fold, {", ".join(_UNIT_COORDS)} and where they apply '
                         f'{", ".join(_OPTIONAL_COORDS)}; got {sorted(names)}')
    if table['fold'].dims != ('fold',) or any(table[name].dims != ('unit',) for name in names - {'fold'}):
        raise ValueError('unit_scores has fold on the folds and each other coordinate on the units')
    if not table.sizes['fold'] or not table.sizes['unit']:
        raise ValueError(f'unit_scores has no row: {dict(table.sizes)}')
    if table['index'].dtype.kind not in 'iu' or int(table['index'].min()) < 0:
        raise ValueError('unit_scores index holds integers at or above 0')
    if len(set(table['fold'].values.tolist())) != table.sizes['fold'] or any(
            table[name].dtype.kind != 'U' for name in ('fold', 'participant', 'space')):
        raise ValueError('unit_scores has different fold labels and holds fold, participant and space as strings')
    counted, participants = table['counted'].values, table['participant'].values
    for participant in dict.fromkeys(participants.tolist()):
        if not counted[:, participants == participant].any(axis=1).all():
            raise ValueError(f'unit_scores: {participant} has a fold in which no unit counts')
    if rule['ceiling'] == _MEDIAN_CEILING:
        if not np.isfinite(table['ceiling'].values[counted]).all():
            raise ValueError(f"the rule normalizes by the {_MEDIAN_CEILING}: each counted unit needs a finite "
                             'ceiling in unit_scores')
        for participant in dict.fromkeys(participants.tolist()):          # the divisor of region_score
            for fold, label in enumerate(table['fold'].values):
                rows = (participants == participant) & counted[fold]
                # a unit at or below 0 stays if the median is above 0
                _divisor(float(np.median(table['ceiling'].values[fold][rows])), participant, label)
    return table, rule


def _divisor(c: float, participant, fold) -> float:
    """The ceiling ``c`` of a participant's selected units in a fold, refused unless finite and above 0: the check
    of the benchmarks before they divide."""
    if not (math.isfinite(c) and c > 0):
        raise ValueError(f'{participant}, fold {fold}: the ceiling of the selected units is {c}: no ceiling to '
                         'divide by.')
    return c


def join_unit_rows(rows) -> xr.Dataset:
    """``unit_scores`` of several participants: their rows (:func:`unit_rows`) one after the other, in the order
    given (the order of the mean over the participants)."""
    rows = list(rows)
    if not rows:
        raise ValueError('no participant has rows: there is no table of the units')
    if len(rows) == 1:
        return rows[0]
    folds, names = list(rows[0]['fold'].values), sorted(name for name in rows[0].coords if name != 'fold')
    for other in rows[1:]:
        if list(other['fold'].values) != folds or sorted(n for n in other.coords if n != 'fold') != names:
            raise ValueError('the rows of the participants have other folds or other coordinates')
    return xr.Dataset({name: (('fold', 'unit'), np.concatenate([row[name].values for row in rows], axis=1))
                       for name in ('r', 'ceiling', 'counted')},
                      coords={'fold': folds, **{name: ('unit', np.concatenate([row[name].values for row in rows]))
                                                for name in names}})


def _selected(table: xr.Dataset, mask) -> np.ndarray:
    count = table.sizes['unit']
    if mask is None:
        return np.ones(count, dtype=bool)
    if isinstance(mask, Mapping):
        selected = np.ones(count, dtype=bool)
        for name, wanted in mask.items():
            if name not in table.coords or 'unit' not in table[name].dims:
                raise KeyError(f'the table of the units has no coordinate {name!r}; it has '
                               f'{sorted(c for c in table.coords if "unit" in table[c].dims)}')
            wanted = [wanted] if isinstance(wanted, (str, Real)) else list(wanted)
            selected &= np.isin(table[name].values, wanted)
        return selected
    selected = np.asarray(mask)
    if selected.dtype != bool or selected.shape != (count,):
        raise ValueError(f'a mask is a mapping of coordinate to values, or a boolean array of the {count} units; '
                         f'got {selected.dtype} of the shape {selected.shape}')
    return selected


def region_score(score, mask=None) -> float:
    """The number of ``score`` from its table of the units (``unit_scores``) and its rule (``unit_rule``), on every
    unit (``mask`` None: the number of the score, to the bit) or on the units ``mask`` selects: a boolean array with
    one value for each row of the table, or a mapping of a coordinate of the table to a value or a list of values
    (for example ``{'region': 'V1'}``, ``{'hemisphere': 'lh'}`` or ``{'space': 'fsaverage', 'index': [...]}``).

    A region score is the same rule on fewer units: for each participant and fold, the value over the selected
    units that count; the mean over the folds; the mean over the participants. A participant with no selected unit
    is left out; a fold of a participant whose selected units include none that counts is an error, and so is a
    ceiling of the selected units at or below 0 (a unit with a ceiling of 0 stays in both medians, as in Allen2022).
    """
    try:
        table, rule = score.attrs['unit_scores'], score.attrs['unit_rule']
    except KeyError:
        raise KeyError('the score has no table of the units (unit_scores and unit_rule): only a benchmark that '
                       'scores many brain units states one') from None
    selected = _selected(table, mask)
    participants = table['participant'].values
    r, ceiling, counted = (table[name].values for name in ('r', 'ceiling', 'counted'))
    normalize = _NORMALIZATIONS[rule['normalization']]
    values = []
    for participant in dict.fromkeys(participants[selected].tolist()):
        own = selected & (participants == participant)
        of_folds = []
        for fold in range(r.shape[0]):
            rows = own & counted[fold]
            kept = r[fold][rows]
            if not kept.size:
                raise ValueError(f'{participant}, fold {table["fold"].values[fold]}: of {int(own.sum())} selected '
                                 'units none counts; there is nothing to take the value of')
            m = float(np.median(kept)) if rule['unit_value'] == 'median' else float(np.mean(kept))
            if normalize is not None:
                c = _divisor(float(np.median(ceiling[fold][rows])) if rule['ceiling'] == _MEDIAN_CEILING
                             else float(rule['ceiling_value']), participant, table['fold'].values[fold])
                m = normalize(m, c)
            of_folds.append(m)
        values.append(float(np.mean(of_folds)))
    if not values:
        raise ValueError('the mask selects no unit of the table')
    return float(np.mean(values))

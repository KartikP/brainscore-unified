"""The attributes every unified benchmark score carries, written in one place.

A benchmark builds its score with :func:`benchmark_score`; ``score()`` then adds
what pre-flight and the run know. A reader finds the same facts under the same
keys on every unified score:

- ``raw``: a ``Score``, the metric value before any ceiling normalization;
- ``ceiling``: a ``Score``, the reference the benchmark holds. When no ceiling
  is measured it is :func:`not_estimated` (NaN, ``attrs['status'] ==
  'not_estimated'``); a ceiling of 1.0 never means "none";
- ``reference``: written when the ceiling is :func:`not_estimated`: what the raw
  value is read against (human data, a criterion or reference models), in the
  benchmark's own words (Contract Rule 5.13);
- ``normalized``: ``True`` when the score is the raw value normalized by a measured
  ceiling (``raw / ceiling`` by default; a voxel score takes the unit of
  :func:`voxel_score`, stated in its ``unit``), ``False`` when the score is the raw
  value (Communication Rule 2.4: the two never share a column). It follows from the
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

The voxel benchmarks share two functions here: :func:`noise_ceiling` (the voxelwise
noise ceiling from repeated trials) and :func:`voxel_score` (the median r over the
voxels, normalized with :func:`_signed_explained_variance` when a reliability is measured:
the one unit of a normalized voxel score, ``_NORMALIZED_UNIT``).
"""
import math
from collections.abc import Mapping
from numbers import Real
from typing import Optional

import numpy as np

from brainscore_core.metrics import Score


# The attributes benchmark_score writes; a caller cannot set them.
_DERIVED = ('raw', 'ceiling', 'normalized', 'metric', 'benchmark_version', 'leaderboard_eligible',
            'n_trials', 'n_valid', 'n_invalid', 'n_missing', 'counts_by_condition',
            'answer_policy', 'result_validity', 'result_validity_reason', 'reference')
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


def benchmark_score(benchmark, *, raw: float, metric: str, ceiling: Optional[Score] = None,
                    value: Optional[float] = None, answers=None, answer_policy: Optional[str] = None,
                    invalid_limit: Optional[float] = None, **attrs) -> Score:
    """The score of ``benchmark`` with the common attributes, then ``attrs``.

    The value is ``raw / ceiling`` when the ceiling is measured and ``raw`` when
    it is :func:`not_estimated`; ``normalized`` says which. ``ceiling`` defaults
    to ``benchmark.ceiling``; pass it only when the score used another reference
    (for example the median of per-voxel reliabilities). Pass ``value`` only when
    the value is not ``raw / ceiling`` (for example the normalized value of
    :func:`voxel_score`, or a mean over participants); it needs a measured
    ceiling. ``attrs`` cannot hold the attributes this function writes (``normalized``, ``benchmark_version``, ...), and a NaN ceiling
    must be :func:`not_estimated`.

    ``answers`` (a stored behavior answer, a list of them, or a mapping of condition to
    answer; a behavior score of a benchmark this benchmark runs stands for its answer)
    adds the counts of the trial states, ``answer_policy`` (required with it)
    and ``result_validity`` against ``invalid_limit`` (a share; none by default, and
    then ``result_validity`` is ``'no limit stated'``).
    """
    reserved = sorted(set(attrs) & set(_DERIVED))
    if reserved:
        raise TypeError(f'benchmark_score writes {reserved} itself; do not pass them')
    if ceiling is None:
        ceiling = benchmark.ceiling
    if not isinstance(ceiling, Score):
        ceiling = Score(float(ceiling))
    normalized = not math.isnan(float(ceiling))
    if not normalized and (ceiling.attrs.get('status') != 'not_estimated' or 'reference' not in ceiling.attrs):
        raise ValueError('the ceiling is NaN but not not_estimated(); pass not_estimated(reference) '
                         'for a benchmark that measures no ceiling')
    if value is None:
        value = float(raw) / float(ceiling) if normalized else float(raw)
    elif not normalized:
        raise ValueError('value is for a normalized score; it needs a measured ceiling')
    score = Score(value)
    score.attrs['raw'] = raw if isinstance(raw, Score) else Score(float(raw))
    score.attrs['ceiling'] = ceiling
    score.attrs['normalized'] = normalized
    score.attrs['metric'] = metric
    score.attrs['benchmark_version'] = benchmark.version
    if not normalized:
        score.attrs['reference'] = ceiling.attrs['reference']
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


def noise_ceiling(responses: np.ndarray, image: np.ndarray, viewing: np.ndarray, n: int = 3) -> tuple:
    """``(noise ceiling per voxel in percent, images used)`` from trials x voxels; ``viewing`` is the
    place of each trial among the answered trials of its image (``things.answered_viewing`` of the
    CNeuroMod plugin, 0: no response). An image counts when it has exactly ``n`` answered trials,
    also when shown more often.

    The method of St-Laurent et al. (2026), Scientific Data 13:141 (p.5-6), as the paper's
    ``GLMsingle_noiseceilings.py`` computes it: the responses of each viewing z-scored per voxel
    over the images; the noise variance is the variance over the ``n`` viewings (n - 1), averaged
    over images; signal = 1 - noise (not below 0); NC = 100 ncsnr^2 / (ncsnr^2 + 1/n). A shift and
    scale per voxel cancel. ``NC / 100`` is the reliability of the mean of the ``n`` viewings, a share
    of variance: the reliability that :func:`voxel_score` takes.
    """
    image = np.asarray(image).astype(str)
    labels, counts = np.unique(image[viewing > 0], return_counts=True)
    used = np.isin(image, labels[counts == n])
    cube = np.stack([responses[used & (viewing == place)][np.argsort(image[used & (viewing == place)], kind='stable')]
                     for place in range(1, n + 1)], axis=1)                         # images x places x voxels
    cube = (cube - cube.mean(axis=0)) / cube.std(axis=0)                            # per repetition, over images
    noise = np.sqrt(np.mean(np.var(cube, axis=1, ddof=1), axis=0))
    snr = np.sqrt(np.clip(1 - noise ** 2, 0, None)) / noise
    return np.nan_to_num(100 * snr ** 2 / (snr ** 2 + 1 / n)), int(np.sum(counts == n))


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


def voxel_score(benchmark, per_voxel_r, reliability_per_voxel: Optional[np.ndarray] = None) -> Score:
    """The score of a voxel benchmark from the held-out r of each scored voxel.

    ``per_voxel_r`` holds one value per scored voxel, in voxel order. One rule
    for the voxels of Lahner2024 and StLaurent2026: a voxel
    counts when its r is finite and, given ``reliability_per_voxel``, its reliability is
    finite and above zero. A voxel with a constant response has no correlation;
    a voxel with a reliability at or below zero has no ceiling. Such a voxel is
    left out of every median and the mean and counted in ``n_voxels_excluded``,
    as the Algonauts2025 benchmark leaves out a constant parcel. The attribute
    ``per_voxel_r`` keeps every scored voxel (NaN where r is undefined). Allen2022
    cortex takes only the median r and the counts from here (it gives no
    ``reliability_per_voxel``) and normalizes by its own median reliability, in
    which a vertex with a reliability of 0 stays (module docstring of its benchmark).

    A reliability is a share of variance (a split-half reliability with the
    Spearman-Brown step, or a noise ceiling in percent divided by 100), never its
    square root. With ``reliability_per_voxel`` the score is
    ``_signed_explained_variance(m, C)``: m the median r and C the median reliability
    over the same voxels (the order of brainscore_vision: median, then normalize).
    The median over the voxels of ``_signed_explained_variance(r_i, c_i)`` is stated
    beside it (``median_of_voxel_values``). Without it the median r is normalized the
    same way by ``benchmark.ceiling`` when that is measured, and is the score when it
    is not. ``benchmark.ceiling`` must then be a reliability, a share of variance: a
    bound in correlation units (its square root) gives a wrong value, and this
    function cannot tell the two apart.

    No voxel that counts is an error: the message names the cause.
    """
    r = np.asarray(per_voxel_r)
    counts = np.isfinite(r)
    if reliability_per_voxel is not None:
        reliability_per_voxel = np.asarray(reliability_per_voxel, dtype=float)
        counts &= np.isfinite(reliability_per_voxel) & (reliability_per_voxel > 0)
    kept = r[counts]
    if not kept.size:
        raise ValueError(
            f'no voxel counts: of {r.size} scored voxels, {int(np.isfinite(r).sum())} have a finite r'
            + ('' if reliability_per_voxel is None else
               f' and {int(counts.sum())} of those also a finite reliability above 0')
            + '; there is nothing to take the median of.')
    median_r = float(np.median(kept))
    if reliability_per_voxel is not None:
        ceiling = float(np.median(reliability_per_voxel[counts]))
        score = benchmark_score(
            benchmark, value=float(_signed_explained_variance(median_r, ceiling)),
            raw=median_r, metric='median_per_voxel_pearson_r', ceiling=Score(ceiling),
            ceiling_aggregation='median_over_voxels', unit=_NORMALIZED_UNIT,
            median_of_voxel_values=float(np.median(
                _signed_explained_variance(kept, reliability_per_voxel[counts]))))
    else:
        measured = not math.isnan(float(benchmark.ceiling))
        score = benchmark_score(
            benchmark, raw=median_r, metric='median_per_voxel_pearson_r',
            value=float(_signed_explained_variance(median_r, float(benchmark.ceiling))) if measured else None,
            ceiling_aggregation='scalar', unit=_NORMALIZED_UNIT if measured else _RAW_UNIT)
    score.attrs['mean_r'] = float(np.mean(kept))
    score.attrs['n_voxels_scored'] = int(counts.sum())
    score.attrs['n_voxels_excluded'] = int(r.size - counts.sum())
    score.attrs['per_voxel_r'] = r   # exposed for bootstrap CIs and surface maps
    return score

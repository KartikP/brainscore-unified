"""The table of the units (``unit_scores``) and its rule (``unit_rule``): every benchmark of many brain units states
its result for each unit in this one form, and ``region_score`` makes its number from it, to the bit.

The rules are tested on made-up tables against the numbers of the families (``voxel_score``, the fold value of
Allen2022, the means of ``VoxelBenchmark``); the families' own tests check ``region_score(score) == float(score)`` on
their scores. Every table here is built through public names, as a plugin builds it: plain rows and plain rule fields
given to ``benchmark_score``, ``voxel_score`` or ``VoxelBenchmark``. The last tests read the registry: a benchmark
built on ``VoxelBenchmark`` or ``voxel_score`` states the table.
"""
import ast
import inspect
import math
import pickle
import textwrap
import warnings

import numpy as np
import pytest

import brainscore
from brainscore.benchmarks import VoxelBenchmark, benchmark_score, not_estimated, region_score, voxel_score
from brainscore_core.metrics import Score
from tests.benchmark_stand_in import StandInBenchmark, stated

pytestmark = pytest.mark.unit

# Registered benchmarks of many units outside the table, each with its reason.
NOT_IN_THE_TABLE = {
    'Gifford2022': 'scalp EEG: its units are sensors at time points, not brain places; outside the first change',
}


def _r(rng, count, dtype=np.float64):
    r = rng.normal(0.2, 0.2, count).astype(dtype)
    r[rng.random(count) < 0.05] = np.nan                         # constant units: no correlation
    return r


def _stand_in(ceiling=None):
    return StandInBenchmark(ceiling=not_estimated('a stand-in reference') if ceiling is None else stated(ceiling))


MEDIAN = {'unit_value': 'median'}
PER_VOXEL = {'unit_value': 'median', 'ceiling': 'median of the counted units', 'normalization': 'sign(m) * m * m / C'}


def _rows(participant, r, **fields) -> dict:
    """The rows of one participant as plain values, the form a plugin gives."""
    return {'participant': participant, 'r': r, **fields}


def _scored(rows, rule=None, value=0.0):
    """A score of ``value`` with the table of ``rows`` (a mapping or a list of them) and ``rule``, as benchmark_score
    builds and checks it."""
    return benchmark_score(_stand_in(), raw=value, metric='r', unit_scores=rows,
                           unit_rule=MEDIAN if rule is None else rule)


def _complete(unit_value, ceiling='none', normalization='none', ceiling_value=None) -> dict:
    """A rule as a score states it: the fields given, and the two fixed means."""
    return {'unit_value': unit_value, 'ceiling': ceiling, 'ceiling_value': ceiling_value,
            'normalization': normalization,
            'folds': 'mean of the fold values', 'participants': 'mean of the participant values'}


def _voxel_counted(r, reliability=None):
    """The voxels that count in voxel_score: a finite r and, given a reliability, a finite one."""
    counted = np.isfinite(r)
    if reliability is not None:
        counted &= np.isfinite(np.asarray(reliability, dtype=float))
    return counted


def _allen_fold_value(r, ceiling, selected):
    """The value of one fit of Allen2022 (its module docstring): the medians of r and of the internal consistency over
    the same vertices (an r, a ceiling and selected; a ceiling of 0 stays), then sign(m) * m ** 2 / C in floats."""
    kept = np.isfinite(r) & np.isfinite(ceiling) & selected
    m, c = float(np.median(r[kept])), float(np.median(ceiling[kept]))
    if not c > 0:
        raise ValueError(f'the internal consistency of the test repetitions is {c}: no ceiling to divide by.')
    return float(np.sign(m)) * m ** 2 / c


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('measured', ['per voxel', 'benchmark', 'none'])
def test_voxel_score_and_its_table_give_the_same_bits(measured, dtype):
    for seed in range(50):
        rng = np.random.default_rng(seed)
        count = int(rng.integers(5, 400))
        r = _r(rng, count, dtype)
        reliability = rng.uniform(-0.2, 1.0, count).astype(dtype) if measured == 'per voxel' else None  # some <= 0
        benchmark = _stand_in(0.37 if measured == 'benchmark' else None)
        score = voxel_score(benchmark, r, None if reliability is None else stated(reliability),
                            units={'participant': 'p', 'space': 'fsaverage5', 'index': np.arange(count)})
        table = score.attrs['unit_scores']
        assert table['r'].dtype == dtype and np.array_equal(table['counted'].values[0], _voxel_counted(r, reliability))
        assert score.attrs['unit_rule'] == {
            'per voxel': _complete('median', 'median of the counted units', 'sign(m) * m * m / C'),
            'benchmark': _complete('median', 'the ceiling of the benchmark (ceiling_value)', 'sign(m) * m * m / C',
                                   0.37),
            'none': _complete('median')}[measured]
        assert region_score(score) == float(score), seed


def test_the_mean_of_a_participant_counts_an_undefined_unit_when_its_rule_says_so():
    """Algonauts2027: the mean over every parcel; one undefined parcel makes the participant NaN, and the number."""
    r = np.array([0.1, np.nan, 0.3], dtype=np.float32)
    score = _scored([_rows('a', r, counted=np.ones(3, bool), space='cneuromod2026', index=np.arange(3)),
                     _rows('b', r + 1, counted=np.ones(3, bool), space='cneuromod2026', index=np.arange(3))],
                    {'unit_value': 'mean'}, float('nan'))
    assert math.isnan(region_score(score))
    assert region_score(score, {'index': [0, 2]}) == float(np.mean([float(np.mean(r[[0, 2]])),
                                                                    float(np.mean(r[[0, 2]] + 1))]))


def test_folds_then_participants_give_the_bits_of_allen2022():
    """The value of each fold in Python floats (pow(m, 2), as Allen2022), the mean over the folds, then over the
    participants, as ``VoxelBenchmark``. On this machine pow(m, 2) and m * m differ in the last bit for about one
    m in a thousand: the rule names which one its benchmark uses."""
    from brainscore.benchmarks.allen2022 import benchmark as allen
    rows, values = [], []
    for seed, participant in enumerate(('subj01', 'subj02', 'subj03')):
        rng = np.random.default_rng(seed)
        r, ceiling = rng.normal(0.3, 0.2, (5, 300)), rng.uniform(0, 1, (5, 300))
        r[:, :3] = np.nan
        ceiling[:, 5:8] = 0.0                                   # a ceiling of 0 stays in both medians
        selected = rng.random(300) < 0.8
        values.append(float(np.mean([_allen_fold_value(r[k], ceiling[k], selected) for k in range(5)])))
        rows.append(_rows(participant, r, ceiling=ceiling, counted=np.isfinite(r) & np.isfinite(ceiling) & selected,
                          fold=tuple(allen.CUTS[:5]), space='fsaverage', index=np.arange(300)))
    score = _scored(rows, allen.UNIT_RULE, float(np.mean(values)))
    assert region_score(score) == float(score)
    other = dict(allen.UNIT_RULE, normalization='sign(m) * m * m / C')
    score.attrs['unit_rule'] = other                # the other square: equal to rounding, not always to the bit
    assert region_score(score) == pytest.approx(float(score), rel=1e-12)


def test_a_mask_with_a_ceiling_at_0_is_the_error_of_allen2022_not_a_division_by_0():
    """The case of the review: three counted vertices, one with a ceiling of 0. The 0 stays in both medians; a
    selection whose median ceiling is 0 is the ValueError that Allen2022 gives for the same vertices."""
    r, ceilings = np.array([0.4, 0.5, 0.6]), np.array([0.0, 0.5, 0.6])
    score = _scored(_rows('subj01', r, ceiling=ceilings, counted=True, space='fsaverage', index=np.arange(3)),
                    _allen_rule(), 0.5)
    assert region_score(score) == 0.5
    for vertices in ([True, True, False], [True, True, True], [False, True, True]):
        selected = np.array(vertices)
        assert region_score(score, selected) == _allen_fold_value(r, ceilings, selected)
    assert region_score(score, np.array([True, True, False])) == pytest.approx(0.45 ** 2 / 0.25)   # the 0 counts
    with pytest.raises(ValueError, match='no ceiling to divide by'):
        _allen_fold_value(r, ceilings, np.array([True, False, False]))
    with pytest.raises(ValueError, match='no ceiling to divide by'):
        region_score(score, {'index': 0})


def test_a_mask_selects_rows_by_coordinate_or_by_a_boolean_array_in_each_participant_space():
    """Native-space voxels differ for each participant: an index means a voxel of its own participant only."""
    rng = np.random.default_rng(3)
    first = _rows('sub-01', rng.normal(size=6), counted=np.ones(6, bool), space='native-T1w',
                  index=np.array([4, 9, 11, 20, 21, 30]), region=np.array(['V1', 'V1', 'V2', 'V2', 'FFA', 'FFA']))
    second = _rows('sub-02', rng.normal(size=4), counted=np.ones(4, bool), space='native-T1w',
                   index=np.array([0, 4, 5, 9]), region=np.array(['V1', 'V2', 'V2', 'FFA']))
    score = _scored([first, second])
    v1 = np.array([True, True, False, False, False, False, True, False, False, False])
    by_region = region_score(score, {'region': 'V1'})
    assert by_region == region_score(score, v1)
    assert by_region == float(np.mean([float(np.median(first['r'][:2])), float(second['r'][0])]))
    assert region_score(score, {'participant': 'sub-02', 'index': 4}) == float(second['r'][1])
    with pytest.raises(ValueError, match='selects no unit'):
        region_score(score, {'region': 'MT'})
    with pytest.raises(KeyError, match='no coordinate'):
        region_score(score, {'hemisphere': 'lh'})
    with pytest.raises(ValueError, match='boolean array'):
        region_score(score, np.ones(3, bool))


def test_a_selection_without_a_counted_unit_is_an_error_and_a_score_without_a_table_says_so():
    score = _scored(_rows('p', np.array([0.1, np.nan]), counted=np.array([True, False]), space='s',
                          index=np.arange(2)), value=0.1)
    with pytest.raises(ValueError, match='none counts'):
        region_score(score, {'index': 1})
    with pytest.raises(KeyError, match='no table of the units'):
        region_score(Score(0.1))


def test_the_table_survives_pickle_and_states_what_arithmetic_loses():
    """The table rides in the attributes: a pickle keeps it. ``Score.sel`` and ``mean`` are not needed for it; the
    arithmetic of xarray on a score may drop the attributes, the table with them (read it from the score itself)."""
    rng = np.random.default_rng(4)
    score = voxel_score(_stand_in(), _r(rng, 50, np.float32), units={'participant': 'p', 'space': 'fsaverage5',
                                                                     'index': np.arange(50)})
    again = pickle.loads(pickle.dumps(score))
    assert again.attrs['unit_scores'].identical(score.attrs['unit_scores'])
    assert again.attrs['unit_rule'] == score.attrs['unit_rule'] and region_score(again) == float(score)


def test_the_rows_and_the_rule_refuse_what_is_not_their_form():
    with pytest.raises(ValueError, match='fold holds'):
        _scored(_rows('p', np.zeros((2, 3)), counted=True, space='s', index=np.arange(3)))
    with pytest.raises(ValueError, match='one integer for each unit'):
        _scored(_rows('p', np.zeros(3), counted=True, space='s', index=np.arange(4)))
    with pytest.raises(ValueError, match='other folds'):
        _scored([_rows('a', np.zeros(2), counted=True, space='s', index=np.arange(2)),
                 _rows('b', np.zeros((2, 2)), counted=True, space='s', index=np.arange(2), fold=('f1', 'f2'))])
    with pytest.raises(ValueError, match='unknown \\[.atlas.'):
        _scored(_rows('p', np.zeros(2), counted=True, space='s', index=np.arange(2), atlas='a'))
    one_row = _rows('p', np.array([0.1]), counted=True, space='s', index=np.arange(1))
    with pytest.raises(ValueError, match="'median' or 'mean'"):
        _scored(one_row, {'unit_value': 'max'})
    with pytest.raises(ValueError, match='ceiling'):
        _scored(one_row, {'unit_value': 'median', 'normalization': 'sign(m) * m * m / C'})
    with pytest.raises(TypeError, match='pass both'):
        benchmark_score(_stand_in(), raw=0.1, metric='r', unit_scores=one_row)
    with pytest.raises(ValueError, match='both or neither'):
        VoxelBenchmark('x', region='cortex', participants=('p',), data=None, fit=None, value=None, stated=None,
                       bibtex='', stimuli=lambda: None, units=lambda r, part: {})


_ROW = dict(r=np.array([0.1, 0.9]), counted=np.array([True, True]), space='fsaverage5', index=np.array([0, 1]))


@pytest.mark.parametrize('change, field', [
    ({'counted': np.array([True])}, 'counted'),                       # a short vector is not broadcast
    ({'counted': [1, 0]}, 'counted'),                                 # numbers are not booleans
    ({'counted': np.array([[True, True], [True, True]])}, 'counted'),
    ({'ceiling': np.array([0.5])}, 'ceiling'),                        # a short ceiling is not broadcast
    ({'ceiling': 0.5}, 'ceiling'),                                    # no scalar ceiling
    ({'index': np.array([0.4, 1.5])}, 'index'),                       # a fractional index is not made whole
    ({'index': np.array([0.0, 1.0])}, 'index'),                       # floats, even whole ones
    ({'index': np.array([0])}, 'index'),
    ({'index': np.array([-1, 1])}, 'index'),
    ({'index': np.array([True, False])}, 'index'),
    ({'r': np.array([1, 2])}, 'r'),                                   # r holds floats
    ({'r': np.zeros((1, 1, 2))}, 'r'),
    ({'hemisphere': np.array(['lh'])}, 'hemisphere'),
    ({'region': np.array([1, 2])}, 'region'),
    ({'space': 5}, 'space'),
    ({'fold': ('a', 'b')}, 'fold'),
])
def test_rows_of_another_shape_or_type_are_refused_and_the_error_names_the_field(change, field):
    with pytest.raises(ValueError, match=f'^{field} '):
        _scored(_rows('p', **{**_ROW, **change}))


def test_one_counted_value_for_every_unit_is_distinct_from_a_short_vector():
    for counted in (True, np.bool_(True)):
        table = _scored(_rows('p', **{**_ROW, 'counted': counted})).attrs['unit_scores']
        assert table['counted'].values.tolist() == [[True, True]]
    with pytest.raises(ValueError, match='^counted '):
        _scored(_rows('p', **{**_ROW, 'counted': [True]}))
    rows = _scored(_rows('p', np.array([[0.1, 0.9], [0.2, 0.8]]), counted=np.array([[True, False], [True, True]]),
                         ceiling=np.ones((2, 2)), fold=('f1', 'f2'), space='s', index=[3, 4],
                         region=np.array(['V1', 'V2'], dtype=object))).attrs['unit_scores']
    assert rows['counted'].values.tolist() == [[True, False], [True, True]]
    assert rows['index'].values.tolist() == [3, 4] and rows['region'].values.tolist() == ['V1', 'V2']


def test_the_voxel_benchmark_of_the_review_refuses_a_short_counted_row():
    """The case of the review: r [0.1, 0.9] at [0, 1] and counted [True] was taken and gave 0.5 in region_score."""
    from tests.test_benchmarks.test_voxel_benchmark import _data, _fit, _model, _stimuli

    def value(benchmark, r, part):
        return None, float(np.nanmedian(r)), None, {}

    benchmark = VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data, fit=_fit, value=value,
        stated=lambda layers, fitted: {}, bibtex='', unit_rule={'unit_value': 'median'},
        units=lambda r, part: {'r': r, 'counted': np.isfinite(r)[:1], 'space': 'fsaverage5',
                               'index': np.arange(len(r))})
    with pytest.raises(ValueError, match='^counted holds booleans in the shape of r'):
        brainscore.score(_model(), benchmark, check_mem=False)


def test_voxel_score_with_units_takes_one_fold_of_r():
    """The case of the review: two folds of r gave one median over both (0.35) and a table whose rule gave 0.5."""
    with pytest.raises(ValueError, match='^per_voxel_r holds one r for each voxel'):
        voxel_score(_stand_in(), np.array([[0.1, 0.2, 0.3], [0.4, 0.8, 0.9]]),
                    units=dict(participant='p', space='s', index=[0, 1, 2], fold=['a', 'b']))
    score = voxel_score(_stand_in(), np.array([0.1, 0.2, 0.3]), units=dict(participant='p', space='s', index=[0, 1, 2]))
    assert float(score) == 0.2 == region_score(score)


def _table(**change):
    """A table built as benchmark_score builds it (with a rule that it fits), for the cases that alter it."""
    rows = dict(r=np.array([0.4, 0.5, 0.6]), ceiling=np.array([0.0, 0.5, 0.6]), counted=True, space='fsaverage',
                index=np.arange(3))
    return _scored(_rows('subj01', **{**rows, **change})).attrs['unit_scores']


def _allen_rule():
    from brainscore.benchmarks.allen2022.benchmark import UNIT_RULE
    return UNIT_RULE


@pytest.mark.parametrize('table, message', [
    ({}, 'missing \\[.participant.'),                                         # the cases of the review
    (0.5, 'an xarray Dataset'),
    (_table()[['r']].isel(fold=0), 'the variables r, ceiling and counted'),
    (_table().drop_vars('ceiling'), 'the variables r, ceiling and counted'),
    (_table().assign(extra=_table()['r']), 'the variables r, ceiling and counted'),
    (_table().transpose('unit', 'fold'), 'on \\(fold, unit\\)'),
    (_table().assign(counted=_table()['counted'].astype(int)), 'counted holds booleans'),
    (_table().drop_vars('space'), 'the coordinates'),
    (_table().assign_coords(atlas=('unit', ['a', 'b', 'c'])), 'the coordinates'),
    (_table().assign_coords(index=('unit', [0.0, 1.0, 2.0])), 'index holds integers'),
    (_table().isel(unit=[]), 'no row'),
    (_rows('subj01', np.array([0.4, 0.5, 0.6]), ceiling=np.array([0.0, 0.5, 0.6]), counted=np.zeros(3, bool),
           space='fsaverage', index=np.arange(3)), 'no unit counts'),
    (_table(ceiling=None), 'needs a finite ceiling'),                           # the Allen rule without a ceiling
    (_table(ceiling=np.array([np.nan, 0.5, 0.6])), 'needs a finite ceiling'),
])
def test_a_score_with_a_table_that_does_not_fit_its_rule_is_refused_when_it_is_built(table, message):
    with pytest.raises(ValueError, match=message):
        benchmark_score(_stand_in(), raw=0.2, metric='r', unit_scores=table, unit_rule=_allen_rule())


@pytest.mark.parametrize('ceiling', [np.array([-0.1, 0.0]), np.array([0.0, 0.0])])
def test_a_median_ceiling_at_or_below_0_is_refused_when_the_score_is_built(ceiling):
    """The cases of the review: with the Allen rule these rows were taken, and region_score failed on reuse."""
    table = _rows('subj01', np.array([0.1, 0.9]), ceiling=ceiling, counted=True, space='fsaverage', index=np.arange(2))
    with pytest.raises(ValueError, match='no ceiling to divide by'):
        benchmark_score(_stand_in(), raw=0.2, metric='r', unit_scores=table, unit_rule=_allen_rule())


def test_a_voxel_benchmark_with_a_median_ceiling_at_or_below_0_is_refused():
    from tests.test_benchmarks.test_voxel_benchmark import _data, _fit, _model, _stimuli, _value
    benchmark = VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data, fit=_fit, value=_value,
        stated=lambda layers, fitted: {}, bibtex='', unit_rule=_allen_rule(),
        units=lambda r, part: dict(r=r, ceiling=np.where(np.arange(len(r)) % 2, -0.1, 0.0), counted=np.isfinite(r),
                                   space='fsaverage5', index=np.arange(len(r))))
    with pytest.raises(ValueError, match='no ceiling to divide by'):
        brainscore.score(_model(), benchmark, check_mem=False)


@pytest.mark.filterwarnings('ignore:overflow encountered:RuntimeWarning')
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_a_median_ceiling_that_overflows_to_inf_is_refused(dtype):
    """The cases of the review: the median of two finite ceilings at the largest float is inf."""
    top = np.finfo(dtype).max
    table = _rows('subj01', np.array([0.25, 0.75], dtype=dtype), ceiling=np.array([top, top], dtype=dtype),
                  counted=True, space='fsaverage', index=np.arange(2))
    with pytest.raises(ValueError, match='is inf: no ceiling to divide by'):
        benchmark_score(_stand_in(), raw=0.2, metric='r', unit_scores=table, unit_rule=_allen_rule())
    if dtype == np.float64:          # voxel_score takes the median in float64: a float32 maximum does not overflow
        with pytest.raises(ValueError, match='is inf: no ceiling to divide by'):
            voxel_score(_stand_in(), np.array([0.25, 0.75]), stated(np.array([top, top])),
                        units={'participant': 'p', 'space': 's', 'index': [0, 1]})
    table = _rows('subj01', np.array([0.25, 0.75, 0.5], dtype=dtype), counted=True, space='fsaverage',
                  ceiling=np.array([top, top, 0.4], dtype=dtype), index=np.arange(3))
    score = benchmark_score(_stand_in(), raw=0.2, metric='r', unit_scores=table, unit_rule=_allen_rule())
    with pytest.raises(ValueError, match='is inf: no ceiling to divide by'):        # a finite median in the table
        region_score(score, {'index': [0, 1]})


def test_single_units_at_or_below_0_stay_when_the_median_ceiling_is_above_0():
    table = _table(ceiling=np.array([-0.1, 0.5, 0.6]))
    score = benchmark_score(_stand_in(), raw=0.5, metric='r', unit_scores=table, unit_rule=_allen_rule())
    assert region_score(score) == float(np.sign(0.5)) * 0.5 ** 2 / 0.5


@pytest.mark.parametrize('ceiling_value', [0, 0.0, -1, float('nan'), float('inf'), 'oops', True])
def test_a_scalar_ceiling_is_a_finite_number_above_0(ceiling_value):
    rule = {'unit_value': 'median', 'ceiling': 'the ceiling of the benchmark (ceiling_value)',
            'normalization': 'sign(m) * m * m / C', 'ceiling_value': ceiling_value}
    with pytest.raises(ValueError, match='^ceiling_value is the divisor'):
        benchmark_score(_stand_in(), raw=0.2, metric='r', unit_scores=_table(ceiling=None), unit_rule=rule)
    with pytest.raises(ValueError, match='^ceiling_value is the divisor'):        # the rule of a VoxelBenchmark
        VoxelBenchmark('x', region='cortex', participants=('p',), data=None, fit=None, value=None, stated=None,
                       bibtex='', stimuli=lambda: None, units=lambda r, part: {}, unit_rule=rule)
    score = benchmark_score(_stand_in(), raw=0.2, metric='r', unit_scores=_table(ceiling=None),
                            unit_rule=dict(rule, ceiling_value=0.5))
    assert score.attrs['unit_rule']['ceiling_value'] == 0.5


@pytest.mark.parametrize('table', [
    _scored(_rows('subj01', np.full((2, 3), 0.5), ceiling=np.full((2, 3), 0.5), counted=True, space='fsaverage',
                  index=np.arange(3), fold=('a', 'b'))).attrs['unit_scores'].assign_coords(fold=['a', 'a']),  # a twice
    _table().assign_coords(space=('unit', [1, 2, 3])),                           # a space that is not a name
])
def test_a_direct_table_with_repeated_fold_labels_or_a_space_that_is_not_a_name_is_refused(table):
    with pytest.raises(ValueError, match='different fold labels'):
        benchmark_score(_stand_in(), raw=0.2, metric='r', unit_scores=table, unit_rule=_allen_rule())


def test_a_table_without_a_ceiling_fits_a_rule_without_one_and_the_rule_is_completed():
    score = benchmark_score(_stand_in(), raw=0.5, metric='r', unit_scores=_table(ceiling=None),
                            unit_rule={'unit_value': 'median'})
    assert score.attrs['unit_rule'] == _complete('median') and region_score(score) == 0.5


@pytest.mark.filterwarnings('ignore:overflow encountered:RuntimeWarning')
def test_every_path_to_a_table_checks_it_with_the_score():
    """voxel_score and VoxelBenchmark build their score with benchmark_score: a table that does not fit its rule is
    refused on each path with the error of the table check."""
    from tests.test_benchmarks.test_voxel_benchmark import _data, _fit, _model, _stimuli, _value
    top = np.finfo(np.float64).max
    with pytest.raises(ValueError, match='is inf: no ceiling to divide by'):
        voxel_score(_stand_in(), np.array([0.2, 0.4]), stated(np.array([top, top])),
                    units={'participant': 'p', 'space': 'fsaverage5', 'index': [0, 1]})
    benchmark = VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data, fit=_fit, value=_value,
        stated=lambda layers, fitted: {}, bibtex='', unit_rule=PER_VOXEL,
        units=lambda r, part: dict(r=r, ceiling=np.full(len(r), top), counted=np.isfinite(r), space='fsaverage5',
                                   index=np.arange(len(r))))
    with pytest.raises(ValueError, match='is inf: no ceiling to divide by'):
        brainscore.score(_model(), benchmark, check_mem=False)


def test_the_plain_rows_of_lahner2024_give_the_table_of_voxel_score_to_the_bit():
    """Lahner2024 states its rows as voxel_score reads them (the reliability in float64, the voxels that count): on
    made-up voxels with undefined r and reliabilities at or below 0, NaN or inf, in float32 and float64, its rows
    and rule give the table and the rule that voxel_score with units gives."""
    from brainscore.benchmarks.lahner2024.benchmark import PER_VOXEL_RULE, voxel_rows
    units = {'participant': 'p', 'space': 'fsaverage5'}
    for seed in range(30):
        rng = np.random.default_rng(seed)
        dtype = (np.float32, np.float64)[seed % 2]
        count = int(rng.integers(5, 300))
        r = _r(rng, count, dtype)
        reliability = rng.uniform(-0.2, 1.0, count).astype(dtype)
        reliability[rng.random(count) < 0.05] = (np.nan, np.inf)[seed % 2]
        index = np.arange(count)
        expected = voxel_score(_stand_in(), r, stated(reliability), units={**units, 'index': index})
        own = _scored({**units, **voxel_rows(r, reliability), 'index': index}, PER_VOXEL_RULE, float(expected))
        assert own.attrs['unit_scores'].identical(expected.attrs['unit_scores']), seed
        assert own.attrs['unit_rule'] == expected.attrs['unit_rule'] and region_score(own) == float(expected)
        plain = voxel_score(_stand_in(), r, units={**units, 'index': index})
        assert _scored({**units, **voxel_rows(r), 'index': index}).attrs['unit_scores'].identical(
            plain.attrs['unit_scores'])


def test_a_voxel_benchmark_whose_rows_lack_the_ceiling_of_its_rule_is_refused():
    """The Allen rule with plain rows without a ceiling: an all-NaN ceiling was taken and failed only on reuse."""
    from tests.test_benchmarks.test_voxel_benchmark import _data, _fit, _model, _stimuli, _value
    benchmark = VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data, fit=_fit, value=_value,
        stated=lambda layers, fitted: {}, bibtex='', unit_rule=_allen_rule(),
        units=lambda r, part: dict(r=r, counted=np.isfinite(r), space='fsaverage5', index=np.arange(len(r))))
    with pytest.raises(ValueError, match='needs a finite ceiling'):
        brainscore.score(_model(), benchmark, check_mem=False)


def _table_score(space, index):
    return _scored(_rows('sub-01', np.array([0.5]), counted=True, space=space, index=np.array([index])), value=0.5)


@pytest.mark.parametrize('space, index, refusal', [
    ('native-T1w', 19, 'in the space'),          # a voxel of a participant's own grid is not a vertex
    ('schaefer1000', 19, 'in the space'),        # a parcel is not a vertex
    ('fsaverage', 19, 'in the space'),           # another surface
    ('fsaverage5', 20484, 'outside'),            # past the last vertex
])
def test_the_vertex_map_refuses_a_table_of_another_space_or_outside_its_grid(space, index, refusal):
    from brainscore.visualization.brain_map import vertex_surface_map
    with pytest.raises(ValueError, match=refusal):          # refused before nilearn is imported: no download
        vertex_surface_map(_table_score(space, index), resolution='fsaverage5')


@pytest.mark.parametrize('space, index, refusal', [
    ('native-T1w', 19, 'in the space'),
    ('fsaverage5', 19, 'in the space'),
    ('schaefer400', 19, 'in the space'),         # another atlas size
    ('schaefer1000', 1000, 'outside'),
])
def test_the_parcel_map_refuses_a_table_of_another_space_or_outside_its_atlas(space, index, refusal):
    from brainscore.visualization.brain_map import cortical_surface_map
    with pytest.raises(ValueError, match=refusal):
        cortical_surface_map(_table_score(space, index), n_parcels=1000)


@pytest.fixture
def drawn(monkeypatch):
    """The two renderers with the surface and the atlas replaced by small made-up ones: no download. Returns the list
    of the values each draw gets."""
    import sys
    import types
    from brainscore.visualization import brain_map
    drawn = []
    fsavg = {f'{kind}_{side}': None for kind in ('infl', 'sulc') for side in ('left', 'right')}
    datasets = types.SimpleNamespace(fetch_surf_fsaverage=lambda mesh: fsavg)
    nilearn = types.ModuleType('nilearn')
    nilearn.datasets, nilearn.plotting = datasets, types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'nilearn', nilearn)
    monkeypatch.setitem(sys.modules, 'nilearn.datasets', datasets)
    monkeypatch.setitem(sys.modules, 'nilearn.plotting', nilearn.plotting)
    monkeypatch.setattr(brain_map, '_safe_plot_surf',
                        lambda plotting, surf, values, **kw: drawn.append(values) or 'figure')
    labels = np.array([0, 1, 2, 3])          # each vertex of a hemisphere in a parcel; 0 is the background
    monkeypatch.setattr(brain_map, 'fetch_schaefer_fsaverage_annot',
                        lambda **kw: (labels, labels, [b'Background'] + [b'p'] * 500, [b'Background'] + [b'p'] * 500))
    return drawn


def test_each_renderer_draws_a_table_of_its_own_space(drawn):
    from brainscore.visualization import cortical_surface_map, vertex_surface_map
    assert vertex_surface_map(_table_score('fsaverage5', 19), resolution='fsaverage5') == 'figure'
    assert drawn[-1].size == 10242 and drawn[-1][19] == 0.5 and np.isnan(np.delete(drawn[-1], 19)).all()
    assert cortical_surface_map(_table_score('schaefer1000', 1), n_parcels=1000) == 'figure'
    assert drawn[-1][2] == 0.5 and np.isnan(drawn[-1][[0, 1, 3]]).all()      # parcel 1 has the annot label 2


def test_a_surface_map_reads_the_r_of_one_participant_from_the_table(drawn):
    """The mean over the folds of the participant at its places; NaN elsewhere; an array is drawn as it is."""
    from brainscore.visualization import vertex_surface_map
    one = _rows('a', np.array([[0.1, 0.2], [0.3, 0.4]]), counted=True, space='fsaverage5', index=np.array([3, 7]),
                fold=('f1', 'f2'))
    vertex_surface_map(_scored(one), resolution='fsaverage5')
    assert np.allclose(drawn[-1][[3, 7]], [0.2, 0.3]) and np.isnan(np.delete(drawn[-1], [3, 7])).all()
    plain = np.arange(20484.0)
    vertex_surface_map(plain, resolution='fsaverage5')
    assert np.array_equal(drawn[-1], plain[:10242])
    both = _scored([one, _rows('b', np.array([[0.5, 0.6], [0.5, 0.6]]), counted=True, space='fsaverage5',
                               index=np.arange(2), fold=('f1', 'f2'))])
    with pytest.raises(ValueError, match='name the one'):
        vertex_surface_map(both, resolution='fsaverage5')
    vertex_surface_map(both, resolution='fsaverage5', participant='b')
    assert drawn[-1][1] == pytest.approx(0.6) and np.isnan(drawn[-1][3])


def _voxel_score_calls_without_units(source: str) -> list:
    """The lines of ``source`` that call ``voxel_score`` without a table: no ``units=``, or ``units=None``."""
    tree = ast.parse(textwrap.dedent(source))
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'id', getattr(node.func, 'attr', None)) == 'voxel_score':
            units = {keyword.arg: keyword.value for keyword in node.keywords}.get('units')
            if units is None or (isinstance(units, ast.Constant) and units.value is None):
                lines.append(node.lineno)
    return lines


def _without_the_table(benchmark) -> bool:
    """A ``VoxelBenchmark`` with no ``units`` part or no rule (the class checks and completes a rule it is given)."""
    rule = benchmark._unit_rule
    return (benchmark._unit_rows is None or not callable(benchmark._unit_rows) or not isinstance(rule, dict)
            or rule.get('folds') != 'mean of the fold values')


_OMITTED = """
class Benchmark:
    def __call__(self, r):
        return voxel_score(self, r, None)
"""


def test_the_registry_check_refuses_an_omitted_or_none_table_and_takes_a_stated_one():
    assert _voxel_score_calls_without_units(_OMITTED) == [4]
    assert _voxel_score_calls_without_units(_OMITTED.replace('None)', 'None, units=None)')) == [4]
    assert _voxel_score_calls_without_units(_OMITTED.replace('None)', 'None, ceiling=1)')) == [4]
    assert _voxel_score_calls_without_units(_OMITTED.replace('None)', "None, units={'participant': 'p'})")) == []
    parts = dict(region='cortex', participants=('p',), data=None, fit=None, value=None, stated=None, bibtex='',
                 stimuli=lambda: None)
    assert _without_the_table(VoxelBenchmark('x', **parts))
    assert not _without_the_table(VoxelBenchmark('x', **parts, units=lambda r, part: {}, unit_rule=MEDIAN))


@pytest.mark.integration
def test_every_registered_benchmark_of_many_units_states_the_table(monkeypatch):
    """A registered ``VoxelBenchmark`` has its ``units`` part and a valid rule; a benchmark class of its own that calls
    ``voxel_score`` passes it a ``units=`` that is not None. Benchmarks that need data that is not here are built where
    it is (the registry is read with the data that this machine has). The test below checks the scores themselves
    where the benchmarks run on made-up data."""
    monkeypatch.setenv('BS_INSTALL_DEPENDENCIES', 'no')
    checked, missing = [], []
    for identifier in sorted(brainscore.benchmark_registry):
        if any(identifier.startswith(family) for family in NOT_IN_THE_TABLE):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', DeprecationWarning)
                benchmark = brainscore.benchmark_registry[identifier]()
        except (FileNotFoundError, ImportError, brainscore.LoadError):       # local data or a library not here
            continue
        if isinstance(benchmark, VoxelBenchmark):
            checked.append(identifier)
            if _without_the_table(benchmark):
                missing.append(identifier)
        elif type(benchmark).__module__.startswith('brainscore.benchmarks.'):
            try:
                calls = _voxel_score_calls_without_units(inspect.getsource(type(benchmark)))
            except (OSError, TypeError):
                continue
            if calls or 'voxel_score' in inspect.getsource(type(benchmark)):
                checked.append(identifier)
            if calls:
                missing.append(f'{identifier} (lines {calls})')
    assert checked, 'no benchmark of many units was built: the check read nothing'
    assert missing == [], f'state unit_scores and unit_rule (docs/reference/scores.md) in {missing}'


LAHNER = sorted(key for key in brainscore.benchmark_registry if key.startswith('Lahner2024-'))


@pytest.mark.parametrize('identifier', LAHNER)
def test_each_registered_lahner2024_score_on_made_up_data_has_the_table(monkeypatch, tmp_path, identifier):
    """The result, not the keyword: every registered Lahner2024 benchmark (VoxelBenchmark forms and the class that
    calls ``voxel_score`` itself) scores made-up data, and its score holds the table that gives its number."""
    from tests.lahner_synthetic import Recorder, install
    install(monkeypatch, tmp_path)
    subject = Recorder({'vision:image', 'vision:video', 'audio'}, regions=('IT', 'A1'))
    score = brainscore.score(subject, brainscore.load_benchmark(identifier), check_mem=False)
    assert {'unit_scores', 'unit_rule'} <= set(score.attrs)
    assert set(score.attrs['unit_scores']['space'].values) == {'fsaverage5'}
    assert region_score(score) == float(score)


def test_the_time_resolved_lahner2024_score_on_made_up_data_has_the_table(monkeypatch, tmp_path):
    from brainscore.benchmarks.lahner2024.benchmark_timeresolved import Lahner2024BOLDMoments_timeresolved, RunBlocks
    from tests.lahner_synthetic import Recorder, install
    install(monkeypatch, tmp_path)
    benchmark = Lahner2024BOLDMoments_timeresolved(folds=RunBlocks(2),
                                                   identifier='Lahner2024-fMRI-naturalistic-timeresolved')
    score = benchmark(Recorder({'vision:video'}))
    assert {'unit_scores', 'unit_rule'} <= set(score.attrs)
    assert region_score(score) == float(score)


def test_the_text_of_numpy_2_is_text_for_a_unit():
    """A later xarray gives a text label of a pandas 3 table as ``StringDType``, which only numpy 2 has; objects that
    are all text stand for it on numpy 1. A number stays refused."""
    text = np.dtypes.StringDType() if hasattr(np.dtypes, 'StringDType') else object
    rows = _scored(_rows('p', **{**_ROW, 'region': np.array(['V1', 'V2'], dtype=text)})).attrs['unit_scores']
    assert rows['region'].dtype.kind == 'U' and rows['region'].values.tolist() == ['V1', 'V2']
    with pytest.raises(ValueError, match='^region holds one string'):
        _scored(_rows('p', **{**_ROW, 'region': [1, 2]}))

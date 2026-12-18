"""The table of the units (``unit_scores``) and its rule (``unit_rule``): every benchmark of many brain units states
its result for each unit in this one form, and ``region_score`` makes its number from it, to the bit.

The rules are tested on made-up tables against the code that makes the numbers of the families (``voxel_score``, the
fold value of Allen2022, the means of ``VoxelBenchmark``); the families' own tests check ``region_score(score) ==
float(score)`` on their scores.
"""
import math
import pickle

import numpy as np
import pytest

from brainscore.benchmarks import VoxelBenchmark, benchmark_score, not_estimated, region_score, voxel_score
from brainscore.benchmarks._score import join_unit_rows, unit_rows, unit_rule, voxel_counted, voxel_rule
from brainscore_core.metrics import Score
from tests.benchmark_stand_in import StandInBenchmark

pytestmark = pytest.mark.unit

def _r(rng, count, dtype=np.float64):
    r = rng.normal(0.2, 0.2, count).astype(dtype)
    r[rng.random(count) < 0.05] = np.nan                         # constant units: no correlation
    return r


def _stand_in(ceiling=None):
    return StandInBenchmark(ceiling=not_estimated('a stand-in reference') if ceiling is None else Score(ceiling))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('measured', ['per voxel', 'benchmark', 'none'])
def test_voxel_score_and_its_table_give_the_same_bits(measured, dtype):
    for seed in range(50):
        rng = np.random.default_rng(seed)
        count = int(rng.integers(5, 400))
        r = _r(rng, count, dtype)
        reliability = rng.uniform(-0.2, 1.0, count).astype(dtype) if measured == 'per voxel' else None  # some <= 0
        benchmark = _stand_in(0.37 if measured == 'benchmark' else None)
        score = voxel_score(benchmark, r, reliability, units={'participant': 'p', 'space': 'fsaverage5',
                                                              'index': np.arange(count)})
        table = score.attrs['unit_scores']
        assert table['r'].dtype == dtype and np.array_equal(table['counted'].values[0], voxel_counted(r, reliability))
        assert score.attrs['unit_rule'] == voxel_rule(benchmark, measured == 'per voxel')
        assert region_score(score) == float(score), seed


def test_the_mean_of_a_participant_counts_an_undefined_unit_when_its_rule_says_so():
    """Algonauts2027: the mean over every parcel; one undefined parcel makes the participant NaN, and the number."""
    r = np.array([0.1, np.nan, 0.3], dtype=np.float32)
    table = join_unit_rows([unit_rows('a', r, counted=np.ones(3, bool), space='cneuromod2026', index=range(3)),
                            unit_rows('b', r + 1, counted=np.ones(3, bool), space='cneuromod2026', index=range(3))])
    score = Score(float('nan'))
    score.attrs.update(unit_scores=table, unit_rule=unit_rule('mean'))
    assert math.isnan(region_score(score))
    assert region_score(score, {'index': [0, 2]}) == float(np.mean([float(np.mean(r[[0, 2]])),
                                                                    float(np.mean(r[[0, 2]] + 1))]))


def test_folds_then_participants_give_the_bits_of_allen2022():
    """The value of each fold in Python floats (``_value_of_one_fit``: pow(m, 2)), the mean over the folds, then over
    the participants, as ``VoxelBenchmark``. On this machine pow(m, 2) and m * m differ in the last bit for about one
    m in a thousand: the rule names which one its benchmark uses."""
    from brainscore.benchmarks.allen2022 import benchmark as allen
    rows, values = [], []
    for seed, participant in enumerate(('subj01', 'subj02', 'subj03')):
        rng = np.random.default_rng(seed)
        r, ceiling = rng.normal(0.3, 0.2, (5, 300)), rng.uniform(0, 1, (5, 300))
        r[:, :3] = np.nan
        ceiling[:, 5:8] = 0.0                                   # a ceiling of 0 stays in both medians
        selected = rng.random(300) < 0.8
        values.append(float(np.mean([allen._value_of_one_fit(_stand_in(), r[k], ceiling[k], selected)[0]
                                     for k in range(5)])))
        rows.append(unit_rows(participant, r, ceiling=ceiling, counted=np.isfinite(r) & np.isfinite(ceiling) & selected,
                              fold=allen.CUTS[:5], space='fsaverage', index=np.arange(300)))
    score = Score(float(np.mean(values)))
    score.attrs.update(unit_scores=join_unit_rows(rows), unit_rule=allen.UNIT_RULE)
    assert region_score(score) == float(score)
    other = dict(allen.UNIT_RULE, normalization='sign(m) * m * m / C')
    score.attrs['unit_rule'] = other                # the other square: equal to rounding, not always to the bit
    assert region_score(score) == pytest.approx(float(score), rel=1e-12)


def test_a_mask_selects_rows_by_coordinate_or_by_a_boolean_array_in_each_participant_space():
    """Native-space voxels differ for each participant: an index means a voxel of its own participant only."""
    rng = np.random.default_rng(3)
    first = unit_rows('sub-01', rng.normal(size=6), counted=np.ones(6, bool), space='native-T1w',
                      index=[4, 9, 11, 20, 21, 30], region=['V1', 'V1', 'V2', 'V2', 'FFA', 'FFA'])
    second = unit_rows('sub-02', rng.normal(size=4), counted=np.ones(4, bool), space='native-T1w', index=[0, 4, 5, 9],
                       region=['V1', 'V2', 'V2', 'FFA'])
    score = Score(0.0)
    score.attrs.update(unit_scores=join_unit_rows([first, second]), unit_rule=unit_rule('median'))
    v1 = np.array([True, True, False, False, False, False, True, False, False, False])
    by_region = region_score(score, {'region': 'V1'})
    assert by_region == region_score(score, v1)
    assert by_region == float(np.mean([float(np.median(first['r'].values[0, :2])), float(second['r'].values[0, 0])]))
    assert region_score(score, {'participant': 'sub-02', 'index': 4}) == float(second['r'].values[0, 1])
    with pytest.raises(ValueError, match='selects no unit'):
        region_score(score, {'region': 'MT'})
    with pytest.raises(KeyError, match='no coordinate'):
        region_score(score, {'hemisphere': 'lh'})
    with pytest.raises(ValueError, match='boolean array'):
        region_score(score, np.ones(3, bool))


def test_a_selection_without_a_counted_unit_is_an_error_and_a_score_without_a_table_says_so():
    score = Score(0.1)
    score.attrs.update(unit_scores=unit_rows('p', [0.1, np.nan], counted=[True, False], space='s', index=[0, 1]),
                       unit_rule=unit_rule('median'))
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
    with pytest.raises(ValueError, match='fold labels'):
        unit_rows('p', np.zeros((2, 3)), counted=True, space='s', index=range(3))
    with pytest.raises(ValueError, match='one value for each'):
        unit_rows('p', np.zeros(3), counted=True, space='s', index=range(4))
    with pytest.raises(ValueError, match='other folds'):
        join_unit_rows([unit_rows('a', np.zeros(2), counted=True, space='s', index=range(2)),
                        unit_rows('b', np.zeros((2, 2)), counted=True, space='s', index=range(2), fold=('f1', 'f2'))])
    with pytest.raises(ValueError, match="'median' or 'mean'"):
        unit_rule('max')
    with pytest.raises(ValueError, match='ceiling'):
        unit_rule('median', normalization='sign(m) * m * m / C')
    with pytest.raises(TypeError, match='pass both'):
        benchmark_score(_stand_in(), raw=0.1, metric='r', unit_scores=unit_rows('p', [0.1], counted=True, space='s',
                                                                                index=[0]))
    with pytest.raises(ValueError, match='both or neither'):
        VoxelBenchmark('x', region='cortex', participants=('p',), data=None, fit=None, value=None, stated=None,
                       bibtex='', stimuli=lambda: None, units=lambda r, part: {})

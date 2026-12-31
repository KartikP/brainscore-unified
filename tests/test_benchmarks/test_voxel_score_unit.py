"""One unit for a normalized voxel score: r squared over a reliability, as brainscore_vision's
``explained_variance``, with the sign of r kept, in the order median then normalize.

The registered voxel benchmarks need their data to run, so the unit is checked on ``voxel_score``
(the function that normalizes for Lahner2024 and StLaurent2026) and on the source of every benchmark
plugin (no ceiling or reliability goes through a square root). Allen2022 cortex gives the same unit from
its own code; its own tests check its value. No data, no weights.
"""
import ast
from pathlib import Path

import numpy as np
import pytest

import brainscore.benchmarks
from brainscore.benchmarks import not_estimated, voxel_score
from brainscore.validation.source_checks import ceiling_square_roots
from brainscore_core.metrics import Score
from tests.benchmark_stand_in import StandInBenchmark, stated

BENCHMARKS = Path(brainscore.benchmarks.__file__).resolve().parent   # also an installed package


def _benchmark(ceiling=None):
    return StandInBenchmark(ceiling=not_estimated('a stand-in reference') if ceiling is None else stated(ceiling), version=1,
                            voxel_mask=None)


@pytest.mark.parametrize('r', [[0.2, 0.5, 0.6, 0.3, 0.9], [-0.4, -0.1, 0.05, -0.3, 0.2]])
def test_value_is_the_signed_squared_median_r_over_the_median_reliability(r):
    r = np.array(r)
    reliability = np.array([0.5, 0.8, 0.6, 0.9, 0.7])
    score = voxel_score(_benchmark(0.7), r, stated(reliability))
    m, c = np.median(r), np.median(reliability)
    assert float(score) == pytest.approx(np.sign(m) * m ** 2 / c, rel=1e-12)
    assert float(score) != pytest.approx(np.median(r / np.sqrt(reliability)))   # not r over a square root
    assert float(score.attrs['raw']) == m and float(score.attrs['ceiling']) == c
    assert score.attrs['normalized'] is True and score.attrs['ceiling_aggregation'] == 'median_over_voxels'
    assert score.attrs['unit'].startswith('sign(m) * m ** 2 / reliability')
    assert score.attrs['median_of_voxel_values'] == pytest.approx(np.median(np.sign(r) * r ** 2 / reliability))


def test_a_negative_median_r_gives_a_negative_value():
    score = voxel_score(_benchmark(), np.array([-0.5, -0.3, 0.1]), stated(np.array([0.5, 0.5, 0.5])))
    assert float(score) == pytest.approx(-0.3 ** 2 / 0.5)


def test_a_scalar_reliability_takes_the_same_unit_and_none_gives_the_raw_r():
    r = np.array([0.2, 0.4, 0.6])
    measured = voxel_score(_benchmark(0.8), r)
    assert float(measured) == pytest.approx(0.4 ** 2 / 0.8) and measured.attrs['normalized'] is True
    assert measured.attrs['unit'] == voxel_score(_benchmark(), r, stated(np.ones(3))).attrs['unit']
    raw = voxel_score(_benchmark(), r)
    assert float(raw) == pytest.approx(0.4) and raw.attrs['normalized'] is False
    assert raw.attrs['unit'].startswith('Pearson r')


@pytest.mark.parametrize('ceiling,reliability,cause', [
    (0.7, np.array([np.nan, 0.5, np.inf]), '0 of those also a finite reliability'),   # per voxel
    (0.7, None, '0 have a finite r'),                                        # scalar, measured
    (None, None, '0 have a finite r'),                                       # raw
])
def test_no_voxel_that_counts_is_a_clear_error(ceiling, reliability, cause):
    r = np.array([0.2, np.nan, 0.4]) if reliability is not None else np.array([np.nan, np.inf, np.nan])
    with pytest.raises(ValueError, match='no voxel counts') as error:
        voxel_score(_benchmark(ceiling), r, None if reliability is None else stated(reliability))
    assert cause in str(error.value)


def test_a_reliability_of_zero_selects_no_voxel():
    """The reliability is measured on the scored rows: a voxel at 0 stays in the median r and in the median ceiling. Only
    the median of the values of the voxels leaves it out: it has no value of its own."""
    r, reliability = np.array([0.1, 0.3, 0.5, 0.7, np.nan]), np.array([0.0, 0.0, 0.4, 0.8, 0.9])
    score = voxel_score(_benchmark(), r, stated(reliability))
    assert float(score.attrs['raw']) == pytest.approx(0.4) and float(score.attrs['ceiling']) == pytest.approx(0.2)
    assert float(score) == pytest.approx(0.4 ** 2 / 0.2)
    assert (score.attrs['n_voxels_scored'], score.attrs['n_voxels_excluded']) == (4, 1)
    assert score.attrs['median_of_voxel_values'] == pytest.approx(np.median([0.25 / 0.4, 0.49 / 0.8]))


def test_a_median_reliability_of_zero_is_a_clear_error():
    with pytest.raises(ValueError, match='median reliability of the 3 voxels that count is 0: there is no ceiling'):
        voxel_score(_benchmark(), np.array([0.1, 0.3, 0.5]), stated(np.array([0.0, 0.0, 0.4])))


def _ceiling_square_roots(path: Path, root: Path = BENCHMARKS) -> list:
    """``<path>:<line>`` for each square root of a ceiling or a reliability in a file (the finder is in
    ``brainscore.validation.source_checks``; ``python -m brainscore.lint`` also runs it)."""
    return [f'{path.relative_to(root)}:{line}' for line in ceiling_square_roots(ast.parse(path.read_text()))]


def test_no_benchmark_divides_by_the_square_root_of_a_ceiling():
    """A voxel benchmark gives ``voxel_score`` the reliability, never its square root: r over the square root of
    the reliability is a second unit (the one this repository had before)."""
    files = [path for path in BENCHMARKS.rglob('*.py') if not path.name.startswith('test')]
    assert files
    found = [line for path in files for line in _ceiling_square_roots(path)]
    assert not found, f'square root of a ceiling or reliability at {found}: pass the reliability to voxel_score'


def test_the_source_check_finds_the_old_forms_and_not_a_reliability_or_an_error(tmp_path):
    old = tmp_path / 'old.py'
    old.write_text('import numpy as np\n'
                   'from numpy import sqrt as root\n'
                   'c = np.sqrt(noise_ceiling(x) / 100)\n'                         # 3: StLaurent2026 before
                   'def f(rel):\n    return np.sqrt(np.clip(rel, 0, 1))\n'        # 5: Lahner2024 before
                   'a = np.power(reliability, 0.5)\n'                               # 6
                   'b = reliability ** (1 / 2)\n'                                   # 7
                   'd = root(reliability)\n'                                        # 8
                   'reliability = cov / np.sqrt(var_a * var_b)\n'                   # a Pearson r: not flagged
                   'ceiling_error = np.std(c) / np.sqrt(n)\n'                       # a standard error: not flagged
                   'noise = np.sqrt(np.mean(v))\n'
                   'e = reliability ** 2\n')
    assert _ceiling_square_roots(old, tmp_path) == ['old.py:3', 'old.py:5', 'old.py:6', 'old.py:7', 'old.py:8']

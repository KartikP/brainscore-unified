"""One unit for a normalized voxel score: r squared over a reliability, as brainscore_vision's
``explained_variance``, with the sign of r kept, in the order median then normalize.

The registered voxel benchmarks need their data to run, so the unit is checked on ``voxel_score``
(the function that normalizes for Lahner2024 and StLaurent2026) and on the source of every benchmark
plugin (no ceiling or reliability goes through a square root). Allen2022 cortex gives the same unit from
its own code, with another rule for a reliability of 0; its own tests check its value. No data, no weights.
"""
import ast
import re
from pathlib import Path

import numpy as np
import pytest

import brainscore.benchmarks
from brainscore.benchmarks import not_estimated, voxel_score
from brainscore_core.metrics import Score
from tests.benchmark_stand_in import StandInBenchmark

BENCHMARKS = Path(brainscore.benchmarks.__file__).resolve().parent   # also an installed package
# A name that holds a ceiling or a reliability (``rel`` and ``nc`` as whole names).
CEILING_NAME = re.compile(r'ceiling|reliab|^rel$|^nc$', re.IGNORECASE)


def _benchmark(ceiling=None):
    return StandInBenchmark(ceiling=not_estimated('a stand-in reference') if ceiling is None else Score(ceiling), version=1,
                            voxel_mask=None)


@pytest.mark.parametrize('r', [[0.2, 0.5, 0.6, 0.3, 0.9], [-0.4, -0.1, 0.05, -0.3, 0.2]])
def test_value_is_the_signed_squared_median_r_over_the_median_reliability(r):
    r = np.array(r)
    reliability = np.array([0.5, 0.8, 0.6, 0.9, 0.7])
    score = voxel_score(_benchmark(0.7), r, reliability)
    m, c = np.median(r), np.median(reliability)
    assert float(score) == pytest.approx(np.sign(m) * m ** 2 / c, rel=1e-12)
    assert float(score) != pytest.approx(np.median(r / np.sqrt(reliability)))   # not r over a square root
    assert float(score.attrs['raw']) == m and float(score.attrs['ceiling']) == c
    assert score.attrs['normalized'] is True and score.attrs['ceiling_aggregation'] == 'median_over_voxels'
    assert score.attrs['unit'].startswith('sign(m) * m ** 2 / reliability')
    assert score.attrs['median_of_voxel_values'] == pytest.approx(np.median(np.sign(r) * r ** 2 / reliability))


def test_a_negative_median_r_gives_a_negative_value():
    score = voxel_score(_benchmark(), np.array([-0.5, -0.3, 0.1]), np.array([0.5, 0.5, 0.5]))
    assert float(score) == pytest.approx(-0.3 ** 2 / 0.5)


def test_a_scalar_reliability_takes_the_same_unit_and_none_gives_the_raw_r():
    r = np.array([0.2, 0.4, 0.6])
    measured = voxel_score(_benchmark(0.8), r)
    assert float(measured) == pytest.approx(0.4 ** 2 / 0.8) and measured.attrs['normalized'] is True
    assert measured.attrs['unit'] == voxel_score(_benchmark(), r, np.ones(3)).attrs['unit']
    raw = voxel_score(_benchmark(), r)
    assert float(raw) == pytest.approx(0.4) and raw.attrs['normalized'] is False
    assert raw.attrs['unit'].startswith('Pearson r')


@pytest.mark.parametrize('ceiling,reliability,cause', [
    (0.7, np.array([0.0, 0.5, -0.1]), 'also a finite reliability above 0'),   # per voxel
    (0.7, None, '0 have a finite r'),                                        # scalar, measured
    (None, None, '0 have a finite r'),                                       # raw
])
def test_no_voxel_that_counts_is_a_clear_error(ceiling, reliability, cause):
    r = np.array([0.2, np.nan, 0.4]) if reliability is not None else np.array([np.nan, np.inf, np.nan])
    with pytest.raises(ValueError, match='no voxel counts') as error:
        voxel_score(_benchmark(ceiling), r, reliability)
    assert cause in str(error.value)


def _is_half(node) -> bool:
    """Whether ``node`` is a constant expression equal to 0.5 (``0.5``, ``1 / 2``, ``.5``)."""
    allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop)
    if not all(isinstance(child, allowed) for child in ast.walk(node)):
        return False
    try:
        return eval(compile(ast.Expression(node), '<exponent>', 'eval'), {'__builtins__': {}}) == 0.5
    except Exception:
        return False


def _ceiling_square_roots(path: Path, root: Path = BENCHMARKS) -> list:
    """The lines of ``path`` that take a square root of a ceiling or a reliability: ``sqrt(x)`` (also under
    another name, ``from numpy import sqrt as root``), ``power(x, 0.5)``, ``pow(x, 0.5)`` or ``x ** 0.5`` (any
    constant exponent equal to 0.5, such as ``1 / 2``), where the operand ``x`` names a ceiling or a
    reliability (``CEILING_NAME``). A square root inside the computation of a reliability (a Pearson r over
    the square root of two variances) or of a standard error (over ``sqrt(n)``) is not flagged.

    It cannot catch: a square root of a value whose names do not say what it is (``share = nc / 100``, then
    ``np.sqrt(share)``); an exponent computed at run time; a bound loaded already in correlation units; a
    plugin outside ``brainscore/benchmarks``. It flags a square root of a value named as a ceiling that is
    not a normalization (for example ``np.sqrt(np.var(ceiling) / n)``)."""
    tree = ast.parse(path.read_text())
    sqrt_names = {'sqrt'} | {alias.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                             for alias in node.names if alias.name == 'sqrt' and alias.asname}

    def name_of(func):
        return getattr(func, 'attr', None) or getattr(func, 'id', None)

    def names(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | \
               {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}

    found = []
    for node in ast.walk(tree):
        operand = None
        if isinstance(node, ast.Call) and node.args:
            if name_of(node.func) in sqrt_names:
                operand = node.args[0]
            elif name_of(node.func) in ('power', 'pow', 'float_power') and len(node.args) == 2 \
                    and _is_half(node.args[1]):
                operand = node.args[0]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and _is_half(node.right):
            operand = node.left
        if operand is not None and any(CEILING_NAME.search(name) for name in names(operand)):
            found.append(node.lineno)
    return [f'{path.relative_to(root)}:{line}' for line in sorted(found)]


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

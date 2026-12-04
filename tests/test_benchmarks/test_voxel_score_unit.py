"""One unit for a normalized voxel score: r squared over a reliability, as brainscore_vision's
``explained_variance``, with the sign of r kept, in the order median then normalize.

The registered voxel benchmarks need their data to run, so the unit is checked on ``voxel_score``
(the one function that normalizes) and on the source of every benchmark plugin (no ceiling or
reliability goes through a square root). No data, no weights.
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
    return StandInBenchmark(ceiling=not_estimated() if ceiling is None else Score(ceiling), version=1,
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


def _ceiling_square_roots(path: Path, root: Path = BENCHMARKS) -> list:
    """The lines of ``path`` that take a square root (``sqrt(...)`` or ``** 0.5``) of a ceiling or a
    reliability: a name in the operand, or the target of the assignment."""
    tree = ast.parse(path.read_text())
    found = []

    def names(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | \
               {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}

    targets = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for child in ast.walk(node.value if node.value is not None else node):
                targets[id(child)] = names(node.targets[0] if isinstance(node, ast.Assign) else node.target)
    for node in ast.walk(tree):
        operand = None
        if isinstance(node, ast.Call) and (getattr(node.func, 'attr', None) == 'sqrt'
                                           or getattr(node.func, 'id', None) == 'sqrt') and node.args:
            operand = node.args[0]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and \
                isinstance(node.right, ast.Constant) and node.right.value == 0.5:
            operand = node.left
        if operand is None:
            continue
        named = names(operand) | targets.get(id(node), set())
        if any(CEILING_NAME.search(name) for name in named):
            found.append(node.lineno)
    return [f'{path.relative_to(root)}:{line}' for line in sorted(found)]


def test_no_benchmark_divides_by_the_square_root_of_a_ceiling():
    """A voxel benchmark gives ``voxel_score`` the reliability, never its square root: r over the square root of
    the reliability is a second unit (the one this repository had before)."""
    files = [path for path in BENCHMARKS.rglob('*.py') if not path.name.startswith('test')]
    assert files
    found = [line for path in files for line in _ceiling_square_roots(path)]
    assert not found, f'square root of a ceiling or reliability at {found}: pass the reliability to voxel_score'


def test_the_source_check_finds_the_old_forms(tmp_path):
    old = tmp_path / 'old.py'
    old.write_text('import numpy as np\n'
                   'c = np.sqrt(noise_ceiling(x) / 100)\n'
                   'def f(rel):\n    return np.sqrt(np.clip(rel, 0, 1))\n'
                   'ceiling = x ** 0.5\n'
                   'noise = np.sqrt(np.mean(v))\n')
    assert _ceiling_square_roots(old, tmp_path) == ['old.py:2', 'old.py:4', 'old.py:5']

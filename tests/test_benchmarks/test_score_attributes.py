"""Every unified benchmark score carries the same attributes, written in one place."""
import ast
import math
from pathlib import Path

import numpy as np
import pytest

from brainscore.benchmarks import benchmark_score, not_estimated
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.metrics import Score
from tests.architecture_support import plugin_test
from tests.benchmark_stand_in import stated

pytestmark = pytest.mark.unit

COMMON = ('raw', 'ceiling', 'normalized', 'metric', 'benchmark_version')


def _benchmark(ceiling):
    class Fixture(BenchmarkBase):
        def __call__(self, subject):
            raise AssertionError('not run')
    return Fixture(identifier='fixture', ceiling=ceiling, version=3, parent='behavior')


def test_a_normalized_score_carries_raw_ceiling_and_metric():
    benchmark = _benchmark(stated(0.8))
    score = benchmark_score(benchmark, raw=0.6, metric='accuracy', n_items=5)
    assert all(key in score.attrs for key in COMMON)
    assert float(score) == 0.6 / 0.8
    assert isinstance(score.attrs['raw'], Score) and float(score.attrs['raw']) == 0.6
    assert float(score.attrs['ceiling']) == 0.8 and score.attrs['ceiling'].attrs['status'] == 'unbiased'
    assert score.attrs['normalized'] is True and score.attrs['metric'] == 'accuracy'
    assert score.attrs['benchmark_version'] == 3
    assert score.attrs['n_items'] == 5


def test_a_raw_score_carries_the_not_estimated_ceiling():
    score = benchmark_score(_benchmark(not_estimated('a stand-in reference')), raw=0.2, metric='r')
    assert float(score) == 0.2
    assert score.attrs['normalized'] is False
    assert math.isnan(float(score.attrs['ceiling']))
    assert score.attrs['ceiling'].attrs['status'] == 'not_estimated'


def test_another_reference_is_kept_as_a_score():
    score = benchmark_score(_benchmark(not_estimated('a stand-in reference')), raw=0.4, metric='r', ceiling=stated(0.8))
    assert isinstance(score.attrs['ceiling'], Score) and float(score.attrs['ceiling']) == 0.8
    assert float(score) == 0.4 / 0.8 and score.attrs['normalized'] is True


def test_a_per_target_value_needs_a_measured_ceiling():
    score = benchmark_score(_benchmark(not_estimated('a stand-in reference')), value=0.7, raw=0.4, metric='r',
                            ceiling=stated(0.6))
    assert float(score) == 0.7 and score.attrs['normalized'] is True
    with pytest.raises(ValueError, match='measured ceiling'):
        benchmark_score(_benchmark(not_estimated('a stand-in reference')), value=0.7, raw=0.4, metric='r')


@pytest.mark.parametrize('ceiling,flag', [
    (not_estimated('a stand-in reference'), True), (stated(0.8), False), (stated(0.8), 1), (not_estimated('a stand-in reference'), 'yes')])
def test_the_normalized_flag_cannot_be_set(ceiling, flag):
    with pytest.raises(TypeError, match="normalized"):
        benchmark_score(_benchmark(ceiling), raw=0.4, metric='r', normalized=flag)


def test_a_benchmark_for_local_use_marks_its_score_and_another_adds_no_mark():
    local = _benchmark(stated(0.8))
    local.leaderboard_eligible = False
    assert benchmark_score(local, raw=0.4, metric='r').attrs['leaderboard_eligible'] is False
    assert 'leaderboard_eligible' not in benchmark_score(_benchmark(stated(0.8)), raw=0.4, metric='r').attrs
    with pytest.raises(TypeError, match='leaderboard_eligible'):
        benchmark_score(local, raw=0.4, metric='r', leaderboard_eligible=True)


def test_benchmark_version_cannot_be_set():
    with pytest.raises(TypeError, match="benchmark_version"):
        benchmark_score(_benchmark(stated(0.8)), raw=0.4, metric='r', benchmark_version=9)


@pytest.mark.parametrize('ceiling', [Score(float('nan')), float('nan')])
def test_an_untagged_nan_ceiling_is_refused(ceiling):
    with pytest.raises(ValueError, match='not_estimated'):
        benchmark_score(_benchmark(not_estimated('a stand-in reference')), raw=0.4, metric='r', ceiling=ceiling)
    with pytest.raises(ValueError, match='not_estimated'):
        benchmark_score(_benchmark(Score(float('nan'))), raw=0.4, metric='r')


def _without_statement(ceiling):
    """A copy of ``ceiling`` that lost its ``attrs``, as arithmetic gives it on xarray 2022.3.0. A later xarray keeps
    them, so the case does not come from arithmetic."""
    bare = ceiling.copy()
    bare.attrs = {}
    return bare


@pytest.mark.parametrize('ceiling', [
    0.8, 1, Score(0.8), Score(1.0), _without_statement(stated(0.8)), np.float64(0.8),
    Score(0.8, attrs={'status': 'measured'})])
def test_a_ceiling_that_does_not_say_what_it_is_is_refused(ceiling):
    for benchmark, passed in ((_benchmark(not_estimated('a stand-in reference')), ceiling), (_benchmark(ceiling), None)):
        with pytest.raises(ValueError, match=r'does not say what it is .*across_trial_variance.*restated\('):
            benchmark_score(benchmark, raw=0.4, metric='r', ceiling=passed)


@pytest.mark.parametrize('ceiling', [stated(float('nan')), Score(0.8, attrs=not_estimated('the reports').attrs)])
def test_only_a_ceiling_that_is_not_estimated_is_nan(ceiling):
    with pytest.raises(ValueError, match='only that one is NaN'):
        benchmark_score(_benchmark(ceiling), raw=0.4, metric='r')


def test_a_measured_ceiling_of_one_stays_measured():
    score = benchmark_score(_benchmark(stated(1.0)), raw=0.4, metric='r')
    assert float(score) == 0.4 and score.attrs['normalized'] is True


def test_no_unified_benchmark_writes_the_common_attributes_by_hand():
    """The common attributes come from benchmark_score only, so they have one shape."""
    root = Path(__file__).parents[2] / 'brainscore'
    files = [*root.joinpath('benchmarks').rglob('*.py'), *root.joinpath('harnesses').rglob('*.py')]
    offenders = []
    for path in files:
        # _legacy_ceilings.py adds a statement to the ceiling of a 2.0 score, which benchmark_score did not make.
        if path.name in ('_score.py', '_legacy_ceilings.py') or plugin_test(path):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            # score.attrs['raw'] = ... / score.attrs['ceiling'] = ...
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)
                            and target.slice.value in COMMON + ('ceiling_status',)
                            and isinstance(target.value, ast.Attribute)
                            and target.value.attr == 'attrs'):
                        offenders.append(f'{path.name}:{node.lineno}')
            # score.attrs.update(raw=...)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'update'
                    and any(k.arg in COMMON + ('ceiling_status',) for k in node.keywords)):
                offenders.append(f'{path.name}:{node.lineno}')
    assert offenders == []


def test_a_behavior_benchmark_plugin_names_its_parent_behavior():
    """One parent word for behavior: 'behavior', the word of the legacy plugins and the submission database."""
    import pathlib
    import re
    import brainscore.benchmarks as benchmarks
    folder = pathlib.Path(benchmarks.__file__).parent
    found = [str(path.relative_to(folder)) for path in sorted(folder.rglob('*.py'))
             if re.search(r"parent\s*=\s*['\"]behavioral['\"]", path.read_text())]
    assert not found, f"use parent='behavior' in {found}"


def test_a_raw_score_states_its_reference():
    score = benchmark_score(_benchmark(not_estimated('the reports of three participants')), raw=0.2, metric='r')
    assert score.attrs['reference'] == 'the reports of three participants'
    measured = benchmark_score(_benchmark(not_estimated('the reports')), raw=0.4, metric='r', ceiling=stated(0.8))
    assert 'reference' not in measured.attrs     # a measured ceiling is the reference
    with pytest.raises(TypeError, match='reference'):
        benchmark_score(_benchmark(not_estimated('the reports')), raw=0.2, metric='r', reference='other')


@pytest.mark.parametrize('reference', [None, '', '  ', 3])
def test_not_estimated_needs_a_stated_reference(reference):
    with pytest.raises(TypeError, match='read against'):
        not_estimated(reference)


def test_every_benchmark_states_the_reference_of_a_raw_score():
    """Contract Rule 5.13: each call of not_estimated in the library states its reference as text."""
    from tests.architecture_support import package_root, python_files
    root = package_root('brainscore')
    calls = []
    for relative, source in python_files(root):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and getattr(node.func, 'id', getattr(node.func, 'attr', None)) == 'not_estimated':
                stated = len(node.args) == 1 and isinstance(node.args[0], (ast.Constant, ast.JoinedStr))
                calls.append((str(relative), node.lineno, stated))
    assert calls, 'no benchmark calls not_estimated: the check reads nothing'
    assert [call for call in calls if not call[2]] == []

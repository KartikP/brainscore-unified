"""Three rules that every benchmark plugin keeps, read from the source (no plugin is imported or run).

- Contract Rule 4.12: what counts as an answer is the benchmark's. A behavior benchmark passes
  ``answers=`` and ``answer_policy=`` when it builds its score, so the score states the counts and the policy.
- Contract Rule 5.12: a benchmark never calls ``reset()`` on the subject; the trial signals and the session
  carry the trial memory.
- Contract Rule 7.4: a benchmark addresses regions; it never reads the subject's ``region_layer_map``.

The finders are in ``brainscore.validation.source_checks``; ``python -m brainscore.lint`` also runs them.
"""
import ast

import pytest

from brainscore.validation.source_checks import behavior_classes, region_layer_map_reads, subject_reset_calls
from tests.architecture_support import package_root, python_files

pytestmark = pytest.mark.unit

ROOT = package_root('brainscore')     # the checkout, or the installed package


def _benchmarks():
    """(path, tree) of each library and plugin file below brainscore/benchmarks, plugin tests left out."""
    found = [(relative, ast.parse(source)) for relative, source in python_files(ROOT, ('benchmarks',))]
    assert len(found) > 20, 'the checks read no benchmark plugin'
    return found


def test_a_behavior_benchmark_passes_its_answers_and_answer_policy():
    found = [(f'{path}:{name}', passes) for path, tree in _benchmarks() for name, _, passes in behavior_classes(tree)]
    missing = [name for name, passes in found if not passes]
    assert found, 'no behavior benchmark found: the check reads nothing'
    assert missing == [], f'pass answers= and answer_policy= to the score of {missing} (Contract Rule 4.12)'


def test_no_benchmark_calls_reset_on_its_subject():
    calls = [f'{path}:{line}' for path, tree in _benchmarks() for line in subject_reset_calls(tree)]
    assert calls == [], 'a benchmark sends begin and end on the control channel (Contract Rule 5.12)'


def test_no_benchmark_reads_region_layer_map():
    reads = [f'{path}:{line}' for path, tree in _benchmarks() for line in region_layer_map_reads(tree)]
    assert reads == [], 'a benchmark names regions; the subject maps them to layers (Contract Rule 7.4)'

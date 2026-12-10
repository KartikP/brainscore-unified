"""Three rules that every benchmark plugin keeps, read from the source (no plugin is imported or run).

- Contract Rule 4.12: what counts as an answer is the benchmark's. A behavior benchmark passes
  ``answers=`` and ``answer_policy=`` when it builds its score, so the score states the counts and the policy.
- Contract Rule 5.12: a benchmark never calls ``reset()`` on the subject; the trial signals and the session
  carry the trial memory.
- Contract Rule 7.4: a benchmark addresses regions; it never reads the subject's ``region_layer_map``.
"""
import ast

import pytest

from tests.architecture_support import package_root, python_files

pytestmark = pytest.mark.unit

ROOT = package_root('brainscore')     # the checkout, or the installed package
# The names a benchmark gives the subject it scores; a subject passed to a helper under another
# name is not seen by the reset check.
SUBJECT_NAMES = {'subject', 'candidate', 'model'}


def _benchmarks():
    """(path, tree) of each library and plugin file below brainscore/benchmarks, plugin tests left out."""
    found = [(relative, ast.parse(source)) for relative, source in python_files(ROOT, ('benchmarks',))]
    assert len(found) > 20, 'the checks read no benchmark plugin'
    return found


def _is_behavior(node) -> bool:
    """A class that names its parent 'behavior' or requests a behavior channel."""
    for child in ast.walk(node):
        if isinstance(child, ast.keyword) and child.arg == 'parent' and getattr(child.value, 'value', None) == 'behavior':
            return True
        if isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value.startswith('behavior:'):
            return True
    return False


def _passes_answers(node) -> bool:
    return any(isinstance(child, ast.Call) and {'answers', 'answer_policy'} <= {k.arg for k in child.keywords}
               for child in ast.walk(node))


def test_a_behavior_benchmark_passes_its_answers_and_answer_policy():
    behavior, missing = [], []
    for path, tree in _benchmarks():
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and _is_behavior(node):
                behavior.append(f'{path}:{node.name}')
                if not _passes_answers(node):
                    missing.append(f'{path}:{node.name}')
    assert behavior, 'no behavior benchmark found: the check reads nothing'
    assert missing == [], f'pass answers= and answer_policy= to the score of {missing} (Contract Rule 4.12)'


def test_no_benchmark_calls_reset_on_its_subject():
    calls = []
    for path, tree in _benchmarks():
        for function in (node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
            names = set(SUBJECT_NAMES)
            if function.name == '__call__' and len(function.args.args) > 1:
                names.add(function.args.args[1].arg)
            calls += [f'{path}:{node.lineno}' for node in ast.walk(function)
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and node.func.attr == 'reset' and getattr(node.func.value, 'id', None) in names]
    assert sorted(set(calls)) == [], 'a benchmark sends begin and end on the control channel (Contract Rule 5.12)'


def test_no_benchmark_reads_region_layer_map():
    reads = [f'{path}:{node.lineno}' for path, tree in _benchmarks() for node in ast.walk(tree)
             if (isinstance(node, ast.Attribute) and node.attr == 'region_layer_map')
             or (isinstance(node, ast.Name) and node.id == 'region_layer_map')
             or (isinstance(node, ast.Constant) and node.value == 'region_layer_map')]
    assert reads == [], 'a benchmark names regions; the subject maps them to layers (Contract Rule 7.4)'

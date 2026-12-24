"""The stand-ins that keep a run off the Apple GPU: the check answers no, and torch still loads completely.

torch 2.16 reads ``torch.backends.mps.is_available.__wrapped__`` when ``torch._dynamo`` loads, and torchvision
loads that module. The function of torch is cached, so a stand-in must be cached too: a plain function or a
mock stops the import, and each later test of the process gets a half-imported torch.
"""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from brainscore.validation import notebooks
from brainscore.validation.parity_runtime import execution
from tests.architecture_support import package_root

CHECK = textwrap.dedent('''\
    import torch
    assert [torch.backends.mps.is_available() for _ in range(2)] == [False, False]
    assert torch.backends.mps.is_available.__wrapped__() is False
    assert not torch.cuda.is_available()
    import torch._dynamo
''')
OVERRIDE = textwrap.dedent('''\
    import functools
    import torch
    def test_override(monkeypatch):
        monkeypatch.setattr(torch.backends.mps, 'is_available', functools.cache(lambda: True))
        assert torch.backends.mps.is_available()
''')


@pytest.mark.parametrize('plugin, variable', [
    ('cpu_profile', {'UMI_TEST_CPU_ONLY': '1'}), ('integration_checks', {'UMI_INTEGRATION_DEVICE': 'cpu'})])
def test_a_pytest_plugin_sets_a_complete_stand_in(tmp_path, plugin, variable):
    """In a new process, so that ``torch._dynamo`` loads after the stand-in. A test can still set its own."""
    (tmp_path / 'test_probe.py').write_text(
        'def test_check():\n' + textwrap.indent(CHECK, '    ') + OVERRIDE)
    arguments = []
    if plugin == 'integration_checks':
        profile = tmp_path / 'profile.json'
        profile.write_text(json.dumps({'expected_collection': [
            'test_probe.py::test_check', 'test_probe.py::test_override']}))
        arguments = ['--umi-integration-profile', str(profile),
                     '--umi-integration-report', str(tmp_path / 'report.json')]
    env = {key: value for key, value in os.environ.items()
           if key not in ('UMI_TEST_CPU_ONLY', 'UMI_INTEGRATION_DEVICE')}
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', 'test_probe.py', '-q', '-p', f'brainscore.validation.{plugin}', *arguments],
        cwd=tmp_path, env={**env, **variable, 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1'},
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and '2 passed' in result.stdout, result.stdout + result.stderr


def test_the_tutorial_setup_sets_a_complete_stand_in(tmp_path):
    import nbformat

    source = tmp_path / 'tutorial.ipynb'
    # The setup cell must not hand a tutorial an import that the tutorial itself lacks.
    nbformat.write(nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_code_cell("assert 'functools' not in globals()\n" + CHECK)]), source)
    notebooks.execute(source, tmp_path / 'executed.ipynb', timeout=120)


def test_the_parity_runner_sets_a_complete_stand_in():
    import torch

    before = torch.backends.mps.is_available
    with execution('cpu', 1):
        exec(CHECK, {})
    assert torch.backends.mps.is_available is before


def _plain_stand_ins(source):
    """The line of each replacement of the MPS check in ``source`` by something else than ``functools.cache(...)``.
    Code in a string (a notebook cell, the source of a child process) counts, at the line of the string."""
    def is_cached(value):
        return isinstance(value, ast.Call) and ast.unparse(value.func) in ('functools.cache', 'cache')

    def text(node):
        constant = isinstance(node, ast.Constant) and isinstance(node.value, str)
        return node.value if constant else ast.unparse(node)

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and 'is_available' in node.value:
            try:
                yield from [node.lineno for _ in _plain_stand_ins(textwrap.dedent(node.value))]
            except SyntaxError:
                pass  # prose
        elif isinstance(node, ast.Assign):
            if any(ast.unparse(target).endswith('mps.is_available') for target in node.targets):
                if not is_cached(node.value):
                    yield node.lineno
        elif isinstance(node, ast.Call) and ast.unparse(node.func).split('.')[-1] in ('setattr', 'patch', 'object'):
            # setattr(owner, name, value) and patch.object, or setattr('path.to.name', value) and patch
            names = [text(argument) for argument in node.args[:2]]
            if names and names[0].endswith('mps.is_available'):
                values = node.args[1:2]
            elif len(names) == 2 and names[0].endswith('mps') and names[1] == 'is_available':
                values = node.args[2:3]
            else:
                continue
            values = values or [keyword.value for keyword in node.keywords if keyword.arg in ('new', 'value')]
            if not values or not is_cached(values[0]):
                yield node.lineno


@pytest.mark.parametrize('source, plain', [
    ("monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)", True),
    ("monkeypatch.setattr('torch.backends.mps.is_available', lambda: False)", True),
    ("patch('torch.backends.mps.is_available', return_value=False)", True),
    ("mock.patch.object(torch.backends.mps, 'is_available', return_value=False)", True),
    ("torch.backends.mps.is_available = lambda: False", True),
    ("cell = 'import torch\\n' 'torch.backends.mps.is_available = lambda: False\\n'", True),
    ("monkeypatch.setattr(torch.backends.mps, 'is_available', functools.cache(lambda: False))", False),
    ("patch('torch.backends.mps.is_available', new=functools.cache(lambda: False))", False),
    ("cell = 'torch.backends.mps.is_available = functools.cache(lambda: False)\\n'", False),
    ("monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)", False),
    ("if torch.backends.mps.is_available(): pass", False)])
def test_the_finder_sees_each_form_of_a_plain_stand_in(source, plain):
    assert bool(list(_plain_stand_ins(source))) is plain


def test_no_source_sets_a_plain_stand_in():
    here = Path(__file__).resolve()
    paths = [path for root in (package_root('brainscore'), here.parents[1]) for path in sorted(root.rglob('*.py'))
             if path.resolve() != here]  # the examples of the finder are above
    sources = {path: path.read_text(encoding='utf-8') for path in paths}
    found = [f'{path}:{line}' for path, source in sources.items() if 'is_available' in source
             for line in _plain_stand_ins(source)]
    assert not found, f'give these stand-ins functools.cache(lambda: False), as torch has a cached function: {found}'

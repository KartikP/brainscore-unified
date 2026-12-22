"""``python -m brainscore`` lists the commands, and each command prints its help."""
import re
import subprocess
import sys

import pytest

from brainscore import __main__ as commands

pytestmark = pytest.mark.unit


def _run(*arguments):
    return subprocess.run([sys.executable, '-m', *arguments], capture_output=True, text=True, timeout=120)


def test_the_package_lists_its_commands(capsys):
    assert commands.main([]) == 0
    shown = capsys.readouterr().out
    assert commands.main(['--help']) == 0 and capsys.readouterr().out == shown
    for module in ('doctor', 'new', 'lint', 'data'):
        assert f'python -m brainscore.{module}' in shown


def test_an_unknown_argument_is_refused_with_the_list(capsys):
    assert commands.main(['score']) == 2
    printed = capsys.readouterr()
    assert printed.out == '' and "takes no argument 'score'" in printed.err and 'brainscore.lint' in printed.err


@pytest.mark.parametrize('module', sorted({re.match(r'python -m (\S+)', line)[1] for line in commands.COMMANDS}))
def test_each_listed_command_prints_its_help(module):
    result = _run(module, '--help')
    assert result.returncode == 0 and result.stdout.startswith(f'usage: python -m {module} '), result.stderr


def test_the_package_itself_runs_as_a_module():
    result = _run('brainscore')
    assert result.returncode == 0 and result.stdout.startswith('Commands'), result.stderr

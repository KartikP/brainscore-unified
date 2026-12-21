"""Without ``pytest-check`` (the ``test`` extra), the plugin checks are skipped with a reason that names the extra."""
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('command', [
    ['brainscore/model_helpers/generic_plugin_tests.py', '--plugin_directory', 'brainscore/models/pixels'],
    ['tests/test_package/test_plugin_registrations.py']])
def test_a_check_of_the_plugins_names_the_extra_that_it_needs(command):
    code = f"import sys, pytest; sys.modules['pytest_check'] = None; sys.exit(pytest.main({['-rs', '-p', 'no:cacheprovider', *command]}))"
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert '1 skipped' in result.stdout and 'error' not in result.stdout.lower(), result.stdout + result.stderr
    assert 'install the `test` extra of unified, "./unified[notebooks,test]"' in result.stdout
    if 'generic' in command[0]:                          # the reason, also without -rs
        assert 'the checks that every model gets are skipped' in result.stdout

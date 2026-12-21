"""Without ``pytest-check`` (the ``test`` extra), the plugin checks are skipped with a reason that names the extra."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.architecture_support import package_root

pytestmark = pytest.mark.unit

PACKAGE = package_root('brainscore')     # the checkout, or the installed package
TESTS = Path(__file__).resolve().parents[1]

# pytest without the package: its import fails as an absent one does, also where it is installed.
WITHOUT = """
import sys, pytest
class Absent:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'pytest_check':
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, Absent())
sys.exit(pytest.main(sys.argv[1:]))
"""


@pytest.mark.parametrize('command', [
    [str(PACKAGE / 'model_helpers' / 'generic_plugin_tests.py'), '--plugin_directory', str(PACKAGE / 'models' / 'pixels')],
    [str(TESTS / 'test_package' / 'test_plugin_registrations.py')]], ids=['every model', 'registrations'])
def test_a_check_of_the_plugins_names_the_extra_that_it_needs(command):
    # No plugin autoload: an installed pytest-check would load itself at the start.
    result = subprocess.run([sys.executable, '-c', WITHOUT, '-rs', '-p', 'no:cacheprovider', *command],
                            cwd=TESTS.parent, capture_output=True, text=True, timeout=120,
                            env={**os.environ, 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1'})
    assert '1 skipped' in result.stdout and 'error' not in result.stdout.lower(), result.stdout + result.stderr
    assert 'install the `test` extra of unified, "./unified[notebooks,test]"' in result.stdout
    if 'generic' in command[0]:                          # the reason, also without -rs
        assert 'the checks that every model gets are skipped' in result.stdout

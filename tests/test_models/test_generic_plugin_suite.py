"""The generic model plugin suite on the registered plugins that load no weights (qualification tier).

``brainscore/model_helpers/generic_plugin_tests.py`` is not in ``testpaths``: core's plugin runner runs it for one
plugin folder (``--plugin_directory``), it has no identifier without one, its file name is not a test file name,
and most plugins load weights. Here it runs, one process for each plugin, on the plugins whose load reads no
weight file and downloads nothing. It checks the declaration (Contract Rule 2.4: catalog names, an undeclared
input never reaches the subject, one session at a time); it does not check task settings (4.9) or trial
history (5.11).
"""
import os
import subprocess
import sys

import pytest

from tests.architecture_support import package_root

pytest.importorskip('pytest_check', reason='the generic plugin suite needs pytest-check, which the `test` extra installs')
pytestmark = pytest.mark.unit

ROOT = package_root('brainscore')     # the checkout, or the installed package
NO_WEIGHTS = ('chance_baseline', 'pixels', 'paugam2025_untrained_cnn')


@pytest.mark.parametrize('plugin', NO_WEIGHTS)
def test_the_generic_plugin_suite_passes_on_a_plugin_with_no_weights(plugin):
    run = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(ROOT / 'model_helpers' / 'generic_plugin_tests.py'),
         '--plugin_directory', str(ROOT / 'models' / plugin)],
        cwd=ROOT.parent, capture_output=True, text=True, timeout=600,
        env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'RESULTCACHING_DISABLE': '1'})
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-2000:]

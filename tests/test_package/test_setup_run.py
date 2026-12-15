"""install/setup.sh, run with a fake conda on PATH and local Git repositories (offline, no environment)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

INSTALL = Path(__file__).resolve().parents[2] / 'install'
FAKE_CONDA = '''#!/bin/sh
echo "conda $*" >> "$FAKE_CONDA_LOG"
if [ "$1 $2" = "env list" ]; then
    echo "# conda environments:"
    cat "$FAKE_CONDA_ENVS"
fi
exit 0
'''


@pytest.fixture
def workspace(tmp_path):
    """A workspace folder with setup.sh and the environment file beside it, and a fake conda."""
    if shutil.which('git') is None:
        pytest.skip('git is not installed')
    work = tmp_path / 'workspace'
    work.mkdir()
    for name in ('setup.sh', 'environment-unified.yml'):
        shutil.copy(INSTALL / name, work / name)
    bin_folder = tmp_path / 'bin'
    bin_folder.mkdir()
    conda = bin_folder / 'conda'
    conda.write_text(FAKE_CONDA)
    conda.chmod(0o755)
    (tmp_path / 'envs').write_text('base  *  /opt/conda\n')
    return work


def run_setup(work, *arguments, environments=None):
    tmp = work.parent
    if environments is not None:
        (tmp / 'envs').write_text(''.join(f'{name}  /opt/conda/envs/{name}\n' for name in environments))
    env = dict(os.environ, PATH=f'{tmp / "bin"}{os.pathsep}{os.environ["PATH"]}',
               FAKE_CONDA_LOG=str(tmp / 'conda.log'), FAKE_CONDA_ENVS=str(tmp / 'envs'),
               UMI_ENV_NAME='umi-test', GIT_CONFIG_NOSYSTEM='1', HOME=str(tmp))
    return subprocess.run(['bash', str(work / 'setup.sh'), *arguments], cwd=work, env=env,
                          capture_output=True, text=True, timeout=120)


def test_an_existing_environment_stops_the_setup_before_a_clone(workspace):
    result = run_setup(workspace, environments=['umi-test'])
    assert result.returncode == 1
    assert "conda environment 'umi-test' already exists" in result.stderr
    assert sorted(path.name for path in workspace.iterdir()) == ['environment-unified.yml', 'setup.sh']

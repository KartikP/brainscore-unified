"""install/setup.sh, run with a fake conda on PATH and local Git repositories (offline, no environment)."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

INSTALL = Path(__file__).resolve().parents[2] / 'install'
FAKE_CONDA = '''#!/bin/sh
echo "conda $*" >> "$FAKE_CONDA_LOG"
case "$*" in *"pip install"*) [ -n "$FAKE_CONDA_FAIL_PIP" ] && exit 1 ;; esac
if [ "$1 $2" = "env list" ]; then
    echo "# conda environments:"
    cat "$FAKE_CONDA_ENVS"
fi
case "$*" in *sys.version_info*) [ -n "$FAKE_CONDA_NO_PYTHON" ] && exit 1; echo "python ${FAKE_CONDA_PYTHON:-3.14}" ;; esac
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


def _environment(tmp, **extra):
    return dict(os.environ, **{
        'PATH': f'{tmp / "bin"}{os.pathsep}{os.environ["PATH"]}',
        'FAKE_CONDA_LOG': str(tmp / 'conda.log'), 'FAKE_CONDA_ENVS': str(tmp / 'envs'),
        'UMI_ENV_NAME': 'umi-test', 'GIT_CONFIG_NOSYSTEM': '1', 'HOME': str(tmp),
        'GIT_AUTHOR_NAME': 'test', 'GIT_AUTHOR_EMAIL': 'test@example.org',
        'GIT_COMMITTER_NAME': 'test', 'GIT_COMMITTER_EMAIL': 'test@example.org', **extra})


def run_setup(work, *arguments, environments=None, **extra):
    tmp = work.parent
    if environments is not None:
        (tmp / 'envs').write_text(''.join(f'{name}  /opt/conda/envs/{name}\n' for name in environments))
    (tmp / 'conda.log').write_text('')
    env = _environment(tmp, **extra)
    return subprocess.run(['bash', str(work / 'setup.sh'), *arguments], cwd=work, env=env,
                          capture_output=True, text=True, timeout=120)


def test_an_existing_environment_stops_the_setup_before_a_clone(workspace):
    result = run_setup(workspace, environments=['umi-test'])
    assert result.returncode == 1
    assert "conda environment 'umi-test' already exists" in result.stderr
    assert sorted(path.name for path in workspace.iterdir()) == ['environment-unified.yml', 'setup.sh']


BRANCH = 'unified-model-interface-v2'
REPOSITORIES = ('unified', 'core', 'vision', 'language')


def git(tmp, folder, *arguments):
    return subprocess.run(['git', '-C', str(folder), *arguments], env=_environment(tmp),
                          capture_output=True, text=True, check=True).stdout.strip()


def commit_to_remote(tmp, name, files):
    """Add a commit with ``files`` to the branch of the bare remote ``name``; return the commit."""
    scratch = tmp / 'scratch' / name
    for path, text in files.items():
        (scratch / path).parent.mkdir(parents=True, exist_ok=True)
        (scratch / path).write_text(text)
    git(tmp, scratch, 'add', '-A')
    git(tmp, scratch, 'commit', '--quiet', '-m', f'change {name}')
    git(tmp, scratch, 'push', '--quiet', 'origin', BRANCH)
    return git(tmp, scratch, 'rev-parse', 'HEAD')


def publish_unified(tmp, peers, python='3.14'):
    return commit_to_remote(tmp, 'unified', {
        'install/peer-revisions.json': json.dumps(peers),
        'install/environment-unified.yml': f'dependencies:\n  - python={python}\n  - pip>=24\n'})


@pytest.fixture
def installed(workspace):
    """An install made by setup.sh from four local remotes (shallow clones of one branch)."""
    return make_install(workspace)


def make_install(workspace, before_setup=None):
    tmp = workspace.parent
    peers = {}
    for name in REPOSITORIES:
        remote = tmp / 'remotes' / f'{name}.git'
        git(tmp, tmp, 'init', '--quiet', '--bare', str(remote))
        git(tmp, remote, 'symbolic-ref', 'HEAD', f'refs/heads/{BRANCH}')
        git(tmp, remote, 'config', 'uploadpack.allowAnySHA1InWant', 'true')
        scratch = tmp / 'scratch' / name
        git(tmp, tmp, 'init', '--quiet', str(scratch))
        git(tmp, scratch, 'checkout', '--quiet', '-b', BRANCH)
        git(tmp, scratch, 'remote', 'add', 'origin', str(remote))
        peers[name] = commit_to_remote(tmp, name, {'README': name})
    del peers['unified']
    publish_unified(tmp, peers)
    for name in REPOSITORIES:
        git(tmp, tmp, 'clone', '--quiet', '--depth', '1', '--single-branch', '--branch', BRANCH,
            f'file://{tmp / "remotes" / name}.git', str(workspace / name))
    if before_setup is not None:
        before_setup(workspace)
    result = run_setup(workspace, environments=[])
    assert result.returncode == 0, result.stderr
    return workspace


def heads(work):
    return {name: git(work.parent, work / name, 'rev-parse', 'HEAD') for name in REPOSITORIES}


def manifest(work):
    return (work / 'install-manifest.txt').read_text()


def test_update_moves_unified_to_the_tip_and_the_peers_to_its_pins(installed):
    tmp = installed.parent
    before = heads(installed)
    assert '# environment umi-test (setup.sh)' in manifest(installed)
    new_core = commit_to_remote(tmp, 'core', {'core.py': 'x = 1'})
    new_unified = publish_unified(tmp, {'core': new_core, 'vision': before['vision'],
                                        'language': before['language']})
    result = run_setup(installed, '--update', environments=['umi-test'])
    assert result.returncode == 0, result.stderr
    after = heads(installed)
    assert after == dict(before, core=new_core, unified=new_unified)
    assert git(tmp, installed / 'unified', 'branch', '--show-current') == BRANCH
    assert f'core      {BRANCH} {new_core}' in manifest(installed)
    assert f'unified   {BRANCH} {new_unified}' in manifest(installed)
    assert not (installed / 'unified' / '.git' / 'brainscore-update').exists()
    log = (tmp / 'conda.log').read_text()
    assert 'pip install -c' in log and 'env create' not in log and 'brainscore.doctor' in log
    assert 'setup.sh --update' in (installed / 'README.md').read_text()
    # Nothing new: a second update moves nothing and passes.
    again = run_setup(installed, '--update', environments=['umi-test'])
    assert again.returncode == 0, again.stderr
    assert heads(installed) == after


@pytest.mark.parametrize('change', ['local change', 'own commit', 'other environment', 'lock install'])
def test_update_refuses_and_changes_nothing(installed, change):
    tmp = installed.parent
    environment = 'umi-test'
    if change == 'local change':
        (installed / 'vision' / 'README').write_text('edited')
    elif change == 'own commit':
        (installed / 'core' / 'mine.py').write_text('y = 2')
        git(tmp, installed / 'core', 'add', '-A')
        git(tmp, installed / 'core', 'commit', '--quiet', '-m', 'mine')
    elif change == 'other environment':
        environment = 'umi-other'
    else:
        text = manifest(installed).replace('(setup.sh)', '(setup.sh --lock)')
        (installed / 'install-manifest.txt').write_text(text)
    before, recorded = heads(installed), manifest(installed)
    new_core = commit_to_remote(tmp, 'core', {'core.py': 'x = 1'})
    publish_unified(tmp, {'core': new_core, 'vision': before['vision'], 'language': before['language']})
    result = run_setup(installed, '--update', environments=['umi-test', 'umi-other'], UMI_ENV_NAME=environment)
    assert result.returncode == 1
    assert 'Error:' in result.stderr
    assert heads(installed) == before and manifest(installed) == recorded
    assert not (installed / 'unified' / '.git' / 'brainscore-update').exists()
    assert 'pip install' not in (tmp / 'conda.log').read_text()


@pytest.mark.parametrize('state, message', [
    ({'FAKE_CONDA_PYTHON': '3.11'}, "'umi-test' has Python 3.11, and the new version needs Python 3.14"),
    ({'FAKE_CONDA_PYTHON': '3.1'}, "'umi-test' has Python 3.1, and the new version needs Python 3.14"),
    ({'FAKE_CONDA_NO_PYTHON': '1'}, "the Python of the environment 'umi-test' does not run")])
def test_another_python_stops_the_update_before_a_repository_or_the_environment_changes(installed, state, message):
    tmp = installed.parent
    before, recorded = heads(installed), manifest(installed)
    branches = git(tmp, installed / 'unified', 'branch', '--list')
    targets = update_peers_and_unified(tmp, before)
    stopped = run_setup(installed, '--update', environments=['umi-test'], **state)
    assert stopped.returncode == 1 and message in stopped.stderr
    if 'FAKE_CONDA_PYTHON' in state:
        assert 'UMI_ENV_NAME=<new name> bash setup.sh' in stopped.stderr
    assert heads(installed) == before and manifest(installed) == recorded
    assert git(tmp, installed / 'unified', 'branch', '--list') == branches
    assert not (installed / 'unified' / '.git' / 'brainscore-update').exists()
    log = (tmp / 'conda.log').read_text()
    assert 'pip' not in log and 'create' not in log
    # The same install with the Python that the new version needs is updated.
    done = run_setup(installed, '--update', environments=['umi-test'])
    assert done.returncode == 0, done.stderr
    assert heads(installed) == targets


def test_the_environment_file_names_the_python_that_an_update_checks(installed):
    """The real environment file, as the new version of unified: the check reads its Python."""
    tmp = installed.parent
    text = (INSTALL / 'environment-unified.yml').read_text()
    needed = re.search(r'^  - python=([0-9]+\.[0-9]+)$', text, flags=re.M).group(1)
    commit_to_remote(tmp, 'unified', {'install/environment-unified.yml': text})
    stopped = run_setup(installed, '--update', environments=['umi-test'], FAKE_CONDA_PYTHON='2.7')
    assert stopped.returncode == 1 and f'the new version needs Python {needed}.' in stopped.stderr
    done = run_setup(installed, '--update', environments=['umi-test'], FAKE_CONDA_PYTHON=needed)
    assert done.returncode == 0, done.stderr


def test_update_needs_the_environment(installed):
    result = run_setup(installed, '--update', environments=[])
    assert result.returncode == 1 and 'does not exist; --update needs it' in result.stderr


def test_update_with_lock_is_refused(workspace):
    result = run_setup(workspace, '--update', '--lock')
    assert result.returncode == 2 and 'one option' in result.stderr


def test_a_failed_update_keeps_the_manifest_and_a_second_update_completes_it(installed):
    tmp = installed.parent
    before, recorded = heads(installed), manifest(installed)
    new_core = commit_to_remote(tmp, 'core', {'core.py': 'x = 1'})
    publish_unified(tmp, {'core': new_core, 'vision': before['vision'], 'language': before['language']})
    failed = run_setup(installed, '--update', environments=['umi-test'], FAKE_CONDA_FAIL_PIP='1')
    assert failed.returncode != 0
    assert heads(installed)['core'] == new_core and manifest(installed) == recorded
    assert (installed / 'unified' / '.git' / 'brainscore-update').exists()
    # The branch moves on between two failed runs; each run accepts the commits of the run before.
    newer_core = commit_to_remote(tmp, 'core', {'core.py': 'x = 2'})
    second = publish_unified(tmp, {'core': newer_core, 'vision': before['vision'],
                                   'language': before['language']})
    failed_again = run_setup(installed, '--update', environments=['umi-test'], FAKE_CONDA_FAIL_PIP='1')
    assert failed_again.returncode != 0 and heads(installed)['unified'] == second
    assert manifest(installed) == recorded
    done = run_setup(installed, '--update', environments=['umi-test'])
    assert done.returncode == 0, done.stderr
    assert heads(installed) == dict(before, core=newer_core, unified=second)
    assert f'unified   {BRANCH} {second}' in manifest(installed)
    assert not (installed / 'unified' / '.git' / 'brainscore-update').exists()


def update_peers_and_unified(tmp, before, core_files=None, language_files=None):
    """Publish new core and language commits, and a unified commit that names them; return the targets."""
    peers = {name: before[name] for name in ('core', 'vision', 'language')}
    peers['core'] = commit_to_remote(tmp, 'core', core_files or {'core.py': 'x = 1'})
    peers['language'] = commit_to_remote(tmp, 'language', language_files or {'language.py': 'x = 1'})
    return dict(peers, unified=publish_unified(tmp, peers))


def test_a_local_unified_commit_from_before_the_setup_stays_on_a_branch(workspace):
    def local_commit(work):
        (work / 'unified' / 'mine.py').write_text('z = 3')
        git(work.parent, work / 'unified', 'add', '-A')
        git(work.parent, work / 'unified', 'commit', '--quiet', '-m', 'mine')
    installed = make_install(workspace, before_setup=local_commit)
    tmp = installed.parent
    mine = git(tmp, installed / 'unified', 'rev-parse', 'HEAD')
    targets = update_peers_and_unified(tmp, heads(installed))
    result = run_setup(installed, '--update', environments=['umi-test'])
    assert result.returncode == 0, result.stderr
    assert heads(installed)['unified'] == targets['unified']
    assert git(tmp, installed / 'unified', 'branch', '--contains', mine).split() == [f'before-update-{mine[:7]}']
    assert f'before-update-{mine[:7]}' in result.stdout


def test_a_file_that_a_new_commit_adds_stops_the_update_before_any_move(installed):
    tmp = installed.parent
    before, recorded = heads(installed), manifest(installed)
    update_peers_and_unified(tmp, before, language_files={'data/kept.txt': 'new', 'my notes.txt': 'new'})
    language = installed / 'language'
    (language / '.git' / 'info' / 'exclude').write_text('data/\n')
    (language / 'data').mkdir()
    (language / 'data' / 'kept.txt').write_text('ignored local data')
    (language / 'my notes.txt').write_text('untracked local notes')
    (installed / 'core' / 'own.ipynb').write_text('a notebook that no commit adds')
    result = run_setup(installed, '--update', environments=['umi-test'])
    assert result.returncode == 1
    assert 'language/data/kept.txt' in result.stderr and 'language/my notes.txt' in result.stderr
    assert heads(installed) == before and manifest(installed) == recorded
    assert (language / 'data' / 'kept.txt').read_text() == 'ignored local data'
    assert (language / 'my notes.txt').read_text() == 'untracked local notes'
    # The run that stopped makes no later run accept the new commits: a repository moved by
    # hand to one of them is still refused.
    (language / 'data' / 'kept.txt').unlink()
    (language / 'my notes.txt').unlink()
    git(tmp, language, 'fetch', '--quiet', '--depth', '1', 'origin', BRANCH)
    git(tmp, language, 'checkout', '--quiet', '--detach', 'FETCH_HEAD')
    refused = run_setup(installed, '--update', environments=['umi-test'])
    assert refused.returncode == 1 and 'language is at' in refused.stderr
    # Back at the installed commit, an untracked file that no new commit adds does not stop the update.
    git(tmp, language, 'checkout', '--quiet', '--detach', before['language'])
    done = run_setup(installed, '--update', environments=['umi-test'])
    assert done.returncode == 0, done.stderr
    assert (installed / 'core' / 'own.ipynb').read_text() == 'a notebook that no commit adds'


def test_update_leaves_a_user_file_named_install_update_txt_unchanged(installed):
    tmp = installed.parent
    notes = installed / 'install-update.txt'
    notes.write_text('core      unified-model-interface-v2 0000000000000000000000000000000000000000\nmy notes\n')
    update_peers_and_unified(tmp, heads(installed))
    result = run_setup(installed, '--update', environments=['umi-test'])
    assert result.returncode == 0, result.stderr
    assert notes.read_text() == 'core      unified-model-interface-v2 0000000000000000000000000000000000000000\nmy notes\n'


def test_update_refuses_a_state_file_that_setup_did_not_write(installed):
    tmp = installed.parent
    before = heads(installed)
    (installed / 'unified' / '.git' / 'brainscore-update').write_text(f'core x {before["core"]}\n')
    update_peers_and_unified(tmp, before)
    result = run_setup(installed, '--update', environments=['umi-test'])
    assert result.returncode == 1 and 'not a file that setup.sh wrote' in result.stderr
    assert heads(installed) == before


FAILING_WRITE = '''#!/bin/sh
# With FAKE_WRITE_FAIL set, the write of a file fails after it truncated the file (tee) or
# before the rename (mv); else the real command runs.
if [ -n "$FAKE_WRITE_FAIL" ]; then
    [ "$(basename "$0")" = tee ] && : > "$1"
    exit 1
fi
exec "$(basename "$0" | sed 's,^,/usr/bin/,;s,/usr/bin/mv,/bin/mv,')" "$@"
'''


def test_a_failed_manifest_write_keeps_the_manifest_and_a_second_update_passes(installed):
    tmp = installed.parent
    for name in ('tee', 'mv'):
        (tmp / 'bin' / name).write_text(FAILING_WRITE)
        (tmp / 'bin' / name).chmod(0o755)
    before, recorded = heads(installed), manifest(installed)
    targets = update_peers_and_unified(tmp, before)
    failed = run_setup(installed, '--update', environments=['umi-test'], FAKE_WRITE_FAIL='1')
    assert failed.returncode != 0 and 'Setup complete' not in failed.stdout
    assert manifest(installed) == recorded
    assert sorted(path.name for path in installed.iterdir() if path.name.startswith('install-manifest')) \
        == ['install-manifest.txt']
    done = run_setup(installed, '--update', environments=['umi-test'])
    assert done.returncode == 0, done.stderr
    assert heads(installed) == targets
    assert f'unified   {BRANCH} {targets["unified"]}' in manifest(installed)


def test_update_keeps_a_user_file_with_a_temporary_manifest_name_and_the_normal_mode(installed):
    tmp = installed.parent
    targets = update_peers_and_unified(tmp, heads(installed))
    # The same process ID for the user file and the script: the name of a process-ID temporary file.
    command = 'umask 022; echo "personal notes" > install-manifest.txt.tmp.$$; exec bash setup.sh --update'
    (tmp / 'envs').write_text('umi-test  /opt/conda/envs/umi-test\n')
    result = subprocess.run(['/bin/bash', '-c', command], cwd=installed, env=_environment(tmp),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    kept = [path for path in installed.iterdir() if path.name.startswith('install-manifest.txt.')]
    assert [path.read_text() for path in kept] == ['personal notes\n']
    assert f'unified   {BRANCH} {targets["unified"]}' in manifest(installed)
    assert (installed / 'install-manifest.txt').stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize('machine, stops', [('x86_64', True), ('arm64', False)])
def test_an_intel_mac_stops_the_setup_at_the_start(workspace, machine, stops):
    """The pinned torch has macOS wheels for arm64 only: an Intel Mac stops before a clone, with one sentence."""
    fake_uname = workspace.parent / 'bin' / 'uname'
    fake_uname.write_text(f'#!/bin/sh\ncase "$1" in -s) echo Darwin ;; -m) echo {machine} ;; *) echo Darwin ;; esac\n')
    fake_uname.chmod(0o755)
    result = run_setup(workspace, environments=['umi-test'])
    assert result.returncode == (2 if stops else 1)
    assert ('needs Apple silicon (arm64)' in result.stderr) == stops
    assert sorted(path.name for path in workspace.iterdir()) == ['environment-unified.yml', 'setup.sh']


def test_the_setup_job_starts_on_the_same_files_after_a_merge_as_in_a_pull_request():
    """The macOS leg runs after a merge into v2 or version-update; the paths of the two triggers must not drift apart."""
    import yaml
    triggers = yaml.safe_load((INSTALL.parent / '.github' / 'workflows' / 'setup.yml').read_text())[True]
    assert triggers['push']['branches'] == ['unified-model-interface-v2', 'version-update']
    assert triggers['push']['paths'] == triggers['pull_request']['paths']
    assert 'labeled' in triggers['pull_request']['types']      # the run-macos label starts the macOS leg

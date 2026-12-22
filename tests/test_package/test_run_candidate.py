"""The shared CI runner must protect local paths and behave like the workflow."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml  # installed with transformers

from brainscore.validation import revisions


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'install' / 'run_candidate.sh'
WORKFLOW = ROOT / '.github' / 'workflows' / 'offline-tests.yml'


def _run(*arguments, work: Path):
    env = {'PATH': os.environ['PATH'], 'HOME': str(work.parent)}
    return subprocess.run([shutil.which('bash'), str(SCRIPT), '--work', str(work), *arguments],
                          capture_output=True, text=True, env=env, timeout=120)


def _checkout(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / 'keep.txt').write_text('user data')
    return path


def test_job_environment_matches_the_workflow(tmp_path):
    jobs = yaml.safe_load(WORKFLOW.read_text())['jobs']
    for job in ('offline', 'tutorials', 'openpi-client', 'openpi-instrumentation'):
        result = _run('--job', job, 'print-env', work=tmp_path / 'work')
        assert result.returncode == 0, result.stderr
        # Skip the "==> print-env" phase header.
        printed = dict(line.split('=', 1) for line in result.stdout.splitlines()
                       if '=' in line and not line.startswith('==>'))
        assert printed == {key: str(value) for key, value in jobs[job]['env'].items()}, job


def test_local_path_inside_work_is_refused(tmp_path):
    work = tmp_path / 'work'
    user = _checkout(work / 'my-core')
    result = _run('--unified', str(_checkout(tmp_path / 'unified-src')), '--core', str(user),
                  'prepare', work=work)
    assert result.returncode != 0
    assert 'inside --work' in result.stderr
    assert (user / 'keep.txt').read_text() == 'user data'


def test_work_inside_local_path_is_refused(tmp_path):
    user = _checkout(tmp_path / 'core')
    result = _run('--unified', str(_checkout(tmp_path / 'unified-src')), '--core', str(user),
                  'prepare', work=user / 'work')
    assert result.returncode != 0
    assert 'is inside local path' in result.stderr
    assert (user / 'keep.txt').read_text() == 'user data'
    assert not (user / 'work').exists()


def _repository(path: Path) -> Path:
    """A local checkout with a commit, an uncommitted change and an untracked file."""
    _checkout(path)
    git = ['git', '-C', str(path), '-c', 'user.name=Test', '-c', 'user.email=test@example.com']
    # A relative link inside the checkout is allowed and copied as a link.
    (path / 'inside.txt').symlink_to('keep.txt')
    subprocess.run(['git', 'init', '-q', str(path)], check=True)
    # No background gc or maintenance: it would change .git/objects after the
    # "before" listing and make the unchanged-checkout checks flaky.
    for key, value in (('gc.auto', '0'), ('maintenance.auto', 'false')):
        subprocess.run(['git', '-C', str(path), 'config', key, value], check=True)
    subprocess.run([*git, 'add', '-A'], check=True)
    subprocess.run([*git, 'commit', '-q', '-m', 'initial'], check=True)
    (path / 'keep.txt').write_text('uncommitted change')
    (path / 'untracked.txt').write_text('untracked')
    return path


def _listing(root: Path) -> dict:
    """Every file and folder below root, with type, size, mtime and content."""
    entries = {}
    for directory, folders, files in os.walk(root):
        for name in [*folders, *files]:
            path = Path(directory) / name
            info = path.lstat()
            content = path.read_bytes() if path.is_file() and not path.is_symlink() else None
            entries[str(path.relative_to(root))] = (info.st_mode, info.st_size,
                                                    info.st_mtime_ns, content)
    return entries


def test_dot_components_in_work_are_refused(tmp_path):
    work = tmp_path / 'work' / 'new' / '..'
    result = _run('--unified', str(_checkout(tmp_path / 'unified-src')), 'prepare', work=work)
    assert result.returncode != 0
    assert "must not contain '.' or '..'" in result.stderr
    assert not (tmp_path / 'work').exists()


def test_venv_inside_a_local_path_is_refused(tmp_path):
    user = _checkout(tmp_path / 'core')
    result = _run('--unified', str(_checkout(tmp_path / 'unified-src')), '--core', str(user),
                  '--venv', str(user / 'venv'), 'prepare', work=tmp_path / 'work')
    assert result.returncode != 0
    assert 'overlaps local path' in result.stderr
    assert not (user / 'venv').exists()


def test_venv_outside_work_is_refused(tmp_path):
    result = _run('--unified', str(_checkout(tmp_path / 'unified-src')),
                  '--venv', str(tmp_path / 'venvs'), 'prepare', work=tmp_path / 'work')
    assert result.returncode != 0
    assert 'must be a folder inside --work' in result.stderr


def test_non_empty_work_is_refused(tmp_path):
    user = _repository(tmp_path / 'core-src')
    work = tmp_path / 'work'
    work.mkdir()
    # Contents left by an earlier run, such as a link to a local checkout.
    (work / 'core').symlink_to(user)
    before = _listing(user)
    result = _run('--unified', str(_repository(tmp_path / 'unified-src')), '--core', str(user),
                  'prepare', work=work)
    assert result.returncode != 0
    assert 'must not exist or must be empty' in result.stderr
    assert _listing(user) == before
    assert sorted(path.name for path in work.iterdir()) == ['core']


def test_git_hooks_never_run(tmp_path):
    marker = tmp_path / 'hook-ran'
    hook = f'#!/bin/sh\necho ran >> "{marker}"\n'
    for folder in (tmp_path / 'hooks', tmp_path / 'template' / 'hooks'):
        folder.mkdir(parents=True)
        for name in ('post-checkout', 'pre-commit', 'post-merge'):
            (folder / name).write_text(hook)
            (folder / name).chmod(0o755)
    sources = {name: _repository(tmp_path / f'{name}-src')
               for name in ('unified', 'core', 'vision', 'language')}
    # _run sets HOME to the parent of --work, so this is the global Git config.
    (tmp_path / '.gitconfig').write_text(
        f'[core]\n\thooksPath = {tmp_path / "hooks"}\n'
        f'[init]\n\ttemplateDir = {tmp_path / "template"}\n')
    work = tmp_path / 'work'
    _run(*[part for name, path in sources.items() for part in (f'--{name}', str(path))],
         'prepare', work=work)
    assert (work / 'language' / '.git').is_dir()
    assert not marker.exists()


def test_symlink_out_of_a_local_path_is_refused(tmp_path):
    outside = _checkout(tmp_path / 'outside')
    core = _repository(tmp_path / 'core-src')
    (core / 'escape').symlink_to(outside)
    work = tmp_path / 'work'
    result = _run('--unified', str(_repository(tmp_path / 'unified-src')), '--core', str(core),
                  'prepare', work=work)
    assert result.returncode != 0
    assert 'symlinks that lead outside it' in result.stderr
    assert f'escape -> {outside}' in result.stderr
    assert not (work / 'core').exists()


def test_local_checkouts_are_unchanged_and_snapshotted(tmp_path):
    sources = {name: _repository(tmp_path / f'{name}-src')
               for name in ('unified', 'core', 'vision', 'language')}
    before = {name: _listing(path) for name, path in sources.items()}
    work = tmp_path / 'work'
    # The fake unified has no revisions.py, so prepare stops after the snapshots.
    result = _run(*[part for name, path in sources.items() for part in (f'--{name}', str(path))],
                  '--venv', str(work / 'venvs'), 'prepare', work=work)
    assert result.returncode != 0
    assert {name: _listing(path) for name, path in sources.items()} == before
    for name, source in sources.items():
        snapshot = work / name
        assert not snapshot.is_symlink()
        assert (snapshot / 'keep.txt').read_text() == 'uncommitted change'
        assert (snapshot / 'untracked.txt').read_text() == 'untracked'
        assert os.readlink(snapshot / 'inside.txt') == 'keep.txt'
        heads = [subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], check=True,
                                capture_output=True, text=True).stdout
                 for path in (source, snapshot)]
        assert heads[0] == heads[1]


def test_failed_phase_skips_later_phases_except_records(tmp_path):
    result = _run('openpi-client', work=tmp_path / 'work')
    assert result.returncode == 1
    output = result.stdout
    assert 'FAIL: openpi-client/verify-core' in result.stderr
    assert '==> openpi-client-install skipped after a failure' in output
    assert '==> openpi-client-record\n' in output
    assert '==> openpi-client-test skipped after a failure' in output


def _resolve(tmp_path: Path, core: str):
    """Run the resolve phase; GitHub is the folder ``tmp_path/github``. Return the result and the record."""
    github, work = tmp_path / 'github', tmp_path / 'work'
    git = ['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.com']
    heads = {}
    for repository in ('brain-score/core', 'contributor/core'):
        path = github / f'{repository}.git'
        subprocess.run([*git, 'init', '-q', '-b', 'main', str(path)], check=True)
        # The path in the message gives each repository its own commit.
        subprocess.run([*git, '-C', str(path), 'commit', '-q', '--allow-empty', '-m', repository], check=True)
        subprocess.run([*git, '-C', str(path), 'branch', 'feature/new'], check=True)
        heads[repository] = subprocess.run([*git, '-C', str(path), 'rev-parse', 'HEAD'], check=True,
                                           capture_output=True, text=True).stdout.strip()
    (tmp_path / '.gitconfig').write_text(f'[url "file://{github}/"]\n\tinsteadOf = https://github.com/\n')
    unified = work / 'unified'
    # The installed-package run has no brainscore/ beside the tests: take the file of the imported package.
    for source, name in ((ROOT / 'install' / 'peer-revisions.json', 'install/peer-revisions.json'),
                         (revisions.__file__, 'brainscore/validation/revisions.py')):
        (unified / name).parent.mkdir(parents=True)
        shutil.copy(source, unified / name)
    subprocess.run([*git, 'init', '-q', str(unified)], check=True)
    subprocess.run([*git, '-C', str(unified), 'commit', '-q', '--allow-empty', '-m', 'unified'], check=True)
    head = subprocess.run([*git, '-C', str(unified), 'rev-parse', 'HEAD'], check=True,
                          capture_output=True, text=True).stdout.strip()
    result = subprocess.run(
        [shutil.which('bash'), str(SCRIPT), '--work', str(work), 'resolve'], capture_output=True, text=True,
        timeout=120, env={'PATH': os.environ['PATH'], 'HOME': str(tmp_path), 'OVERRIDE_CORE': core,
                          'UNIFIED_REPOSITORY': 'KartikP/brainscore-unified', 'UNIFIED_REVISION': head})
    record = work / 'qualification' / 'revisions.json'
    return result, heads, json.loads(record.read_text())['checkouts'] if record.exists() else None


@pytest.mark.parametrize('value, repository', [
    ('feature/new', 'brain-score/core'), ('contributor/core@feature/new', 'contributor/core')])
def test_resolve_takes_the_tip_of_a_peer_branch(tmp_path, value, repository):
    result, heads, checkouts = _resolve(tmp_path, value)
    assert result.returncode == 0, result.stderr
    assert checkouts['core'] == {'repository': repository, 'revision': heads[repository]}
    assert heads[repository] in result.stderr
    pins = json.loads((ROOT / 'install' / 'peer-revisions.json').read_text())
    assert checkouts['vision'] == {'repository': 'brain-score/vision', 'revision': pins['vision']}


@pytest.mark.parametrize('value, repository', [
    ('e' * 40, 'brain-score/core'), ('contributor/core@' + 'e' * 40, 'contributor/core')])
def test_resolve_keeps_a_full_sha(tmp_path, value, repository):
    result, _, checkouts = _resolve(tmp_path, value)
    assert result.returncode == 0, result.stderr
    assert checkouts['core'] == {'repository': repository, 'revision': 'e' * 40}


@pytest.mark.parametrize('value', ['no-such-branch', 'new', 'feature/*', 'e' * 7])
def test_resolve_refuses_an_unknown_branch(tmp_path, value):
    result, _, checkouts = _resolve(tmp_path, value)
    assert result.returncode != 0
    assert f"core: '{value}' is not a full commit SHA and not a branch of brain-score/core" in result.stderr
    assert checkouts is None


def test_workflow_inputs_reach_scripts_only_through_the_environment():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    assert workflow['permissions'] == {'contents': 'read'}
    for name, job in workflow['jobs'].items():
        for step in job['steps']:
            assert '${{' not in step.get('run', ''), (name, step['name'])

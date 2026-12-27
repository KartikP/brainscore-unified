"""The shared CI runner must protect local paths and behave like the workflow."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml  # installed with transformers

from brainscore.experiments.backends.openpi import OPENPI_REVISION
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
                         (ROOT / 'install' / 'v2-constraints.txt', 'install/v2-constraints.txt'),
                         (revisions.__file__, 'brainscore/validation/revisions.py')):
        (unified / name).parent.mkdir(parents=True, exist_ok=True)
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


CPU_INDEX = 'https://download.pytorch.org/whl/cpu'
CONSTRAINTS = 'unified/install/v2-constraints.txt'
OPENPI_LISTS = ('openpi-client-tests.txt', 'openpi-instrumentation-tests.txt')
INSTALL_PHASES = ('build', 'example', 'torch', 'install', 'openpi-client-install', 'openpi-torch',
                  'openpi-instrumentation-install')


def _commands(tmp_path: Path, *arguments, phases=INSTALL_PHASES, files=None, complaints=None, status=1, **env):
    """The commands that ``phases`` give to Python on Linux, from a stand-in ``python`` that only records them.
    ``files`` are more files of the unified checkout; ``complaints`` is the report of a ``pip check`` that fails
    with ``status``.
    Returns the commands and the last result."""
    work, bin_folder, log = tmp_path / 'work', tmp_path / 'bin', tmp_path / 'log'
    for folder in (work / 'wheels', work / 'example-wheels', work / 'unified' / 'install', bin_folder):
        folder.mkdir(parents=True)
    (work / 'wheels' / 'brainscore-1.whl').touch()
    (work / 'example-wheels' / 'example-1.whl').touch()
    for name in ('v2-constraints.txt', *OPENPI_LISTS):
        shutil.copy(ROOT / 'install' / name, work / 'unified' / 'install')
    for name, text in (files or {}).items():
        (work / 'unified' / name).write_text(text)
    (tmp_path / 'complaints').write_text(complaints or '')
    check = '' if complaints is None else (
        f'\nif [ "$*" = "-m pip check" ]; then cat "{tmp_path}/complaints"; exit {status}; fi')
    for name, body in (('uname', 'echo Linux'), ('python', f'echo "python $*" >> "{log}"{check}'),
                       *((name, f'echo "{name} $*" >> "{log}"') for name in ('python3.13', 'python3.14', 'python3.99'))):
        (bin_folder / name).write_text(f'#!/bin/sh\n{body}\n')
        (bin_folder / name).chmod(0o755)
    log.touch()
    for phase in phases:
        result = subprocess.run(
            [shutil.which('bash'), str(SCRIPT), '--work', str(work), *arguments, phase], capture_output=True, text=True,
            timeout=120, env={'PATH': f'{bin_folder}:{os.environ["PATH"]}', 'HOME': str(tmp_path), **env})
        if result.returncode:
            break
    return log.read_text().splitlines(), result


def _expected(*, constraints=CONSTRAINTS, torch=None, torchvision=None, index=CPU_INDEX, setuptools='68.2.2',
              instrumentation='unified/install/openpi-instrumentation-tests.txt'):
    """The commands of ``INSTALL_PHASES``; without a torch version, those of ``v2-constraints.txt``."""
    present = _pins(ROOT / 'install' / 'v2-constraints.txt')
    torch, torchvision = torch or present['torch'], torchvision or present['torchvision']
    pip, wheel = 'python -m pip', 'python -m build --wheel --no-isolation --outdir'
    client = (f'{pip} install --no-deps openpi-client @ git+https://github.com/Physical-Intelligence/openpi.git@'
              f'{OPENPI_REVISION}#subdirectory=packages/openpi-client')
    return [
        f'{pip} install build setuptools=={setuptools} wheel',
        *(f'{wheel} wheels {name}' for name in ('core', 'vision', 'language', 'unified')),
        f'{wheel} example-wheels unified/examples/partner_tool',
        f'{pip} install torch=={torch} torchvision=={torchvision} --index-url {index}',
        f'{pip} install -c {constraints} wheels/brainscore-1.whl wheels/brainscore-1.whl[test]',
        f'{pip} install --no-deps example-wheels/example-1.whl', f'{pip} check', f'{pip} freeze',
        f'{pip} install -c {constraints} ./core -r unified/install/openpi-client-tests.txt', client, f'{pip} check',
        f'{pip} install torch=={torch} --index-url {index}',
        f'{pip} install -c {constraints} ./core -r {instrumentation}', client, f'{pip} check']


@pytest.mark.parametrize('env', [{}, dict.fromkeys(
    ('UMI_CONSTRAINTS', 'UMI_TORCH_INDEX', 'UMI_SETUPTOOLS', 'UMI_BASE_PYTHON'), '')], ids=['unset', 'empty'])
def test_without_a_choice_each_install_command_is_the_pinned_one(tmp_path, env):
    """An input that is not given arrives from the workflow as an empty value."""
    commands, result = _commands(tmp_path, **env)
    assert result.returncode == 0, result.stderr
    assert commands == _expected()


@pytest.mark.parametrize('by_option', [True, False])
def test_a_choice_reaches_each_install_command(tmp_path, by_option):
    choice = {'constraints': 'install/other.txt', 'torch-index': 'https://example.org/whl', 'setuptools': '82.0.1'}
    options = [part for name, value in choice.items() for part in (f'--{name}', value)] if by_option else []
    env = {} if by_option else {f'UMI_{name.replace("-", "_").upper()}': value for name, value in choice.items()}
    # Versions that no list of the checkout has, so the script must write a changed OpenPI list.
    present = _pins(ROOT / 'install' / 'v2-constraints.txt')
    torch, torchvision = (f'{present[name]}.1' for name in ('torch', 'torchvision'))
    commands, result = _commands(tmp_path, *options, **env, files={
        'install/other.txt': f'numpy==2.5.5\ntorch=={torch}  # a comment\ntorchvision=={torchvision}\n'})
    assert result.returncode == 0, result.stderr
    assert commands == _expected(constraints='unified/install/other.txt', torch=torch, torchvision=torchvision,
                                 index='https://example.org/whl', setuptools='82.0.1',
                                 instrumentation=f'{tmp_path}/work/qualification/openpi-requirements/{OPENPI_LISTS[1]}')


NUMPY_LINE = 'openpi-client 0.1.0 has requirement numpy<2.0.0,>=1.22.4, but you have numpy 2.5.5.\n'


@pytest.mark.parametrize('phase', ['openpi-client-install', 'openpi-instrumentation-install'])
@pytest.mark.parametrize('complaints, status, accepted', [
    (NUMPY_LINE, 1, True),
    (NUMPY_LINE * 2, 1, False),
    ('openpi-client 0.1.0 has requirement numpy>=1.22.4, but you have numpy 1.21.0.\n', 1, False),
    ('openpi-client 0.1.0 has requirement numpy>=1.22.4, but you have numpy 2.5.5.\n', 1, False),
    (NUMPY_LINE.replace('2.5.5', '1.21.0'), 1, False),
    (NUMPY_LINE + 'openpi-client 0.1.0 requires dm-tree, which is not installed.\n', 1, False),
    ('jax 0.5.3 has requirement numpy<2.0.0, but you have numpy 2.5.5.\n' + NUMPY_LINE, 1, False),
    ('jax 0.5.3 has requirement numpy<2.0.0,>=1.22.4, but you have numpy 2.5.5.\n', 1, False),
    ('openpi-client 0.1.0 has requirement numpydantic>=2, but you have numpydantic 1.6.6.\n', 1, False),
    ('', 1, False),
    (NUMPY_LINE, 2, False)],
    ids=['numpy 2 with the client', 'two copies', 'another bound', 'another bound with numpy 2', 'numpy 1',
         'a missing dependency', 'a fault before it', 'numpy of another package', 'another line', 'no report',
         'a tool error'])
def test_the_openpi_jobs_accept_only_the_numpy_line_of_the_client(tmp_path, phase, complaints, status, accepted):
    commands, result = _commands(tmp_path, phases=[phase], complaints=complaints, status=status)
    assert commands[-1] == 'python -m pip check' and (result.returncode == 0) is accepted, result.stderr
    report = complaints.strip() or 'failed without a report'
    assert accepted or f'run_candidate: pip check (exit {status}): {report}' in result.stderr


def test_a_full_lock_is_read_without_its_cuda_builds(tmp_path):
    lock = next((ROOT / 'install').glob('lock-linux-*.txt')).read_text()
    commands, result = _commands(tmp_path, '--constraints', 'install/lock.txt', files={'install/lock.txt': lock},
                                 phases=('build', 'example', 'torch', 'install'))
    assert result.returncode == 0, result.stderr
    pins = dict(line.split('+')[0].split('==') for line in lock.splitlines() if line.startswith(('torch==', 'torchvision==')))
    assert commands == _expected(constraints='constraints-without-cuda.txt', **pins)[:len(commands)]
    assert commands[-1] == 'python -m pip freeze'
    written = (tmp_path / 'work' / 'constraints-without-cuda.txt').read_text().splitlines()
    kept = [line for line in lock.splitlines() if not line.startswith('--extra-index-url')]
    assert len(kept) == len(lock.splitlines()) - 1
    changed = {old: new for old, new in zip(kept, written, strict=True) if old != new}
    assert changed and all(old.rsplit('+cu', 1)[0] == new for old, new in changed.items()), changed
    assert (tmp_path / 'work' / 'unified' / 'install' / 'lock.txt').read_text() == lock


def _pins(path: Path) -> dict:
    """``{name: version}`` of a requirements file and of the files that it includes."""
    pins = {}
    for line in path.read_text().splitlines():
        if line.startswith('-r '):
            pins.update(_pins(path.parent / line[3:].strip()))
        elif '==' in line and not line.startswith('#'):
            name, version = line.split()[0].split('==')
            pins[name.lower().replace('_', '-')] = version.split('+cu')[0]
    return pins


def _openpi_requirements(tmp_path: Path, constraints: str, *, files=None):
    """The requirements that pip gets in the two OpenPI jobs with ``constraints`` as the selected file."""
    effective = {}
    for name, phase in zip(OPENPI_LISTS, ('openpi-client-install', 'openpi-instrumentation-install'), strict=True):
        folder = tmp_path / phase
        folder.mkdir()
        commands, result = _commands(folder, '--constraints', 'install/selected.txt', phases=[phase],
                                     files={'install/selected.txt': constraints, **(files or {})})
        assert result.returncode == 0, result.stderr
        effective[name] = folder / 'work' / commands[0].split(' -r ')[1]
        assert effective[name].name == name
    return effective


@pytest.mark.parametrize('change', [
    {'xarray': '2026.9.0'}, {'torch': '2.16.0', 'torchvision': '0.29.2'}, {'importlib-metadata': '8.7.0'}],
    ids=['xarray alone', 'another torch', 'a pin of the client list'])
def test_the_openpi_requirements_follow_the_selected_file(tmp_path, change):
    text = (ROOT / 'install' / 'v2-constraints.txt').read_text()
    pins = _pins(ROOT / 'install' / 'v2-constraints.txt')
    for name, version in change.items():
        text = text.replace(f'{name}=={pins[name]}\n', f'{name}=={version}\n')
    selected = {**pins, **change}
    for name, path in _openpi_requirements(tmp_path, text).items():
        present, effective = _pins(ROOT / 'install' / name), _pins(path)
        assert effective == {**present, **{key: value for key, value in change.items() if key in present}}
        assert {key: selected[key] for key in effective if key in selected}.items() <= effective.items()
        # Each other line is the present one: the client commit, the comments and the included file.
        lines = zip((ROOT / 'install' / name).read_text().splitlines(), path.read_text().splitlines(), strict=True)
        assert {old.split('==')[0] for old, new in lines if old != new} <= set(change)


def test_a_full_lock_stops_the_openpi_jobs_early_at_the_pins_that_only_they_have(tmp_path):
    """The two lists were tested with their own versions only, so the script does not choose another one."""
    lock_file = next((ROOT / 'install').glob('lock-linux-*.txt'))
    lock, shared = _pins(lock_file), _pins(ROOT / 'install' / 'v2-constraints.txt')
    for name, phase in zip(OPENPI_LISTS, ('openpi-client-install', 'openpi-checkout'), strict=True):
        folder = tmp_path / phase
        folder.mkdir()
        differing = {key: version for key, version in _pins(ROOT / 'install' / name).items()
                     if key in lock and key not in shared and lock[key] != version}
        commands, result = _commands(folder, '--constraints', 'install/lock.txt', phases=[phase],
                                     files={'install/lock.txt': lock_file.read_text()})
        assert differing and result.returncode == 1 and commands == []
        *lines, message = result.stderr.splitlines()
        assert {line.split(': ', 1)[1] for line in lines} == {
            f'{key}=={version}, constraints file: {lock[key]}' for key, version in differing.items()}
        assert 'install/lock.txt disagrees with the pins that only the OpenPI jobs have' in message


def test_a_full_lock_is_accepted_when_the_branch_sets_the_openpi_pins_to_it(tmp_path):
    lock_file = next((ROOT / 'install').glob('lock-linux-*.txt'))
    lock, lists = _pins(lock_file), {}
    for name in OPENPI_LISTS:
        text = (ROOT / 'install' / name).read_text()
        for key, version in _pins(ROOT / 'install' / name).items():
            text = text.replace(f'{key}=={version}\n', f'{key}=={lock.get(key, version)}\n')
        lists[f'install/{name}'] = text
    for path in _openpi_requirements(tmp_path, lock_file.read_text(), files=lists).values():
        effective = _pins(path)
        assert {key: lock[key] for key in effective if key in lock}.items() <= effective.items()


@pytest.mark.parametrize('phase', ['torch', 'install', 'openpi-client-install', 'openpi-torch',
                                   'openpi-instrumentation-install', 'resolve'])
def test_a_wrong_constraints_path_stops_before_a_command(tmp_path, phase):
    commands, result = _commands(tmp_path, '--constraints', 'install/absent.txt', phases=[phase])
    assert result.returncode == 1 and commands == []
    assert result.stderr.splitlines() == ['run_candidate: no constraints file install/absent.txt in the unified '
                                          'checkout (give a path such as install/v2-constraints.txt)']


def test_constraints_without_a_torch_version_stop_the_torch_install(tmp_path):
    commands, result = _commands(tmp_path, '--constraints', 'install/other.txt', phases=['torch'],
                                 files={'install/other.txt': 'torchvision==0.29.2\n'})
    assert result.returncode == 1 and commands == []
    assert 'install/other.txt has no line torch==<version>' in result.stderr


@pytest.mark.parametrize('job, arguments, python', [
    ('openpi-client', (), 'python3.14'), ('openpi-client', ('--python', 'python3.99'), 'python3.99'),
    ('openpi-instrumentation', (), 'python3.13'), ('openpi-instrumentation', ('--python', 'python3.99'), 'python3.13')])
def test_the_chosen_python_makes_the_environment_of_a_job(tmp_path, job, arguments, python):
    folder = tmp_path / 'work' / 'venvs'
    commands, _ = _commands(tmp_path, '--venv', str(folder), *arguments, phases=[job])
    assert commands[0] == f'{python} -m venv {folder}/{job}'


def test_the_workflow_inputs_reach_each_job():
    text = WORKFLOW.read_text()
    workflow = yaml.safe_load(text)
    inputs = workflow[True]['workflow_dispatch']['inputs']      # YAML reads the key "on" as true
    assert set(inputs) == {'core_revision', 'vision_revision', 'language_revision', 'python_version', 'constraints',
                           'torch_index', 'setuptools_version'}
    assert not any(value['required'] or 'default' in value for value in inputs.values())
    # A push, a pull request and the schedule have no inputs, so they take the values after "||", or the script's.
    assert workflow['env'] == {
        'PEER_BRANCH': 'unified-model-interface-v2',
        'PYTHON_VERSION': "${{ github.event.inputs.python_version || '3.14' }}",
        'UMI_CONSTRAINTS': "${{ github.event.inputs.constraints || 'install/v2-constraints.txt' }}",
        'UMI_TORCH_INDEX': '${{ github.event.inputs.torch_index }}',
        'UMI_SETUPTOOLS': '${{ github.event.inputs.setuptools_version }}'}
    for name, job in workflow['jobs'].items():
        assert not set(job['env']) & set(workflow['env']), name      # a job value would hide the input
        setups = [step['with'] for step in job['steps'] if step.get('uses', '').startswith('actions/setup-python@')]
        # jaxlib 0.5.3 has no wheel for a Python after 3.13, so the job that installs it takes no input.
        python = '3.13' if name == 'openpi-instrumentation' else '${{ env.PYTHON_VERSION }}'
        assert setups == [{'python-version': python, 'cache': 'pip',
                           'cache-dependency-path': 'unified/${{ env.UMI_CONSTRAINTS }}'}], name
    assert text.count('v2-constraints.txt') == 2      # the text of the input and the default


def test_workflow_inputs_reach_scripts_only_through_the_environment():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    assert workflow['permissions'] == {'contents': 'read'}
    for name, job in workflow['jobs'].items():
        for step in job['steps']:
            assert '${{' not in step.get('run', ''), (name, step['name'])

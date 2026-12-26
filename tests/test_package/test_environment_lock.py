"""The full lock of the scoring platform and the doctor's comparison with it (offline)."""
import re
from pathlib import Path

import pytest

from brainscore import doctor

pytestmark = pytest.mark.unit

LOCK = Path(__file__).resolve().parents[2] / 'install' / 'lock-linux-py314-cu132.txt'


def test_the_lock_parses_with_every_line_pinned_and_no_duplicate():
    names, packages = [], 0
    for line in LOCK.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        if line.startswith('-'):
            assert line == '--extra-index-url https://download.pytorch.org/whl/cu132'
            continue
        packages += 1
        if ' @ ' in line:     # a package pinned to a git commit
            name, url = line.split(' @ ', 1)
            assert re.fullmatch(r'git\+https://\S+@[0-9a-f]{40}', url), line
        else:
            name, version = line.split('==', 1)
            assert re.fullmatch(r'[0-9][0-9A-Za-z.+!-]*', version), line
        names.append(doctor._normalized(name))
    assert len(names) == len(set(names)) == packages == 256
    lock = doctor.read_lock(LOCK)
    assert lock['torch'] == '2.16.0+cu132' and lock['quickbrain'] is None
    assert (lock['pip'], lock['setuptools'], lock['wheel']) == ('26.0.1', '82.0.1', '0.46.3')


def test_the_lock_names_the_python_and_setup_reads_the_same_line():
    import subprocess
    assert doctor.read_lock_python(LOCK) == '3.14.11'
    script = LOCK.with_name('setup.sh').read_text()
    pattern = re.search(r"sed -n '([^']+)' \"\$LOCK_FILE\"", script).group(1)
    out = subprocess.run(['sed', '-n', pattern, str(LOCK)], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == '3.14.11'
    assert '"python==$LOCK_PYTHON"' in script and 'python=3.' not in script


def test_the_doctor_leaves_out_the_four_brainscore_packages_the_fingerprint_leaves_out():
    from brainscore_core.environment_check import _BRAINSCORE_PACKAGES
    assert doctor._NOT_LOCKED == {doctor._normalized(distribution) for _module, distribution in _BRAINSCORE_PACKAGES}


def test_a_made_up_difference_is_reported():
    lock = {'numpy': '1.26.4', 'torch': '2.6.0+cu124', 'quickbrain': None}
    installed = {'numpy': '1.26.4', 'torch': '2.6.0', 'quickbrain': '0.1', 'extra-tool': '3.0',
                 'brainscore': '0.0'}
    differences = doctor.lock_differences(lock, installed)
    assert len(differences) == 2
    assert differences[0].startswith('extra-tool') and 'not in the lock' in differences[0]
    assert differences[1].startswith('torch') and 'lock 2.6.0+cu124' in differences[1]
    assert 'not installed' in doctor.lock_differences(lock, {'numpy': '1.26.4', 'torch': '2.6.0+cu124'})[0]


@pytest.fixture
def locked_platform_with_one_difference(monkeypatch):
    lock = doctor.read_lock(LOCK)
    installed = dict(lock, numpy='2.5.4')
    installed['quickbrain'] = '0.1'
    monkeypatch.setattr(doctor, '_lock_file', lambda: LOCK)
    monkeypatch.setattr(doctor, '_installed_distributions', lambda: installed)
    monkeypatch.setattr(doctor.platform, 'python_version', lambda: doctor.read_lock_python(LOCK))
    monkeypatch.setattr(doctor, '_dependency_rows', lambda: [])
    monkeypatch.setattr(doctor, '_import_rows', lambda: [])
    monkeypatch.setattr(doctor, '_asset_rows', lambda: [])
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')


def test_the_doctor_with_lock_reports_lock_differences_on_the_locked_platform(locked_platform_with_one_difference):
    text, problems = doctor.report(lock=True)
    assert 'lock-linux-py314-cu132.txt: 1 package(s) differ' in text
    assert re.search(r'XX numpy\s+2\.5\.4\s+lock 2\.5\.5', text)
    assert problems == 1 and 'setup.sh --lock' in text  # each lock difference is a problem
    assert doctor.main(['--lock']) == 1


def test_the_doctor_without_lock_gives_the_count_as_information(locked_platform_with_one_difference, capsys):
    text, problems = doctor.report()
    assert 'lock-linux-py314-cu132.txt: 1 package(s) differ' in text
    assert 'information, not a problem' in text and 'doctor --lock' in text
    assert 'numpy' not in text and problems == 0
    assert doctor.main([]) == 0
    assert '1 package(s) differ' in capsys.readouterr().out


def test_the_doctor_with_lock_stops_on_a_platform_without_a_lock(monkeypatch, capsys):
    monkeypatch.setattr(doctor, '_lock_file', lambda: None)
    assert doctor.main(['--lock']) == 2
    assert 'Run python -m brainscore.doctor without --lock' in capsys.readouterr().err


def test_another_pip_version_is_one_difference_and_so_is_another_python():
    lock = doctor.read_lock(LOCK)
    assert doctor.lock_differences(lock, dict(lock)) == []
    differences = doctor.lock_differences(lock, dict(lock, pip='26.2.2'))
    assert len(differences) == 1 and re.match(r'pip\s+26\.2\.2\s+lock 26\.0\.1', differences[0])
    assert 'not installed' in doctor.lock_differences(lock, {k: v for k, v in lock.items() if k != 'wheel'})[0]
    assert doctor.python_difference('3.11.15', '3.11.15') is None
    assert re.match(r'python\s+3\.11\.18\s+lock 3\.11\.15', doctor.python_difference('3.11.15', '3.11.18'))


def test_the_doctor_reports_a_python_other_than_the_lock(monkeypatch):
    lock = doctor.read_lock(LOCK)
    monkeypatch.setattr(doctor, '_lock_file', lambda: LOCK)
    monkeypatch.setattr(doctor, '_installed_distributions', lambda: dict(lock))
    monkeypatch.setattr(doctor.platform, 'python_version', lambda: '3.14.18')
    for name in ('_dependency_rows', '_import_rows', '_asset_rows'):
        monkeypatch.setattr(doctor, name, lambda: [])
    monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
    text, problems = doctor.report(lock=True)
    assert 'lock-linux-py314-cu132.txt: 1 package(s) differ' in text
    assert re.search(r'XX python\s+3\.14\.18\s+lock 3\.14\.11', text) and problems == 1


@pytest.mark.parametrize('platform_key', [('darwin', 'arm64', '3.14'), ('linux', 'aarch64', '3.14'),
                                          ('linux', 'x86_64', '3.11')])
def test_a_platform_without_a_lock_keeps_only_the_bounds(monkeypatch, platform_key):
    import sys
    system, machine, python = platform_key
    monkeypatch.setattr(sys, 'platform', system)
    monkeypatch.setattr(doctor.platform, 'machine', lambda: machine)
    monkeypatch.setattr(doctor.sys, 'version_info', tuple(int(p) for p in python.split('.')) + (0,))
    assert doctor._lock_file() is None
    monkeypatch.setattr(doctor, '_dependency_rows', lambda: [])
    monkeypatch.setattr(doctor, '_import_rows', lambda: [])
    monkeypatch.setattr(doctor, '_asset_rows', lambda: [])
    text, problems = doctor.report()
    assert 'full lock    none for this platform' in text
    assert 'never compared bit for bit with one of a locked platform' in ' '.join(text.split())
    assert 'XX' not in text.split('full lock', 1)[1].split('user-supplied', 1)[0]


def _pins(path):
    import re
    pins = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        match = re.match(r'^([A-Za-z0-9_.\-]+)==([^\s;#]+)', line.split('#')[0].strip())
        if match:
            pins[match.group(1).lower().replace('_', '-')] = match.group(2)
    return pins


def test_every_constraint_names_the_lock_version_without_its_local_tag():
    from pathlib import Path
    install = Path(__file__).resolve().parents[2] / 'install'
    constraints, lock = _pins(install / 'v2-constraints.txt'), _pins(install / 'lock-linux-py314-cu132.txt')
    differing = {name: (version, lock.get(name)) for name, version in constraints.items()
                 if (lock.get(name) or '').split('+')[0] != version}
    assert not differing, differing
    assert {'torch', 'torchvision'} <= set(constraints)     # run_candidate.sh reads both versions from this file
    commits = [line for line in (install / 'v2-constraints.txt').read_text().splitlines() if ' @ ' in line]
    assert commits and set(commits) <= set(LOCK.read_text().splitlines())     # a package pinned to a git commit


def test_the_conda_environment_names_the_constraint_versions_and_the_python_of_the_lock():
    import yaml
    install = LOCK.parent
    *conda, pip = yaml.safe_load((install / 'environment-unified.yml').read_text())['dependencies']
    assert f"python={doctor.read_lock_python(LOCK).rpartition('.')[0]}" in conda
    constraints = _pins(install / 'v2-constraints.txt')
    named = dict(re.sub('_', '-', line.lower()).split('==') for line in pip['pip'] if '==' in line)
    assert named and named.items() <= constraints.items()


def test_each_extra_accepts_the_lock_version_of_each_package_it_names():
    """An extra installed into the locked environment keeps the lock's version: each requirement of each
    extra in pyproject.toml whose package is in the lock accepts that version (without its local tag)."""
    import tomllib
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    pyproject = tomllib.loads((LOCK.parents[1] / 'pyproject.toml').read_text(encoding='utf-8'))
    lock = {canonicalize_name(name): version for name, version in doctor.read_lock(LOCK).items()}
    refused, checked = [], 0
    for extra, requirements in pyproject['project']['optional-dependencies'].items():
        for text in requirements:
            requirement = Requirement(text)
            version = lock.get(canonicalize_name(requirement.name))
            if version is None:          # not in the lock, or pinned to a git commit
                continue
            checked += 1
            if not requirement.specifier.contains(version.split('+')[0], prereleases=True):
                refused.append(f'{extra}: {text} refuses the lock version {version}')
    assert checked and not refused, refused


def test_the_openpi_instrumentation_list_names_the_constraint_version_of_each_package_both_name():
    """run_candidate.sh installs that list with -c v2-constraints.txt (test_run_candidate.py checks the
    command): a different version stops pip."""
    install = LOCK.parent
    constraints, openpi = _pins(install / 'v2-constraints.txt'), _pins(install / 'openpi-instrumentation-tests.txt')
    differing = {name: (version, constraints[name]) for name, version in openpi.items()
                 if name in constraints and constraints[name] != version}
    assert openpi and not differing, differing


def test_the_checks_run_on_the_python_of_the_lock():
    import yaml
    python, root = doctor.read_lock_python(LOCK).rpartition('.')[0], LOCK.parents[1]
    assert {key[2] for key in doctor.LOCKS} == {python}
    assert f'UMI_BASE_PYTHON:-python{python}}}' in (root / 'install' / 'run_candidate.sh').read_text()
    workflows = root / '.github' / 'workflows'
    assert f"python_version || '{python}'" in (workflows / 'offline-tests.yml').read_text()
    for name in ('pin-agreement.yml', 'plugin-lint.yml'):
        steps = [step for job in yaml.safe_load((workflows / name).read_text())['jobs'].values() for step in job['steps']]
        assert [step['with']['python-version'] for step in steps
                if step.get('uses', '').startswith('actions/setup-python@')] == [python], name

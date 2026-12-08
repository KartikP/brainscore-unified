"""Exercise pytest itself so skipped/empty runs cannot masquerade as success."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize('cpu_only,torch_present', [
    ('1', True), ('0', True), ('', True), ('1', False),
])
def test_cpu_profile_applies_outside_unified(tmp_path, cpu_only, torch_present):
    """Peer suites get CPU selection without depending on unified's conftest."""
    if torch_present:
        # Simulate an advertised accelerator even on a CPU-only test machine.
        (tmp_path / 'torch.py').write_text(
            'from types import SimpleNamespace\n'
            'cuda = SimpleNamespace(is_available=lambda: True)\n'
            'backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))\n'
        )
        expected = cpu_only != '1'
        source = (
            'import torch\n'
            'def test_selection():\n'
            f'    assert torch.cuda.is_available() is {expected}\n'
            f'    assert torch.backends.mps.is_available() is {expected}\n'
            'def test_device_override(monkeypatch):\n'
            '    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)\n'
            '    assert torch.cuda.is_available()\n'
        )
    else:
        (tmp_path / 'conftest.py').write_text('import sys\nsys.modules["torch"] = None\n')
        source = 'def test_without_torch(): pass\n'
    (tmp_path / 'test_sample.py').write_text(source)
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', UMI_TEST_CPU_ONLY=cpu_only)
    env['PYTHONPATH'] = os.pathsep.join([
        str(tmp_path), str(Path(__file__).resolve().parents[2]),
        env.get('PYTHONPATH', ''),
    ])
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', str(tmp_path), '-q',
         '-p', 'brainscore.validation.cpu_profile'],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f'{2 if torch_present else 1} passed' in result.stdout


@pytest.mark.parametrize('source,code,passed,unexpected', [
    ('def test_ok(): assert True', 0, 1, 0),
    ('import pytest\ndef test_skip(): pytest.skip("data missing")', 1, 0, 1),
    ('import pytest\ndef test_ok(): pass\ndef test_skip(): pytest.skip("missing")', 1, 1, 1),
    ('import pytest\npytest.importorskip("missing_umi_test_dependency")', 5, 0, 1),
    ('def test_bad(): assert False', 1, 0, 0),
    ('', 5, 0, 0),
    # a strict expected failure is a stated known fault, not a skip; its unexpected pass fails the run
    ('import pytest\ndef test_ok(): pass\n@pytest.mark.xfail(strict=True, reason="known")\n'
     'def test_known(): assert False', 0, 1, 0),
    ('import pytest\ndef test_ok(): pass\n@pytest.mark.xfail(strict=True, reason="known")\n'
     'def test_known(): pass', 1, 1, 0),
])
def test_required_profile_exit_status(tmp_path, source, code, passed, unexpected):
    (tmp_path / 'test_sample.py').write_text(source)
    report = tmp_path / 'checks.json'
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    paths = [str(Path(__file__).resolve().parents[2])]
    paths.extend(str(Path(part or '.').resolve())
                 for part in env.get('PYTHONPATH', '').split(os.pathsep))
    env['PYTHONPATH'] = os.pathsep.join(paths)
    result = subprocess.run([
        sys.executable, '-m', 'pytest', str(tmp_path), '-q',
        '-p', 'brainscore.validation.required_checks',
        '--umi-check-report', str(report),
    ], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == code, result.stdout + result.stderr
    evidence = json.loads(report.read_text())
    assert len(evidence['passed']) == passed
    assert len(evidence['unexpected_skips']) == unexpected


def test_required_profile_accounts_for_every_test_under_xdist(tmp_path):
    # The GitHub jobs install the test extra and run this suite with -n; there a skip here
    # is an unexpected skip and fails the job, so a missing plugin still fails in CI.
    pytest.importorskip('xdist', reason='pytest-xdist is not installed; install brainscore[test]')
    (tmp_path / 'test_sample.py').write_text(
        'import pytest\n'
        'def test_a(): pass\n'
        'def test_b(): pass\n'
        'def test_skip(): pytest.skip("missing")\n')
    report = tmp_path / 'checks.json'
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    paths = [str(Path(__file__).resolve().parents[2])]
    paths.extend(str(Path(part or '.').resolve())
                 for part in env.get('PYTHONPATH', '').split(os.pathsep))
    env['PYTHONPATH'] = os.pathsep.join(paths)
    result = subprocess.run([
        sys.executable, '-m', 'pytest', str(tmp_path), '-q', '-n', '2', '-p', 'xdist.plugin',
        '-p', 'brainscore.validation.required_checks', '--umi-check-report', str(report),
    ], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1, result.stdout + result.stderr
    evidence = json.loads(report.read_text())
    assert len(evidence['selected']) == 3
    assert len(evidence['passed']) == 2
    assert len(evidence['unexpected_skips']) == 1


def test_optional_permission_is_scoped_to_test_and_reason():
    from types import SimpleNamespace
    from brainscore.validation.required_checks import RequiredChecks
    plugin = RequiredChecks('unused.json', 'unified')
    node = 'tests/test_experiments/test_openpi_instrumentation.py'
    for nodeid, reason in [
        (node, 'Set OPENPI_SOURCE for optional OpenPI/JAX qualification'),
        (node, 'unexpected dependency failure'),
        ('tests/test_new_required.py', 'Set OPENPI_SOURCE for optional OpenPI/JAX qualification'),
    ]:
        plugin._record_skip(SimpleNamespace(nodeid=nodeid, longrepr=reason))
    assert [entry['optional'] for entry in plugin.skipped] == [True, False, False]


@pytest.mark.parametrize('profile,expected_code', [
    ('unified', 0), ('openpi-client', 1), ('openpi-instrumentation', 1),
])
def test_client_profile_rejects_the_offline_skip_exemption(tmp_path, profile, expected_code):
    """A missing client may skip in the base job, but must fail its dedicated job."""
    tests = tmp_path / 'tests' / 'test_experiments'   # the path the exemption names
    tests.mkdir(parents=True)
    (tests / 'test_openpi_remote.py').write_text(
        'import pytest\n'
        'def test_ok(): pass\n'
        'def test_loopback_record_ablate_ack_and_cleanup():\n'
        '    pytest.skip("could not import \'openpi_client.msgpack_numpy\': '
        'No module named \'openpi_client\'")\n'
    )
    report = tmp_path / 'checks.json'
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    paths = [str(Path(__file__).resolve().parents[2])]
    paths.extend(str(Path(part or '.').resolve())
                 for part in env.get('PYTHONPATH', '').split(os.pathsep))
    env['PYTHONPATH'] = os.pathsep.join(paths)
    result = subprocess.run(
        [
            sys.executable, '-m', 'pytest', 'tests', '-q',
            '-p', 'brainscore.validation.required_checks',
            '--umi-repository', profile,
            '--umi-check-report', str(report),
        ],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == expected_code, result.stdout + result.stderr
    evidence = json.loads(report.read_text())
    assert len(evidence['passed']) == 1
    assert len(evidence['skipped']) == 1
    assert len(evidence['unexpected_skips']) == expected_code


@pytest.mark.parametrize('failure', ['missing_report', 'timeout'])
def test_workspace_rejects_incomplete_run(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace
    from brainscore.validation import workspace
    root = tmp_path / 'repos'
    for repo in workspace.SUITES:
        (root / repo / 'tests').mkdir(parents=True)

    def git(command, **kwargs):
        if command[1] == 'rev-parse':
            return 'a' * 40
        return '' if kwargs.get('text') else b''

    def run(command, **kwargs):
        if failure == 'timeout':
            raise subprocess.TimeoutExpired(command, kwargs['timeout'])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(workspace.subprocess, 'check_output', git)
    monkeypatch.setattr(workspace.subprocess, 'run', run)
    out = tmp_path / 'report.json'
    assert workspace.qualify(root, out) == 1
    report = json.loads(out.read_text())
    assert all(row['returncode'] != 0 for row in report['repositories'].values())


def test_a_plugin_test_collected_from_another_folder_keeps_its_source_id(tmp_path):
    # An installed run collects the plugin tests from site-packages, outside the rootdir.
    plugin = tmp_path / 'site' / 'brainscore' / 'benchmarks' / 'demo'
    plugin.mkdir(parents=True)
    (plugin / 'test_demo.py').write_text('class TestDemo:\n    def test_ok(self): pass\n')
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'pytest.ini').write_text('[pytest]\n')
    report = run / 'checks.json'
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).resolve().parents[2]),
                                         *(str(Path(part or '.').resolve())
                                           for part in env.get('PYTHONPATH', '').split(os.pathsep))])
    result = subprocess.run([
        sys.executable, '-m', 'pytest', str(plugin / 'test_demo.py'), '-q',
        '-p', 'brainscore.validation.required_checks', '--umi-check-report', str(report),
    ], cwd=run, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    evidence = json.loads(report.read_text())
    expected = 'brainscore/benchmarks/demo/test_demo.py::TestDemo::test_ok'
    assert evidence['selected'] == [expected]
    assert evidence['passed'] == [expected]


def test_installed_mode_refuses_a_wheel_without_a_plugin_test(tmp_path):
    import zipfile
    from brainscore.validation.workspace import missing_plugin_tests
    checkout = tmp_path / 'unified'
    plugin = checkout / 'brainscore' / 'benchmarks' / 'demo'
    plugin.mkdir(parents=True)
    for name in ('test.py', 'test_topic.py'):
        (plugin / name).write_text('')
    wheels = tmp_path / 'wheels'
    wheels.mkdir()
    with zipfile.ZipFile(wheels / 'brainscore-0.1-py3-none-any.whl', 'w') as archive:
        archive.writestr('brainscore-0.1.dist-info/RECORD',
                         'brainscore/benchmarks/demo/test.py,sha256=x,0\n')
    assert missing_plugin_tests(checkout, wheels) == ['brainscore/benchmarks/demo/test_topic.py']


def test_a_test_worker_keeps_one_math_thread_and_a_plain_run_its_own(monkeypatch):
    threadpoolctl = pytest.importorskip('threadpoolctl')
    import numpy  # noqa: F401  (loads the math library whose threads are counted)
    from brainscore.validation.cpu_profile import worker_math_threads
    monkeypatch.delenv('PYTEST_XDIST_WORKER', raising=False)
    before = [pool['num_threads'] for pool in threadpoolctl.threadpool_info()]
    with worker_math_threads():
        assert [pool['num_threads'] for pool in threadpoolctl.threadpool_info()] == before
    monkeypatch.setenv('PYTEST_XDIST_WORKER', 'gw0')
    with worker_math_threads():
        assert all(pool['num_threads'] == 1 for pool in threadpoolctl.threadpool_info())

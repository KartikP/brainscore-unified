"""Tier markers of the unified suite, and one math thread per test worker: one pytest plugin for ``tests`` and
``brainscore/benchmarks``.

Both conftest files name this module in ``pytest_plugins``; pytest registers it once by name, so
a joint collection marks each test once, and a plugin folder that runs alone gets the same markers.
The suites of core, vision and language do not load it (the workspace launcher loads only
``brainscore.validation.cpu_profile`` there): only unified runs the whole-brain fit.
"""
import contextlib
import os

import pytest

_TIERS = ('unit', 'integration', 'slow')

# Files that start subprocesses, bind sockets or measure time. Under pytest-xdist
# (--dist loadgroup) they all run on one worker, one after another, so they never
# race each other for ports, git state or CPU.
SERIAL_FILES = {
    'test_record_validation.py', 'test_libero_transport.py', 'test_run_candidate.py',
    'test_openpi_remote.py', 'test_integration_runner.py', 'test_check_pins.py',
    'test_environment_sessions.py', 'test_required_checks.py',
    'test_mirage_umi.py', 'test_mirage_overhead.py', 'test_generic_plugin_suite.py', 'test_templates_as_copied.py',
}
# Qualification and documented-example tests. The per-PR tier skips them (see
# brainscore.validation.workspace); push to v2 and a manual full run include them.
QUALIFICATION_FILES = {'test_external_qualification.py', 'test_mirage_umi.py', 'test_mirage_overhead.py',
                       'test_generic_plugin_suite.py'}
QUALIFICATION_TESTS = {
    'test_contrastive_steering_tool.py::test_documented_steering_example_runs',
    'test_leace_tool.py::test_documented_leace_example_runs',
    'test_linear_probe_tool.py::test_documented_cpu_example_runs_without_downloads',
    'test_extension_templates.py::test_documented_code_blocks_run',
    'test_notebook_validation.py::test_execution_retains_failure_without_changing_source',
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        path = item.path.name
        if path in SERIAL_FILES:
            item.add_marker(pytest.mark.serial)
            item.add_marker(pytest.mark.xdist_group('serial'))
        if path in QUALIFICATION_FILES or any(
                item.nodeid.split('/')[-1].split('[')[0] == test for test in QUALIFICATION_TESTS):
            item.add_marker(pytest.mark.qualification)
        if not any(item.get_closest_marker(t) for t in _TIERS):
            item.add_marker(pytest.mark.unit)


def worker_math_threads():
    """One math-library thread in a pytest-xdist worker (a plain run is not changed): the workers share the cores,
    and several threads in each stalled a small LAPACK call of the whole-brain fit (``eigh`` in himalaya) for more than
    10 minutes on a 4-core runner."""
    if 'PYTEST_XDIST_WORKER' not in os.environ:
        return contextlib.nullcontext()
    from threadpoolctl import threadpool_limits        # a dependency of scikit-learn
    return threadpool_limits(limits=1)


@pytest.fixture(autouse=True, scope='session')
def one_math_thread_per_worker():
    with worker_math_threads():
        yield

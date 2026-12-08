"""Opt-in CPU selection for tests in any coordinated repository."""
import contextlib
import os

import pytest


@pytest.fixture(autouse=True)
def requested_cpu_profile(monkeypatch):
    """Keep CPU checks off accelerators; individual device tests may override this."""
    if os.environ.get('UMI_TEST_CPU_ONLY') != '1':
        return
    try:
        import torch
    except ImportError:
        # Core and the OpenPI client checks also run without Torch installed.
        return
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)


def worker_math_threads():
    """One math-library thread in a pytest-xdist worker (a plain run is not changed): the workers share the cores,
    and several threads in each stalled a small LAPACK call of the whole-brain fit (``eigh`` in himalaya) for more than
    10 minutes on a 4-core runner. Without ``threadpoolctl`` (a repository without scikit-learn) nothing changes."""
    if 'PYTEST_XDIST_WORKER' not in os.environ:
        return contextlib.nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(limits=1)


@pytest.fixture(autouse=True, scope='session')
def one_math_thread_per_worker():
    with worker_math_threads():
        yield

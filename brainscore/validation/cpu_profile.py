"""Opt-in CPU selection for tests in any coordinated repository."""
import functools
import os

import pytest


__all__ = ['requested_cpu_profile']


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
    # A cached function has __wrapped__, as the one of torch: torch 2.16 reads it when torch._dynamo loads.
    monkeypatch.setattr(torch.backends.mps, 'is_available', functools.cache(lambda: False))

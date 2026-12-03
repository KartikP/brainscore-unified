from functools import partial

from brainscore import benchmark_registry


def _load(**configuration):
    from .benchmark import Allen2022Cortex
    return Allen2022Cortex(**configuration)


# The whole-cortex form: the reliable fsaverage vertices of the 8 participants. See benchmark.py.
benchmark_registry['Allen2022-fMRI-nsd-cortex'] = partial(_load, identifier='Allen2022-fMRI-nsd-cortex')

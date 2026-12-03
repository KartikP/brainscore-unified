from functools import partial

from brainscore import benchmark_registry


def _load(**configuration):
    from .benchmark import Allen2022Cortex
    return Allen2022Cortex(**configuration)


# The whole-cortex form: the reliable fsaverage vertices of the 8 participants. See benchmark.py.
benchmark_registry['Allen2022-fMRI-nsd-cortex'] = partial(_load, identifier='Allen2022-fMRI-nsd-cortex')
# The same with more images and fewer participants, as the 4subj benchmarks of brainscore_vision: the 1,000
# shared images (800 for the fit, 200 for the score) of the 4 participants who saw each of them three times.
benchmark_registry['Allen2022-fMRI-nsd-cortex-4subj'] = partial(
    _load, identifier='Allen2022-fMRI-nsd-cortex-4subj',
    n_images=1000)


def _load_own_images(**configuration):
    from .benchmark import Allen2022CortexOwnImages
    return Allen2022CortexOwnImages(**configuration)


# Proposed identifier, not approved by the owner yet: participants 1, 2, 5 and 7, a fit on each one's own
# images (about 9,000) and a score on the 1,000 shared images. See benchmark.py.
benchmark_registry['Allen2022-fMRI-nsd-cortex-own-images'] = partial(
    _load_own_images, identifier='Allen2022-fMRI-nsd-cortex-own-images')

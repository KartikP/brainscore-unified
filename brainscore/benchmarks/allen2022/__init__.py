from functools import partial

from brainscore import benchmark_registry
from .benchmark import Allen2022Cortex, Allen2022CortexFsaverage5, Allen2022CortexOwnImages


# The whole cortex, fitted on shared images: the 515 shared images of the 8 participants. See benchmark.py.
benchmark_registry['Allen2022-fMRI-nsd-cortex-shared515'] = partial(
    Allen2022Cortex, identifier='Allen2022-fMRI-nsd-cortex-shared515')
# The same on the 20,484 vertices of fsaverage5, for fitted subjects and for subjects that predict the vertices
# themselves; a subject that takes clips only sees each image as a still clip of 3 s. See benchmark.py.
benchmark_registry['Allen2022-fMRI-nsd-cortex-shared515-fsaverage5'] = partial(
    Allen2022CortexFsaverage5, identifier='Allen2022-fMRI-nsd-cortex-shared515-fsaverage5')
# The same on the 1,000 shared images (800 for the fit, 200 for the score) of participants 1, 2, 5 and 7, who saw
# each of them three times.
benchmark_registry['Allen2022-fMRI-nsd-cortex-shared1000'] = partial(
    Allen2022Cortex, identifier='Allen2022-fMRI-nsd-cortex-shared1000',
    n_images=1000)


# The full data of participants 1, 2, 5 and 7: a fit on each one's own images (about 9,000) and a score on the
# 1,000 shared images. Reserved by the owner for gated scoring; the code has no mark for it (no gate is built), so
# this registration is an ordinary one until the gate exists. See benchmark.py.
benchmark_registry['Allen2022-fMRI-nsd-cortex-full'] = partial(
    Allen2022CortexOwnImages, identifier='Allen2022-fMRI-nsd-cortex-full')

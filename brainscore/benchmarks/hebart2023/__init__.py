from functools import partial

from brainscore import benchmark_registry
from .benchmark import Hebart2023Things


# One whole-brain benchmark: every brain-mask voxel of the 3 participants, fitted from the model's cortex layers.
# A region or a stricter limit is a mask of its table (region_score). See benchmark.py.
benchmark_registry['Hebart2023-fMRI-things-cortex'] = partial(
    Hebart2023Things, identifier='Hebart2023-fMRI-things-cortex')

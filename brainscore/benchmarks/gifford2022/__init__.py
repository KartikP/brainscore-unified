from functools import partial

from brainscore import benchmark_registry
from .benchmark import Gifford2022Things


# THINGS EEG2: the 17 occipital and parietal channels of 10 participants, each sensor and time point from 60 to
# 500 ms predicted from the model's cortex layers. See benchmark.py.
benchmark_registry['Gifford2022-EEG-things'] = partial(Gifford2022Things, identifier='Gifford2022-EEG-things')

from brainscore import benchmark_registry
from .benchmark import Gifford2022Things


# THINGS EEG2: the 17 occipital and parietal channels of 10 participants, each sensor and time point from 60 to
# 500 ms predicted from the model's cortex layers. See benchmark.py.
benchmark_registry['Gifford2022-EEG-things'] = lambda: Gifford2022Things(identifier='Gifford2022-EEG-things')
# The small form: the fit on the training images of the first 300 concepts (3,000 images), the same 200 test images
# and 10 participants. Its values are not comparable with those of the full form (README.md).
benchmark_registry['Gifford2022-EEG-things-3000'] = lambda: Gifford2022Things(
    identifier='Gifford2022-EEG-things-3000', training_concepts=300)

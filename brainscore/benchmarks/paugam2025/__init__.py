from functools import partial

from brainscore import benchmark_registry
from .benchmark import Paugam2025Mario, Paugam2025MarioButtons


# The five public participants pooled; the participant's own play on vision:video (with its middle frame on
# vision:image and its sound on audio), neural:cortex requested. See benchmark.py.
benchmark_registry['Paugam2025-fMRI-mario-cortex'] = partial(Paugam2025Mario, identifier='Paugam2025-fMRI-mario-cortex')
# The behavior form: the buttons the participant held in each TR, on the same rows and the same test runs.
benchmark_registry['Paugam2025-behavior-mario-buttons'] = partial(
    Paugam2025MarioButtons, identifier='Paugam2025-behavior-mario-buttons')

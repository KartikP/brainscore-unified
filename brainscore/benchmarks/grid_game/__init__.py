"""Closed-loop grid-game benchmark — registered variant.

The closed-loop reach-the-goal game as a Brain-Score ``Benchmark`` (scored
through a closed-loop session), in two forms of the board: pictures and text. See ``benchmark.py``.
"""
from functools import partial

from brainscore import benchmark_registry
from .benchmark import GridGameBenchmark


# One form of the board per benchmark: no suffix = the picture board, '-text' = the text board.
benchmark_registry['GridGame-reach-5x5'] = partial(GridGameBenchmark, size=5)
benchmark_registry['GridGame-reach-5x5-text'] = partial(GridGameBenchmark, size=5, channels=('text',))

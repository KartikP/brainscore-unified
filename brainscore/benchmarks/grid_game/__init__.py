"""Closed-loop grid-game benchmark — registered variant.

The closed-loop reach-the-goal game as a Brain-Score ``Benchmark`` (scored
through a closed-loop session), in two forms of the board: pictures and text. See ``benchmark.py``.
"""
from brainscore import benchmark_registry


def _load(**configuration):
    from .benchmark import GridGameBenchmark
    return GridGameBenchmark(**configuration)


# One form of the board per benchmark: no suffix = the picture board, '-text' = the text board.
benchmark_registry['GridGame-reach-5x5'] = lambda: _load(size=5)
benchmark_registry['GridGame-reach-5x5-text'] = lambda: _load(size=5, channels=('text',))

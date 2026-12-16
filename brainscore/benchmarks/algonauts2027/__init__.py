"""The three Algonauts 2027 within-game fMRI benchmarks: one data set and one benchmark per game (``README.md``).

The registry lines build the benchmark only when it is asked for; the import of this folder reads no data and imports
no fit library. ``scoring.py``, ``splits.py`` and ``media.py`` also run outside Brain-Score (their module texts).
"""
from brainscore import benchmark_registry


def _game(game: str, identifier: str):
    from .benchmark import Algonauts2027Game
    return Algonauts2027Game(game, identifier=identifier)


# Fit on the fit visits, score the test visits of each participant of the game; validation: Algonauts2027Game.validate
benchmark_registry['Algonauts2027-fMRI-mario-cortex'] = lambda: _game('mario', 'Algonauts2027-fMRI-mario-cortex')
benchmark_registry['Algonauts2027-fMRI-mario3-cortex'] = lambda: _game('mario3', 'Algonauts2027-fMRI-mario3-cortex')
benchmark_registry['Algonauts2027-fMRI-shinobi-cortex'] = lambda: _game(
    'shinobi', 'Algonauts2027-fMRI-shinobi-cortex')

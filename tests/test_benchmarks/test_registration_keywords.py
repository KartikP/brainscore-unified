"""A fixed benchmark registration refuses a keyword that it does not take.

``brainscore.load_benchmark(identifier, **configuration)`` gives the keywords to the
registered factory. These registrations fix their arguments: a ``lambda:`` with no
parameter refuses each keyword, and EWoK fixes ``mode`` for each identifier. A
stand-in class takes the place of each benchmark class, so no data loads.
"""
import importlib

import pytest

import brainscore


class _StandIn:
    def __init__(self, *arguments, **configuration):
        self.arguments, self.configuration = arguments, configuration


# (identifier, module of the registry line, class name, refused keyword, call without keywords)
FIXED = [
    ('LeBel2023-UTS03-encoding-smoke', 'lebel2023', 'LeBel2023EncodingWordLevel', {'max_targets': 1},
     {'identifier': 'LeBel2023-UTS03-encoding-smoke', 'pooling': 'lanczos', 'max_targets': 2000}),
    ('GridGame-reach-5x5', 'grid_game', 'GridGameBenchmark', {'size': 7}, {'size': 5}),
    ('Gifford2022-EEG-things', 'gifford2022', 'Gifford2022Things', {'identifier': 'other'},
     {'identifier': 'Gifford2022-EEG-things'}),
    ('Gifford2022-EEG-things', 'gifford2022', 'Gifford2022Things', {'training_concepts': 300},
     {'identifier': 'Gifford2022-EEG-things'}),
    ('Gifford2022-EEG-things-3000', 'gifford2022', 'Gifford2022Things', {'training_concepts': 1000},
     {'identifier': 'Gifford2022-EEG-things-3000', 'training_concepts': 300}),
    ('EWoK-core-1.0-choice', 'ewok', 'EWoKBenchmark', {'mode': 'logprobs'}, {'mode': 'choice'}),
]


@pytest.mark.parametrize('identifier, folder, name, refused, configuration', FIXED,
                         ids=[entry[0] for entry in FIXED])
def test_fixed_registration_refuses_a_keyword(monkeypatch, identifier, folder, name, refused, configuration):
    monkeypatch.setattr(importlib.import_module(f'brainscore.benchmarks.{folder}'), name, _StandIn)
    with pytest.raises(TypeError):
        brainscore.load_benchmark(identifier, **refused)
    built = brainscore.load_benchmark(identifier)
    assert (built.arguments, built.configuration) == ((), configuration)

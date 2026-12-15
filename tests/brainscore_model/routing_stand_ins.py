"""Stand-ins of the routing tests: an extractor with no identifier that logs the layers it is asked for, and
one session that records regions or answers a choice on a one-row table."""
import numpy as np

from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


class Extractor:
    # No identifier attribute: extraction is an explicit role, not a name heuristic.
    def __init__(self, value=1):
        self.value = value
        self.calls = []

    def __call__(self, stimuli, *, layers):
        self.calls.append(layers)
        return NeuroidAssembly(
            np.full((len(stimuli), 4 * len(layers)), self.value),
            dims=('presentation', 'neuroid'),
            coords={'layer': ('neuroid', np.repeat(layers, 4)),
                    'neuroid_id': ('neuroid', np.arange(4 * len(layers)))},
        )


def record_regions(model, columns, *regions):
    """The payload of each requested region, from one session on a one-row table."""
    stimuli = StimulusSet({'stimulus_id': ['s0'], **{column: ['input'] for column in columns}})
    stimuli.identifier = 'api-cohesion-' + '-'.join(columns)
    session = stimulus_session(stimuli, [f'neural:{region}' for region in regions])
    model.participate(session)
    return [session.collect(f'neural:{region}') for region in regions]


def choice_answer(model, task):
    """The behavior:choice answer of one session on a one-sentence table."""
    stimuli = StimulusSet({'stimulus_id': ['s0'], 'sentence': ['hello']})
    stimuli.identifier = 'api-cohesion-answer'
    session = stimulus_session(stimuli, ['behavior:choice'], task)
    model.participate(session)
    return session.collect('behavior:choice')

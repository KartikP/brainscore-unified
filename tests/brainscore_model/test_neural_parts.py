"""BrainScoreModel answers a composite region in parts when a session asks layers_per_pass."""
import numpy as np
import pandas as pd
import pytest

from brainscore import BrainScoreModel
from brainscore.selection import CompositeSelector
from brainscore_core.streaming_helpers import neural_response, stimulus_session
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly

pytestmark = pytest.mark.unit
WIDTH = {'a': 4, 'b': 3, 'c': 5}
STIMULI = pd.DataFrame({'stimulus_id': ['s0', 's1', 's2'], 'image_path': ['0.png', '1.png', '2.png']})


def _extractor(calls):
    def extract(stimuli, layers):
        calls.append(list(layers))
        rows = np.arange(len(stimuli))[:, None]
        blocks = [rows * 10 + np.arange(WIDTH[layer]) + 100 * i for i, layer in enumerate(WIDTH) if layer in layers]
        return NeuroidAssembly(np.concatenate(blocks, axis=1).astype(float), dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', list(stimuli['stimulus_id'])),
            'image_path': ('presentation', list(stimuli['image_path'])),
            'layer': ('neuroid', [layer for layer in WIDTH if layer in layers for _ in range(WIDTH[layer])]),
            'neuroid_id': ('neuroid', [f'{layer}.{u}' for layer in WIDTH if layer in layers
                                       for u in range(WIDTH[layer])])})
    return extract


def _model(selector, calls):
    return BrainScoreModel('parts', region_layer_map={'cortex': selector, 'V1': 'a'},
                           extractor={'vision': _extractor(calls)})


@pytest.mark.parametrize('selector', [
    CompositeSelector((('a', None), ('b', None), ('c', None))),
    CompositeSelector((('a', (0, 2)), ('b', ()), ('c', (4, 1)))),        # a unit subset; b gives no unit
])
def test_a_composite_region_comes_in_parts_equal_to_the_whole(selector):
    calls = []
    whole = neural_response(_model(selector, calls), STIMULI, ['neural:cortex'])
    session = stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=2)
    _model(selector, calls).participate(session)
    assert [event.meta['neuroid_part'] for event in session.emitted] == ['a+b', 'c']
    assert calls[1:] == [['a', 'b'], ['c']]             # one pass per part
    joined = session.collect('neural:cortex')
    assert np.array_equal(joined.values, whole.values)
    for coordinate in ('layer', 'neuroid_id', 'region'):
        assert list(joined[coordinate].values) == list(whole[coordinate].values)


def test_a_region_of_one_layer_and_a_delivery_one_row_at_a_time_answer_in_one_event():
    calls = []
    session = stimulus_session(STIMULI, ['neural:V1'], layers_per_pass=1)
    _model(CompositeSelector((('a', None), ('b', None))), calls).participate(session)
    assert len(session.emitted) == 1 and 'neuroid_part' not in session.emitted[0].meta
    session = stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=1, streaming=True)
    _model(CompositeSelector((('a', None), ('b', None))), calls).participate(session)
    assert len(session.emitted) == 3 and all('neuroid_part' not in event.meta for event in session.emitted)


def test_a_part_is_recorded_only_when_the_one_before_was_given():
    calls, seen = [], []
    session = stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=1)
    session.source.history_limit = 0
    with session.observe(on_output=lambda event: seen.append((len(calls), event.meta['neuroid_part']))):
        _model(CompositeSelector((('a', None), ('b', None), ('c', None))), calls).participate(session)
    assert seen == [(1, 'a'), (2, 'b'), (3, 'c')] and session.emitted == []

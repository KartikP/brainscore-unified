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
    extract.independent_layers = True       # a layer's values do not depend on the other layers asked
    return extract


def _model(selector, calls):
    return BrainScoreModel('parts', region_layer_map={'cortex': selector, 'V1': 'a'},
                           extractor={'vision': _extractor(calls)})


@pytest.mark.parametrize('selector, per_pass, parts, passes', [
    (CompositeSelector((('a', None), ('b', None), ('c', None))), 2, ['a+b', 'c'], [['a', 'b'], ['c']]),
    (CompositeSelector((('a', (0, 2)), ('b', ()), ('c', (4, 1)))), 1, ['a', 'c'], [['a'], ['c']]),   # b gives no unit
])
def test_a_composite_region_comes_in_parts_equal_to_the_whole(selector, per_pass, parts, passes):
    calls = []
    whole = neural_response(_model(selector, calls), STIMULI, ['neural:cortex'])
    session = stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=per_pass)
    _model(selector, calls).participate(session)
    assert [event.meta['neuroid_part'] for event in session.emitted] == parts
    assert calls[1:] == passes             # one pass per part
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


# Repairs of the outside review of stage 1 (F4, F11, F14).

def test_one_layer_per_part_skips_a_layer_that_gives_no_unit():
    calls = []
    selector = CompositeSelector((('a', (0, 2)), ('b', ()), ('c', (4, 1))))
    whole = neural_response(_model(selector, calls), STIMULI, ['neural:cortex'])
    session = stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=1)
    _model(selector, calls).participate(session)
    assert [event.meta['neuroid_part'] for event in session.emitted] == ['a', 'c']
    assert np.array_equal(session.collect('neural:cortex').values, whole.values)


class _Joint(CompositeSelector):
    splits_by_layer = False          # a selector that would choose units across layers


@pytest.mark.parametrize('selector', [CompositeSelector((('a', (0, 1)), ('b', None), ('a', (2, 3)))),
                                      _Joint((('a', None), ('b', None)))])
def test_a_selector_that_cannot_be_split_answers_in_one_event(selector):
    calls = []
    whole = neural_response(_model(selector, calls), STIMULI, ['neural:cortex'])
    session = stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=1)
    _model(selector, calls).participate(session)
    assert len(session.emitted) == 1 and 'neuroid_part' not in session.emitted[0].meta
    assert np.array_equal(session.collect('neural:cortex').values, whole.values)


@pytest.mark.parametrize('declaration', [{}, {'independent_layers': False}, {'reset': lambda self: None}])
def test_an_extractor_that_does_not_declare_independent_layers_answers_in_one_event(declaration):
    calls = []
    extractor = type('Extractor', (), {'__call__': lambda self, stimuli, layers: _extractor(calls)(stimuli, layers),
                                       **declaration})()
    model = BrainScoreModel('parts', region_layer_map={'cortex': CompositeSelector((('a', None), ('b', None)))},
                            extractor={'vision': extractor})
    session = stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=1)
    model.participate(session)
    assert len(session.emitted) == 1 and calls == [['a', 'b']]


@pytest.mark.parametrize('declared', [True, False])
def test_one_declaration_decides_both_the_parts_and_the_shared_call(declared):
    # The one reader: a declared extractor is split into parts and shares one call across regions;
    # an undeclared one does neither.
    calls = []
    extractor = type('Extractor', (), {'__call__': lambda self, stimuli, layers: _extractor(calls)(stimuli, layers),
                                       **({'independent_layers': True} if declared else {})})()
    model = BrainScoreModel('parts', region_layer_map={'cortex': CompositeSelector((('a', None), ('b', None))),
                                                       'V1': 'c'}, extractor={'vision': extractor})
    session = stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=1)
    model.participate(session)
    assert len(session.emitted) == (2 if declared else 1)
    calls.clear()
    model.participate(stimulus_session(STIMULI, ['neural:cortex', 'neural:V1']))
    assert len(calls) == (1 if declared else 2)


def test_gather_units_still_refuses_a_missing_layer_of_a_unit_subset():
    calls = []
    assembly = _extractor(calls)(STIMULI, ['a'])
    selector = CompositeSelector((('a', (0,)), ('b', (1,))))
    with pytest.raises(IndexError):
        selector.gather_units(assembly)
    assert selector.gather_units(assembly, layers=('a',)).sizes['neuroid'] == 1


def test_parts_of_different_dtypes_are_refused():
    calls = []
    def extract(stimuli, layers):
        out = _extractor(calls)(stimuli, layers)
        return out.astype('float32') if layers == ['b'] else out
    extract.independent_layers = True
    model = BrainScoreModel('parts', region_layer_map={'cortex': CompositeSelector((('a', None), ('b', None)))},
                            extractor={'vision': extract})
    with pytest.raises(ValueError, match='one dtype'):
        model.participate(stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=1))


# The part is the extractor's own array: no copy of the response between the extractor and the observer.

def test_a_part_reaches_the_observer_without_a_copy():
    returned, seen = [], []

    def extract(stimuli, layers):
        returned.append(_extractor([])(stimuli, layers))
        return returned[-1]
    extract.independent_layers = True
    model = BrainScoreModel('parts', region_layer_map={'cortex': CompositeSelector((('a', None), ('b', None)))},
                            extractor={'vision': extract})
    session = stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=1)
    session.source.history_limit = 0
    with session.observe(on_output=lambda event: seen.append(event.payload)):
        model.participate(session)
    assert [np.shares_memory(part.values, out.values) for part, out in zip(seen, returned)] == [True, True]


def test_gather_units_returns_one_part_itself_and_copies_the_whole_response():
    assembly = _extractor([])(STIMULI, ['a', 'b'])
    selector = CompositeSelector((('a', None), ('b', None)))
    assert selector.gather_units(assembly, layers=('a', 'b')) is assembly
    assert not np.shares_memory(selector.gather_units(assembly).values, assembly.values)
    subset = CompositeSelector((('a', (0, 2)), ('b', None))).gather_units(assembly)
    assert subset.sizes['neuroid'] == 2 + WIDTH['b'] and not np.shares_memory(subset.values, assembly.values)


# With no parts asked, the response of a composite region equals the release bit for bit, memory layout included:
# a mean over more than 8 time bins rounds by the layout.

def test_the_whole_response_of_a_composite_region_with_time_bins_keeps_the_release_layout():
    import xarray as xr
    rows, bins, width = 20, 32, 200
    stimuli = pd.DataFrame({'stimulus_id': [f's{i}' for i in range(rows)],
                            'image_path': [f'{i}.png' for i in range(rows)]})

    def extract(stimuli, layers):
        values = np.random.default_rng(0).standard_normal((len(stimuli), bins, width * len(layers)))
        return NeuroidAssembly(values.astype(np.float32), dims=['presentation', 'time_bin', 'neuroid'], coords={
            'stimulus_id': ('presentation', list(stimuli['stimulus_id'])),
            'image_path': ('presentation', list(stimuli['image_path'])),
            'time_bin_start': ('time_bin', np.arange(bins) * 10),
            'time_bin_end': ('time_bin', np.arange(bins) * 10 + 10),
            'layer': ('neuroid', [layer for layer in layers for _ in range(width)]),
            'neuroid_id': ('neuroid', [f'{layer}.{u}' for layer in layers for u in range(width)])})
    model = BrainScoreModel('parts', region_layer_map={'cortex': CompositeSelector((('a', None), ('b', None)))},
                            extractor={'vision': extract})
    response = neural_response(model, stimuli, ['neural:cortex'])
    whole = extract(stimuli, ['a', 'b'])
    release = xr.concat([whole.isel(neuroid=np.arange(whole.sizes['neuroid']))], dim='neuroid')   # the release steps
    assert response.values.strides == release.values.strides
    hexed = lambda assembly: [float(v).hex() for v in assembly.mean('time_bin').values.ravel()]
    assert hexed(response) == hexed(release)

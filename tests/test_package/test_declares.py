"""``brainscore.declares``: a registration that states the channels of its model. ``score()`` gives the N/A
answer of a refused pair before the factory runs, with the same attributes as after a load; ``load_model``
refuses a statement that differs from the loaded model."""
import re
from pathlib import Path

import pytest

import brainscore
from brainscore import BrainScoreModel, LoadError, declares, model_registry
from tests.test_package.test_legacy_facade_scoring import _Extractor, _UnmarkedBenchmark

KEY = 'declares-stand-in-model'
NA_ATTRIBUTES = ('status', 'reason', 'missing_channels', 'model_identifier', 'subject_source', 'benchmark_identifier')


def _model():
    return BrainScoreModel(KEY, region_layer_map={'V4': 'layer'}, extractor={'vision': _Extractor()},
                           visual_degrees=8)


@pytest.fixture
def factory():
    """A factory that counts its calls; ``KEY`` is free before and after each test."""
    def make():
        make.calls.append(1)
        return _model()
    make.calls = []
    model_registry.pop(KEY, None)
    yield make
    model_registry.pop(KEY, None)


def test_the_factory_works_as_before_and_states_the_two_sets():
    model = _model()
    stated = declares(_model, inputs=model.in_channels, outputs=model.out_channels)
    assert stated().identifier == KEY and stated.__qualname__ == _model.__qualname__
    assert stated.inputs == frozenset(model.in_channels) and stated.outputs == frozenset(model.out_channels)


@pytest.mark.parametrize('asked', [KEY, f'unified/{KEY}'])
def test_a_refused_pair_is_na_before_the_load_with_the_attributes_of_a_load(asked, factory):
    model_registry[KEY] = factory
    loaded = brainscore.score(asked, _UnmarkedBenchmark(), check_mem=False)
    assert factory.calls == [1] and loaded.attrs['status'] == 'N/A'
    del model_registry[KEY]
    model = _model()
    model_registry[KEY] = declares(factory, inputs=model.in_channels, outputs=model.out_channels)
    stated = brainscore.score(asked, _UnmarkedBenchmark(), check_mem=False)
    assert factory.calls == [1]                     # the factory did not run again
    assert {key: stated.attrs[key] for key in NA_ATTRIBUTES} == {key: loaded.attrs[key] for key in NA_ATTRIBUTES}


def test_a_pair_that_the_statement_accepts_loads_and_runs_as_now(factory):
    model = BrainScoreModel(KEY, region_layer_map={'IT': 'layer'}, extractor={'vision': _Extractor()},
                            visual_degrees=8)
    calls = []
    model_registry[KEY] = declares(lambda: calls.append(1) or model, inputs=model.in_channels,
                                   outputs=model.out_channels)
    result = brainscore.score(KEY, _UnmarkedBenchmark(), check_mem=False)
    assert calls == [1] and result.attrs.get('status') != 'N/A' and float(result) == 1.0


def test_load_model_refuses_a_statement_that_differs_from_the_loaded_model(factory):
    model_registry[KEY] = declares(factory, inputs=_model().in_channels, outputs={'neural:IT'})
    with pytest.raises(LoadError, match=r"outputs: stated \['neural:IT'\], loaded \['neural:V4'\]"):
        brainscore.load_model(KEY)


@pytest.mark.parametrize('folder, key, layers', [
    ('vjepa_v1', 'vjepa1-vitl', 'REGION_LAYER_MAP'),
    ('vjepa', 'vjepa2-vitl', 'region_layers'),
    ('vjepa2_vitl_16f', 'vjepa2-vitl-16f', 'region_layers')])
def test_the_statement_of_each_declared_model_is_the_channels_of_its_model(folder, key, layers):
    """The proof without a download: the model built as ``get_model`` builds it, with a stand-in extractor."""
    import importlib
    module = importlib.import_module(f'brainscore.models.{folder}.model')
    region_layer_map = getattr(module, layers)
    region_layer_map = region_layer_map() if callable(region_layer_map) else region_layer_map
    model = BrainScoreModel(identifier=key, model=None, region_layer_map=region_layer_map,
                            extractor={'video': _Extractor()})
    stated = model_registry[key]
    assert stated.inputs == frozenset(model.in_channels) and stated.outputs == frozenset(model.out_channels)
    # the identifier of the loaded model is the registration identifier: get_model gets it and passes it on
    source = Path(module.__file__)
    assert f"get_model('{key}')" in (source.parent / '__init__.py').read_text()
    text = source.read_text()
    assert f"assert identifier == '{key}'" in text
    assert re.search(r'return BrainScoreModel\(\s*identifier=identifier,', text)


def test_a_refusal_that_the_loaded_model_can_explain_waits_for_the_load(factory):
    """A readout derives ``behavior:choice``; only the loaded model gives the line to write, so the statement gives no
    early answer and the answer is the one after the load."""
    from tests.test_package.test_score_not_applicable import _ChoiceBenchmark, _CountingExtractor

    def make():
        factory.calls.append(1)
        return BrainScoreModel(KEY, extractor={'text': _CountingExtractor()}, region_layer_map={},
                               behavioral_readout_layer='late')
    model = make()
    model_registry[KEY] = declares(make, inputs=model.in_channels, outputs=model.out_channels)
    result = brainscore.score(KEY, _ChoiceBenchmark(), check_mem=False)
    assert factory.calls == [1, 1] and result.attrs['status'] == 'N/A'
    assert "state it: behavior_map={'behavior:choice': ('readout', 'argmax')}" in result.attrs['reason']


def test_a_missing_input_is_still_answered_before_the_load(factory):
    from tests.test_package.test_score_not_applicable import _ChoiceBenchmark
    model_registry[KEY] = declares(factory, inputs={'vision:image'}, outputs={'behavior:choice'})
    result = brainscore.score(KEY, _ChoiceBenchmark(), check_mem=False)
    assert factory.calls == [] and result.attrs['status'] == 'N/A' and result.attrs['missing_channels'] == ['text']


def test_a_declared_model_with_another_identifier_is_refused_and_a_plain_one_is_not(factory):
    """An alias of a declared factory: the early N/A would name the alias and the late one the model, so the load
    refuses it. A plain registration under another identifier keeps loading."""
    model = _model()
    model_registry['declares-alias'] = declares(_model, inputs=model.in_channels, outputs=model.out_channels)
    try:
        with pytest.raises(LoadError, match="'declares-alias' uses declares.*has the identifier '" + KEY):
            brainscore.load_model('declares-alias')
    finally:
        del model_registry['declares-alias']
    model_registry['plain-alias'] = _model
    try:
        assert brainscore.load_model('plain-alias').identifier == KEY
    finally:
        del model_registry['plain-alias']

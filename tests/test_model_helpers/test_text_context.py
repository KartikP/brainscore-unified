"""The context of a text stimulus: one passage gives its sentences one context, the native and the legacy
language wrappers agree on the values and the metadata, and the legacy digest keeps the passage. Tiny CPU
models; no weights."""
import numpy as np
import pytest

from brainscore_core.streaming_helpers import neural_response
from tests.text_pair_stand_ins import _stimuli
from tests.text_pair_stand_ins import language_pair  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize('groups', [None, ['p', 'p', 'p', 'p'], ['a', 'b', 'a', 'b']])
def test_text_context_and_metadata_match_across_wrappers(language_pair, groups):
    from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding
    native, adapter = language_pair
    stimuli = _stimuli()
    if groups is not None:
        stimuli['context_id'] = groups
    expected, actual = (neural_response(model, stimuli, ['neural:language_system'])
                        for model in (native, adapter))
    np.testing.assert_allclose(actual.values, expected.values, atol=1e-6)
    for column in stimuli.columns:
        assert list(actual[column].values) == list(stimuli[column])
    aligner = LeBel2023Encoding.__new__(LeBel2023Encoding)
    np.testing.assert_allclose(aligner._align_features(actual, expected.isel(presentation=[3, 1])),
                               expected.values[[3, 1]], atol=1e-6)


def test_explicit_passage_changes_context_and_legacy_digest_is_preserved(language_pair):
    native, adapter = language_pair
    stimuli = _stimuli().iloc[:2].copy()
    independent = neural_response(native, stimuli, ['neural:language_system'])
    stimuli['context_id'] = 'passage'
    passage = neural_response(native, stimuli, ['neural:language_system'])
    assert not np.allclose(passage.values[1], independent.values[1])
    adapter.start_recording('language_system')
    np.testing.assert_allclose(adapter.digest_text(list(stimuli.sentence))['neural'].values,
                               passage.values, atol=1e-6)
    from brainscore_core.legacy_facade import LegacyBenchmarkFacade
    facade = LegacyBenchmarkFacade(native)   # what score() gives a legacy benchmark
    facade.start_neural_recording('language_system')
    np.testing.assert_allclose(facade.digest_text(list(stimuli.sentence))['neural'].values,
                               passage.values, atol=1e-6)


def test_context_expansion_preserves_stimulus_identifier(monkeypatch):
    from brainscore.model_helpers.text_wrapper import TextWrapper
    wrapper = TextWrapper.__new__(TextWrapper)
    wrapper._layer_aggregation = 'last'
    wrapper._provenance = None
    seen = []
    monkeypatch.setattr(wrapper, '_cached',
                        lambda texts, layers, identifier: seen.append((texts, identifier)))
    monkeypatch.setattr(wrapper, '_columns', lambda output, stimuli: output)
    stimuli = _stimuli()
    wrapper(stimuli, ['L'])
    stimuli['context_id'] = 'passage'
    wrapper(stimuli, ['L'])
    stimuli['context_id'] = ['a', 'a', 'b', 'b']
    wrapper(stimuli, ['L'])
    assert len({identifier for _, identifier in seen}) == 1
    assert len({tuple(texts) for texts, _ in seen}) == 3
    assert seen[0][0][1] == 'the dog'
    assert seen[1][0][1] == 'the cat the dog'
    wrapper._layer_aggregation = 'sequence'
    with pytest.raises(ValueError, match='sequence'):
        wrapper(stimuli, ['L'])

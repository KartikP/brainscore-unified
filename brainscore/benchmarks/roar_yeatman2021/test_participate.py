"""ROAR lexical decision, in its two variants (ADR-0088), declares what it sends and asks for,
and reads a participate-only subject through a session. Synthetic words; no ROAR data."""
import numpy as np
import pytest

import brainscore
from brainscore.benchmarks.roar_yeatman2021.benchmark import Yeatman2021LexicalDecision
from brainscore_core.compatibility import CompatibilityError, check_channel_compatibility
from tests.benchmark_declarations import assert_declares, assert_preflight
from brainscore.benchmarks.roar_yeatman2021.test import synthetic_roar  # noqa: F401  (fixture)


def _answer(word='text'):
    return Yeatman2021LexicalDecision(channels=(word,), identifier='Yeatman2021-test')


def _readout(word='text', region='language_system'):
    return Yeatman2021LexicalDecision(channels=(word,), region=region, identifier='Yeatman2021-test')


@pytest.mark.parametrize('word', ['vision:image', 'text'])
def test_the_answer_variant_declares_the_word_and_the_question_in_and_the_choice_out(synthetic_roar, word):
    benchmark = _answer(word)
    assert_declares(benchmark, {word, 'instruction'}, {'behavior:choice'})
    assert benchmark.required_traits == {'choice:any_labels'}
    assert_preflight(benchmark)


@pytest.mark.parametrize('word, region', [('vision:image', 'IT'), ('text', 'language_system')])
def test_the_readout_variant_declares_the_word_in_and_the_region_out(synthetic_roar, word, region):
    benchmark = _readout(word, region)
    assert_declares(benchmark, {word}, {f'neural:{region}'})
    assert not benchmark.required_traits
    assert_preflight(benchmark)


def test_the_answer_variant_gives_no_fitting_stimuli(synthetic_roar):
    task = _answer().task
    assert task.fitting_stimuli is None and task.instruction


def test_the_registered_variants_read_the_regions_of_the_record():
    loaders = brainscore.benchmark_registry
    assert loaders['Yeatman2021-lexical_decision_readout-image'].keywords['region'] == 'IT'
    assert loaders['Yeatman2021-lexical_decision_readout-text'].keywords['region'] == 'language_system'
    assert 'region' not in loaders['Yeatman2021-lexical_decision_answer-image'].keywords
    assert 'Yeatman2021-lexical_decision-image' not in loaders     # the old names are removed


def _noisy_model(calls=None, statement=True, time_bins=0, answered=None, plain=lambda n: False):
    """A subject whose layer carries the label only weakly, so its accuracy is neither 0 nor 1
    (deterministic: seeded by each word's number). The layer is its language_system region and
    its readout layer."""
    from brainscore import BrainScoreModel
    from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
    calls = [] if calls is None else calls

    def extract(stimuli, layers, **kwargs):
        calls.append(len(stimuli))
        if answered is not None:                 # the rows the subject answers, in this order
            stimuli = stimuli.iloc[answered(len(stimuli))]
        ids = list(stimuli['stimulus_id'])
        rows = []
        for word in stimuli['sentence']:
            kind, number = word.split('-')
            rng = np.random.default_rng(int(number))
            rows.append(rng.normal(size=4) + (0.6 if kind == 'real' else -0.6))
        values, dims = np.array(rows), ['presentation', 'neuroid']
        coords = {'stimulus_id': ('presentation', ids), 'sentence': ('presentation', list(stimuli['sentence'])),
                  'neuroid_id': ('neuroid', [f'n{i}' for i in range(4)]), 'layer': ('neuroid', [layers[0]] * 4)}
        if plain(len(ids)):                      # stimulus_id alone: the plain presentation index
            del coords['sentence']
        if time_bins:
            values, dims = np.repeat(values[:, :, None], time_bins, axis=2), dims + ['time_bin']
            coords.update({'time_bin_start': ('time_bin', [10 * b for b in range(time_bins)]),
                           'time_bin_end': ('time_bin', [10 * b + 10 for b in range(time_bins)])})
        return NeuroidAssembly(values, dims=dims, coords=coords)
    return BrainScoreModel('noisy', extractor={'text': extract}, in_channels={'text'},
                           region_layer_map={'language_system': 'late'}, behavioral_readout_layer='late',
                           **({'behavior_map': {'behavior:choice': ('readout', 'argmax')}} if statement else {}))


def test_the_readout_variant_scores_what_the_model_readout_scored(synthetic_roar):
    """The benchmark fits the readout on the region that is the model's readout layer: the
    accuracy equals the argmax of the model readout's own probabilities on the same task."""
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice
    from brainscore_core.streaming_helpers import stimulus_session
    benchmark = _readout()
    score = benchmark(_noisy_model())
    new = float(score.attrs['raw'])
    task = TaskContext(response=Choice(['real', 'pseudo']), fitting_stimuli=benchmark._train_stimuli,
                       instruction='Is this a real word or a pseudo word?')
    session = stimulus_session(benchmark.stimulus_set, ['behavior:probabilities'], task)
    _noisy_model().participate(session)
    rows = session.collect('behavior:probabilities')
    labels = list(rows['choice'].values)
    truth = dict(zip(benchmark.stimulus_set['stimulus_id'], benchmark.stimulus_set['image_label']))
    old = float(np.mean([labels[i] == truth[sid] for sid, i in
                         zip(rows['stimulus_id'].values, np.asarray(rows.values).argmax(axis=1))]))
    assert 0.5 < new < 1.0
    assert new == old
    assert score.attrs['region'] == 'language_system'


def test_the_readout_variant_reads_the_choice_by_core_argmax(synthetic_roar, monkeypatch):
    """A valid row keeps its choice (a tie goes to the first label, as numpy's argmax gives);
    an invalid row is no choice and counts as wrong."""
    from brainscore.metrics.readout import ProbabilitiesClassifier
    benchmark, seen = _readout(), {}
    predict = ProbabilitiesClassifier.predict_proba

    def edited(self, features):
        rows = predict(self, features).copy()
        rows.values[0] = np.nan                    # invalid: no choice
        rows.values[1] = 0.5                       # a tie: the first label
        seen['rows'] = rows
        return rows
    monkeypatch.setattr(ProbabilitiesClassifier, 'predict_proba', edited)
    raw = benchmark(_noisy_model()).attrs['raw']
    rows = seen['rows']
    labels = list(rows['choice'].values)
    truth = dict(zip(benchmark.stimulus_set['stimulus_id'], benchmark.stimulus_set['image_label']))
    chosen = [None] + [labels[i] for i in rows.values[1:].argmax(axis=1)]
    assert chosen[1] == labels[0]
    assert raw == np.mean([c == truth[sid] for c, sid in zip(chosen, rows['stimulus_id'].values)])


def test_the_readout_variant_records_the_fitting_words_and_the_test_words_in_two_calls(synthetic_roar):
    calls = []
    _readout()(_noisy_model(calls, statement=False))
    assert calls == [400, 100]


def test_the_readout_variant_reads_a_subject_with_no_choice(synthetic_roar):
    """No answering part and no choice statement: the region alone is enough."""
    model = _noisy_model(statement=False)
    assert 'behavior:choice' not in model.out_channels
    assert 0.5 < float(brainscore.score(model, _readout(), check_mem=False).attrs['raw']) < 1.0


@pytest.mark.parametrize('answered', [
    lambda n: slice(1, None) if n == 400 else slice(None),        # a fitting word is missing
    lambda n: slice(None, -10) if n == 100 else slice(None),      # ten test words are missing
    lambda n: [0, *range(n)] if n == 100 else slice(None)])       # a test word is answered twice
def test_the_readout_variant_refuses_a_subject_that_does_not_answer_each_word_exactly_once(synthetic_roar, answered):
    """A missing word (of the fitting words or the test words) or a word answered twice would score
    another set of words."""
    with pytest.raises(ValueError, match='exactly once'):
        _readout()(_noisy_model(answered=answered))


def test_the_readout_variant_accepts_the_words_in_any_order(synthetic_roar):
    assert _readout()(_noisy_model(answered=lambda n: slice(None, None, -1))).attrs['raw'] == _readout()(_noisy_model()).attrs['raw']


@pytest.mark.parametrize('n', [400, 100])
@pytest.mark.parametrize('order', [slice(None), slice(None, None, -1)])
def test_the_readout_variant_reads_the_ids_of_a_response_with_stimulus_id_as_its_only_coordinate(
        synthetic_roar, n, order):
    """The fitting response or the test response in this form, in either order, gives the normal raw value."""
    model = _noisy_model(answered=lambda count: order, plain=lambda count: count == n)
    assert _readout()(model).attrs['raw'] == _readout()(_noisy_model()).attrs['raw']


def test_the_readout_variant_refuses_a_recording_with_two_time_bins(synthetic_roar):
    from brainscore_core.compatibility import ExecutionNotFeasibleError
    with pytest.raises(ExecutionNotFeasibleError, match='time axis'):
        _readout()(_noisy_model(time_bins=2))


def test_the_readout_variant_reads_one_time_bin_as_no_time_axis(synthetic_roar):
    """One time bin (as legacy/CORnet-S gives on a static image) holds the same values as no
    time axis: the score is the same."""
    assert _readout()(_noisy_model(time_bins=1)).attrs['raw'] == _readout()(_noisy_model()).attrs['raw']


def test_a_subject_without_the_region_is_not_applicable_on_the_readout_variant_before_any_call(synthetic_roar):
    calls = []
    model = _noisy_model(calls)
    score = brainscore.score(model, _readout(region='IT'), check_mem=False)
    assert score.attrs['status'] == 'N/A' and 'neural:IT' in score.attrs['reason']
    assert calls == []


def test_a_stated_readout_choice_is_not_applicable_on_the_answer_variant_before_any_call(synthetic_roar):
    """A readout owner gives no choice trait: it needs fitting stimuli (rule 5.10)."""
    calls = []
    score = brainscore.score(_noisy_model(calls), _answer(), check_mem=False)
    assert score.attrs['status'] == 'N/A' and 'choice:any_labels' in score.attrs['reason']
    assert calls == []


def test_a_readout_without_its_choice_statement_is_not_applicable_on_the_answer_variant(synthetic_roar):
    with pytest.raises(CompatibilityError, match='behavior:choice'):
        check_channel_compatibility(_noisy_model(statement=False), _answer())


def test_a_classifier_is_not_applicable_on_the_answer_variant_and_takes_part_in_the_readout_variant(synthetic_roar):
    """An ImageNet classifier declares choice:imagenet_labels only (ADR-0088 decision 5); the
    readout variant reads its region like any other subject's."""
    from brainscore import BrainScoreModel
    calls = []
    noisy = _noisy_model(calls)
    model = BrainScoreModel('classifier', extractor=noisy.extractor, in_channels={'text'},
                            region_layer_map={'language_system': 'late'}, behavioral_readout_layer='late',
                            answer=lambda stimulus_row, instruction, label_set: calls.append('answer') or 'n01440764',
                            behavior_map={'behavior:choice': 'classifier'})
    assert model.traits & {'choice:any_labels', 'choice:imagenet_labels'} == {'choice:imagenet_labels'}
    score = brainscore.score(model, _answer(), check_mem=False)
    assert score.attrs['status'] == 'N/A' and 'choice:any_labels' in score.attrs['reason']
    assert calls == []
    assert 0.5 < float(brainscore.score(model, _readout(), check_mem=False).attrs['raw']) < 1.0

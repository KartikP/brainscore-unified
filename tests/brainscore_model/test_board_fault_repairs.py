"""The shared score path refuses a value that is not a number, and a refusal before any input is N/A.

A value that is not a number from a subject whose every answer is the same uniform answer is a
stated invalid result: the metric compares terms with no variance."""
import numpy as np
import pytest

from brainscore import BrainScoreModel, load_model, score
from brainscore_core.legacy_facade import mark_legacy_benchmark
from brainscore_core.metrics import Score


def _stimuli(column, values):
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': [f's{i}' for i in range(len(values))], column: values}))
    stimuli.identifier = f'board-fault-{column}'
    return stimuli


class _OldBenchmark:
    """An old benchmark (it states no channels): it calls the legacy methods through the facade."""
    identifier = 'old-benchmark'
    version = 1

    def __init__(self, run, parent, stimuli):
        self._run, self.parent, self.stimulus_set = run, parent, stimuli

    def __call__(self, candidate):
        return self._run(candidate)


SENTENCES = _stimuli('sentence', ['the cat sat', 'a dog ran'])
LABELLED = SENTENCES.copy()
LABELLED['image_label'] = ['cat', 'dog']
LABELLED.identifier = 'board-fault-labelled'


def _likelihood_subject():
    """A subject whose probabilities change with the stimulus (method 'likelihood')."""
    return BrainScoreModel(
        'board-fault-likelihood', in_channels={'text'},
        likelihood=lambda prompt, candidates: {c: float(len(str(prompt)) * i) for i, c in enumerate(candidates)},
        behavior_map={'behavior:choice': ('likelihood', 'softmax_argmax'),
                      'behavior:probabilities': ('likelihood', 'softmax')})


def _old(run, parent='behavior_language'):
    return mark_legacy_benchmark(_OldBenchmark(run, parent, SENTENCES))


def _choice_task_with_nan_value(candidate):
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice
    candidate.start_task(TaskContext(response=Choice(['a', 'b'])))
    candidate.look_at(SENTENCES)
    return Score(np.nan)        # as i2n gives for constant chance answers


def test_a_value_that_is_not_a_number_is_an_error_of_the_run_also_on_an_old_benchmark():
    benchmark = _old(_choice_task_with_nan_value)
    with pytest.raises(ValueError, match='a value that is not a number is never a score'):
        score(_likelihood_subject(), benchmark, check_mem=False)


def _probabilities_task(value):
    """An old probabilities benchmark: start_task('probabilities', fitting stimuli), look_at."""
    def run(candidate):
        candidate.start_task('probabilities', LABELLED)
        answer = candidate.look_at(LABELLED)
        assert answer.shape == (2, 2)
        return Score(value)
    return _old(run)


def test_uniform_answers_with_a_value_that_is_not_a_number_are_a_stated_invalid_result():
    result = score(load_model('chance-baseline'), _probabilities_task(np.nan), check_mem=False)
    assert np.isnan(float(result))
    assert result.attrs['result_validity'] == 'invalid'
    assert 'same uniform answer for every stimulus' in result.attrs['result_validity_reason']


def test_answers_that_vary_with_a_value_that_is_not_a_number_stay_an_error_of_the_run():
    with pytest.raises(ValueError, match='a value that is not a number is never a score'):
        score(_likelihood_subject(), _probabilities_task(np.nan), check_mem=False)


def test_uniform_answers_with_a_finite_value_are_not_marked_invalid():
    result = score(load_model('chance-baseline'), _probabilities_task(0.25), check_mem=False)
    assert float(result) == 0.25 and 'result_validity' not in result.attrs


def test_a_value_that_is_not_a_number_stays_when_the_score_states_an_invalid_result():
    def invalid(candidate):
        result = _choice_task_with_nan_value(candidate)
        result.attrs.update(result_validity='invalid', result_validity_reason='no trial was valid')
        return result
    benchmark = _old(invalid)
    result = score(load_model('chance-baseline'), benchmark, check_mem=False)
    assert np.isnan(float(result)) and result.attrs['result_validity'] == 'invalid'


def test_chance_baseline_on_an_old_neural_language_benchmark_is_na_before_any_input():
    def neural(candidate):
        candidate.start_neural_recording('language_system', 'fMRI')
        candidate.digest_text(['the cat sat'])
        raise AssertionError('the subject answered')
    result = score(load_model('chance-baseline'), _old(neural, 'neural_language'), check_mem=False)
    assert result.attrs['status'] == 'N/A' and 'neural:language_system' in result.attrs['reason']

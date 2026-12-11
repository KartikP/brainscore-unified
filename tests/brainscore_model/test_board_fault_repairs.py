"""A refusal before any input of an old benchmark reached the subject is N/A."""
from brainscore import load_model, score
from brainscore_core.legacy_facade import mark_legacy_benchmark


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


def _old(run, parent='behavior_language'):
    return mark_legacy_benchmark(_OldBenchmark(run, parent, SENTENCES))


def test_chance_baseline_on_an_old_neural_language_benchmark_is_na_before_any_input():
    def neural(candidate):
        candidate.start_neural_recording('language_system', 'fMRI')
        candidate.digest_text(['the cat sat'])
        raise AssertionError('the subject answered')
    result = score(load_model('chance-baseline'), _old(neural, 'neural_language'), check_mem=False)
    assert result.attrs['status'] == 'N/A' and 'neural:language_system' in result.attrs['reason']

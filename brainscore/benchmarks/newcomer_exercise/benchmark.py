"""Exercise benchmarks on made-up data (not a scientific result).

`newcomer-neural` predicts a made-up IT recording from a subject's IT layer;
`newcomer-choice` asks for the 'bright' or 'dark' choice and compares it with the made-up
participants' most frequent choice; the `-probabilities` variant asks for probabilities.
"""
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice
from brainscore_core.streaming_helpers import neural_response, stimulus_session

from brainscore import benchmark_registry, load_dataset, load_metric, load_stimulus_set
from brainscore.benchmarks import benchmark_score, not_estimated


class NewcomerNeural(BenchmarkBase):
    requested_output_channels = frozenset({'neural:IT'})
    trial_memory = 'none'

    def __init__(self):
        super().__init__(identifier='newcomer-neural', ceiling=not_estimated(), version=1,
                         parent='neural', bibtex='')
        self._assembly = load_dataset('newcomer-recording')
        self.stimulus_set = load_stimulus_set('newcomer-stimuli')
        self._metric = load_metric('linear_predictivity',
                                   crossvalidation_kwargs=dict(splits=10, train_size=0.5))

    def __call__(self, subject):
        predictions = neural_response(subject=subject, stimuli=self.stimulus_set,
                                      outputs=['neural:IT'], time_bins=[(70, 170)])
        raw = self._metric(predictions, self._assembly)
        return benchmark_score(self, raw=raw, metric='linear_predictivity')


class NewcomerChoice(BenchmarkBase):
    trial_memory = 'none'

    def __init__(self, identifier='newcomer-choice', output='behavior:choice'):
        self.requested_output_channels = frozenset({output})
        self._output = output
        super().__init__(identifier=identifier, ceiling=not_estimated(), version=1,
                         parent='behavioral', bibtex='')
        self.stimulus_set = load_stimulus_set('newcomer-stimuli')
        self.task = TaskContext(instruction='Is the picture bright or dark?',
                                response=Choice(['bright', 'dark']),
                                fitting_stimuli=load_stimulus_set('newcomer-fit-stimuli'))
        self._people = load_dataset('newcomer-choices')
        self._metric = load_metric('majority-agreement')

    def __call__(self, subject):
        session = stimulus_session(self.stimulus_set, [self._output], self.task)
        subject.participate(session)
        answer = session.collect(self._output)
        raw = self._metric(answer, self._people)
        return benchmark_score(self, raw=raw, metric='majority-agreement', answers=answer,
                               answer_policy='invalid: wrong, counted; missing: wrong, counted')


benchmark_registry['newcomer-neural'] = NewcomerNeural
benchmark_registry['newcomer-choice'] = NewcomerChoice
benchmark_registry['newcomer-choice-probabilities'] = lambda: NewcomerChoice(
    identifier='newcomer-choice-probabilities', output='behavior:probabilities')

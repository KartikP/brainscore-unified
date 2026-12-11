import numpy as np
import pandas as pd
import pytest

from brainscore_core.streaming_helpers import neural_response, stimulus_session
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


def _words(texts, times, stories):
    stimuli = StimulusSet(pd.DataFrame({
        'stimulus_id': [f'w{i}' for i in range(len(texts))], 'sentence': texts,
        'word_time_sec': times, 'story_id': stories}))
    stimuli.identifier = 'word-rate-test'
    return stimuli


def _model():
    from brainscore import load_model
    return load_model('word-rate')


def test_answers_one_unit_for_every_word_through_participate():
    response = neural_response(_model(), _words(['a', 'b', 'c'], [0.1, 0.4, 0.9], ['s'] * 3),
                               ['neural:language_system'])
    assert list(response['stimulus_id'].values) == ['w0', 'w1', 'w2']
    assert response.values.shape == (3, 1) and (response.values == 1).all()


def test_the_response_does_not_change_when_the_words_change_and_their_times_stay():
    times, stories = [0.1, 0.4, 0.9, 1.3], ['s'] * 4
    first = neural_response(_model(), _words(['the', 'cat', 'sat', 'down'], times, stories),
                            ['neural:language_system'])
    second = neural_response(_model(), _words(['a', 'very', 'different', 'story'], times, stories),
                             ['neural:language_system'])
    assert first.values.tobytes() == second.values.tobytes()
    assert list(first['stimulus_id'].values) == list(second['stimulus_id'].values)


def test_a_request_for_another_region_is_refused_before_the_inputs_are_read():
    from brainscore_core.compatibility import ExecutionNotFeasibleError
    session = stimulus_session(_words(['a'], [0.1], ['s']), ['neural:IT'])
    with pytest.raises(ExecutionNotFeasibleError):
        _model().participate(session)


def _story_benchmark(texts, seed=0):
    """LeBel2023 word level on six synthetic stories whose BOLD follows the word rate two scans later."""
    from brainscore.benchmarks.lebel2023.benchmark import LeBel2023EncodingWordLevel
    from brainscore.temporal import lanczos_downsample
    rng = np.random.default_rng(seed)
    times, stories, tr_times, bold, bold_story = [], [], {}, [], []
    for story in range(6):
        onsets = np.sort(rng.uniform(0, 80, size=rng.integers(80, 240)))
        grid = np.arange(2.0, 82.0, 2.0)
        rate = lanczos_downsample(np.ones((len(onsets), 1)), onsets, grid)[:, 0]
        bold.append(np.roll(rate, 2)[:, None] * [1.0, 0.5, -1.0] + rng.normal(scale=0.3, size=(len(grid), 3)))
        times += list(onsets)
        stories += [f's{story}'] * len(onsets)
        tr_times[f's{story}'] = grid
        bold_story += [f's{story}'] * len(grid)
    words = _words(texts(len(times)), times, stories)

    class _Assembly:
        values = np.concatenate(bold)

        def __getitem__(self, key):
            assert key == 'story_id'
            return type('C', (), {'values': np.array(bold_story)})()

    benchmark = LeBel2023EncodingWordLevel(identifier='word-rate-synthetic', alpha_grid=(1e-2, 1.0, 1e2))
    benchmark._word_cached = (words, _Assembly(), tr_times)
    return benchmark


def test_on_the_word_level_story_benchmark_the_response_becomes_the_word_rate():
    """The benchmark's own resampling turns one unit per word into the rate; other words give the same score."""
    from brainscore import load_model
    some_words = _story_benchmark(lambda n: [f'word{i}' for i in range(n)])(load_model('word-rate'))
    other_words = _story_benchmark(lambda n: ['other'] * n)(load_model('word-rate'))
    assert float(some_words) > 0.5
    assert float(some_words) == float(other_words)


def test_on_the_context_window_form_the_constant_response_is_an_error_not_a_number():
    """One row per scan: the response is the same for every row, so the run fails; no NaN score."""
    import brainscore
    from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding
    from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
    rng = np.random.default_rng(0)
    stories = np.repeat([f's{i}' for i in range(6)], 30)
    ids = [f'tr{i}' for i in range(len(stories))]
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': ids, 'sentence': [f'window {i}' for i in ids],
                                        'story_id': stories}))
    stimuli.identifier = 'word-rate-context-window-test'
    assembly = NeuroidAssembly(rng.normal(size=(len(ids), 3)), dims=['presentation', 'neuroid'],
                               coords={'stimulus_id': ('presentation', ids), 'story_id': ('presentation', stories),
                                       'neuroid_id': ('neuroid', ['v0', 'v1', 'v2'])})
    benchmark = LeBel2023Encoding(identifier='word-rate-context-window-synthetic', alpha_grid=(1.0,))
    benchmark._cached = (stimuli, assembly)
    with pytest.raises(ValueError, match='no target of 3 has a finite held-out correlation'):
        brainscore.score(_model(), benchmark, check_mem=False)

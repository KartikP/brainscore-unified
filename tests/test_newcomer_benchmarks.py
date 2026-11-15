import os
import tempfile

os.environ.setdefault("RESULTCACHING_DISABLE", "1")
os.environ.setdefault("BRAINSCORE_HOME", tempfile.mkdtemp(prefix="newcomer-home-"))

import math

import brainscore
import brainscore.data.newcomer_exercise  # noqa: F401
import brainscore.metrics.newcomer_majority  # noqa: F401
import brainscore.benchmarks.newcomer_exercise  # noqa: F401
import brainscore.models.newcomer_cnn  # noqa: F401


def _score(model, benchmark):
    return brainscore.score(model_identifier=model, benchmark_identifier=benchmark, check_mem=False)


def test_neural_benchmark_scores_above_zero_and_says_no_ceiling():
    score = _score('newcomer-cnn', 'newcomer-neural')
    assert float(score) > 0.5 and score.attrs['normalized'] is False


def test_choice_benchmark_and_its_probability_variant():
    choice = _score('newcomer-cnn', 'newcomer-choice')
    probabilities = _score('newcomer-cnn', 'newcomer-choice-probabilities')
    chance = _score('chance-baseline', 'newcomer-choice')
    assert 0.0 <= float(chance) < float(choice) <= 1.0
    assert 0.0 < float(probabilities) <= 1.0 and choice.attrs['n_valid'] == 12


def test_a_pair_that_does_not_fit_is_not_applicable_before_any_compute():
    for benchmark in ('newcomer-neural', 'newcomer-choice-probabilities'):
        score = _score('chance-baseline', benchmark)
        assert score.attrs['status'] == 'N/A' and math.isnan(float(score))

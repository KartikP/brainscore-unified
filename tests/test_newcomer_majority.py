import os
import tempfile

os.environ.setdefault("RESULTCACHING_DISABLE", "1")
os.environ.setdefault("BRAINSCORE_HOME", tempfile.mkdtemp(prefix="newcomer-home-"))

import numpy as np
import pytest

import brainscore
import brainscore.metrics.newcomer_majority  # noqa: F401
from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly


def _model(values, states):
    return BehavioralAssembly(
        np.array(values, dtype=float), dims=['presentation', 'choice'],
        coords={'stimulus_id': ('presentation', ['a', 'b']),
                'response_state': ('presentation', states), 'choice': ['x', 'y']})


PEOPLE = BehavioralAssembly(['x', 'x', 'y', 'y', 'y', 'x'], dims=['presentation'],
                            coords={'stimulus_id': ('presentation', ['a', 'a', 'a', 'b', 'b', 'b']),
                                    'participant': ('presentation', ['p', 'q', 'r'] * 2)})
# majority: a -> x, b -> y


def test_agreement_and_the_policy_for_an_invalid_trial():
    metric = brainscore.load_metric('majority-agreement')
    assert float(metric(_model([[1, 0], [0, 1]], ['valid', 'valid']), PEOPLE)) == 1.0
    assert float(metric(_model([[0, 1], [0, 1]], ['valid', 'valid']), PEOPLE)) == 0.5
    score = metric(_model([[1, 0], [np.nan, np.nan]], ['valid', 'invalid']), PEOPLE)
    assert float(score) == 0.5 and score.attrs['n_valid'] == 1 and score.attrs['n_trials'] == 2


def test_probabilities_give_partial_credit():
    metric = brainscore.load_metric('majority-agreement')
    assert float(metric(_model([[0.75, 0.25], [0.25, 0.75]], ['valid', 'valid']), PEOPLE)) == 0.75


def test_unknown_trial_is_an_error():
    metric = brainscore.load_metric('majority-agreement')
    bad = BehavioralAssembly(['x'], dims=['presentation'],
                             coords={'stimulus_id': ('presentation', ['zzz']), 'participant': ('presentation', ['p'])})
    with pytest.raises(ValueError, match='no participant answers'):
        metric(_model([[1, 0], [0, 1]], ['valid', 'valid']), bad)

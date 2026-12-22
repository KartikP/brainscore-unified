"""A metric of brainscore_vision that stops on its data says why and what to change, and gives the same number."""
import copy
import pickle

import numpy as np
import pytest

import brainscore
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly

pytestmark = pytest.mark.unit


def _assembly(stimuli, units, seed=0, ids=None, category=True):
    ids = ids or [f's{index}' for index in range(stimuli)]
    coords = {'stimulus_id': ('presentation', ids),
              'neuroid_id': ('neuroid', list(range(units))), 'region': ('neuroid', ['IT'] * units)}
    if category:
        coords['object_name'] = ('presentation', [f'o{index % 4}' for index in range(stimuli)])
    return NeuroidAssembly(np.random.RandomState(seed).rand(stimuli, units), coords=coords,
                           dims=['presentation', 'neuroid'])


@pytest.mark.parametrize('identifier, model, data, error, words', [
    ('linear_predictivity', _assembly(12, 40), _assembly(12, 5, 1), ValueError,
     ["each test set holds 2 stimuli", "4 values of the stratification coordinate ('object_name')",
      "load_metric('linear_predictivity', crossvalidation_kwargs=dict(splits=10, train_size=0.5))",
      'crossvalidation_kwargs=dict(stratification_coord=None)']),
    ('pls', _assembly(60, 16), _assembly(60, 5, 1), ValueError,
     ['fits 25 PLS components, and the data allows at most 16', "load_metric('linear_predictivity')"]),
    ('pls', _assembly(60, 40, category=False), _assembly(60, 5, 1, category=False), KeyError,
     ["reads the presentation coordinate 'stimulus_id', and the first assembly has no coordinate of that name",
      'at least two coordinates', 'split_coord']),
    ('pls', _assembly(30, 40), _assembly(60, 5, 1, ids=[f's{index % 30}' for index in range(60)]), AssertionError,
     ['The second one has more than one row for a stimulus_id (30 and 60 rows, 30 stimuli)', 'repetition',
      "multi_groupby(['stimulus_id', 'object_name']).mean(dim='presentation')"]),
    ('pls', _assembly(60, 40), _assembly(60, 5, 1, ids=[f't{index}' for index in range(60)]), AssertionError,
     ["only in the first ['s0', 's1', 's10'], only in the second ['t0', 't1', 't10']"]),
], ids=['few stimuli', 'few units', 'one coordinate', 'repetitions', 'other stimuli'])
def test_a_known_failure_names_the_cause_and_the_argument(identifier, model, data, error, words):
    with pytest.raises(error) as stopped:
        brainscore.load_metric(identifier)(model, data)
    message = str(stopped.value)
    assert f"the metric '{identifier}'" in message and 'See docs/guides/' in message
    assert [word for word in words if word not in message] == [], message
    assert type(stopped.value.__cause__) is error


def test_another_error_passes_through_unchanged():
    with pytest.raises(Exception) as stopped:
        brainscore.load_metric('pls')(None, None)
    assert "the metric 'pls'" not in str(stopped.value) and stopped.value.__cause__ is None


@pytest.mark.parametrize('identifier', ['linear_predictivity', 'cka'])
def test_the_metric_keeps_its_class_its_copies_and_its_number(identifier):
    from brainscore_vision import load_metric as load_vision_metric
    plain, metric = load_vision_metric(identifier), brainscore.load_metric(identifier)
    assert isinstance(metric, type(plain)) and type(metric).__qualname__ == type(plain).__qualname__
    assert type(metric).__module__ == type(plain).__module__
    model, data = _assembly(60, 40), _assembly(60, 5, 1)
    expected = plain(model, data)
    for each in (metric, copy.deepcopy(metric), pickle.loads(pickle.dumps(metric))):
        value = each(model, data)
        assert np.asarray(value).tobytes() == np.asarray(expected).tobytes()
        assert sorted(value.attrs) == sorted(expected.attrs)

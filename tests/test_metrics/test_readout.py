"""The fitted readouts compute in float64: features of either precision give equal answers."""
import numpy as np
import pytest

from brainscore.metrics.readout import ProbabilitiesClassifier, RatingRegressor

pytestmark = pytest.mark.unit

ROWS = np.random.default_rng(0).standard_normal((60, 30)).astype(np.float32)
FITTING, SHOWN = ROWS[:40], ROWS[40:]


def test_float32_and_float64_features_give_equal_probabilities():
    labels = ['cat', 'dog', 'bird', 'cat'] * 10
    single, double = (ProbabilitiesClassifier().fit(FITTING.astype(dtype), labels).predict_proba(SHOWN.astype(dtype))
                      for dtype in (np.float32, np.float64))
    assert single.dtype == double.dtype == np.float64
    np.testing.assert_array_equal(single.values, double.values)


def test_float32_and_float64_features_give_equal_ratings():
    ratings = np.arange(40) % 7
    single, double = (RatingRegressor().fit(FITTING.astype(dtype), ratings).predict(SHOWN.astype(dtype))
                      for dtype in (np.float32, np.float64))
    assert single.dtype == double.dtype == np.float64
    np.testing.assert_array_equal(single, double)

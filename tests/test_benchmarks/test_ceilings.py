"""The functions that make a ceiling (``brainscore.benchmarks._ceilings``) on synthetic data of the model of Maier et
al. 2026: a trial is a weight times a signal that the trials share, plus noise."""
import numpy as np
import pytest

from brainscore.benchmarks import across_trial_variance
from brainscore_core.metrics import Score

pytestmark = pytest.mark.unit


def _trials(rng, rows, n, units, noise=1.0, weights=None):
    """rows x trials x units: the signal of variance 1, times the weight of each trial, plus noise."""
    signal = rng.standard_normal((rows, 1, units))
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    return weights[None, :, None] * signal + noise * rng.standard_normal((rows, n, units))


def _nsd_form(trials):
    """The noise ceiling of the NSD papers, a share of variance: each repetition z-scored over the rows, the noise
    standard deviation from the variance over the repetitions, ncsnr^2 / (ncsnr^2 + 1 / n)."""
    n = trials.shape[1]
    noise = np.sqrt(np.mean(np.var(trials, axis=1, ddof=1), axis=0))
    snr = np.sqrt(np.clip(1 - noise ** 2, 0, None)) / noise
    return snr ** 2 / (snr ** 2 + 1 / n)


@pytest.mark.parametrize('n', [2, 3, 5, 10])
@pytest.mark.parametrize('noise', [0.5, 1.0, 2.0])
def test_equal_weights_give_the_share_of_the_signal_in_the_mean(n, noise):
    trials = _trials(np.random.default_rng(0), 20_000, n, 8, noise)
    true = 1 / (1 + noise ** 2 / n)
    assert np.mean(across_trial_variance(trials, trials_are='repetition')) == pytest.approx(true, abs=0.01)


def test_the_estimate_is_the_ceiling_of_the_best_model():
    """The model that knows the signal has r^2 = F with the mean over the trials: its normalized value is 1."""
    rng = np.random.default_rng(1)
    signal = rng.standard_normal(50_000)
    trials = signal[:, None] + 1.5 * rng.standard_normal((50_000, 4))
    r = np.corrcoef(signal, trials.mean(axis=1))[0, 1]
    assert np.sign(r) * r ** 2 / float(across_trial_variance(trials, trials_are='repetition')) == pytest.approx(
        1, abs=0.02)


def test_unequal_weights_lower_the_estimate_by_their_variance():
    """Trials with other weights of the signal (participants) add the variance of the weights, over n - 1, to the
    noise: the estimate is below the true ceiling."""
    weights, noise = np.array([0.4, 0.8, 1.2, 1.6]), 1.0
    n = len(weights)
    trials = _trials(np.random.default_rng(2), 100_000, n, 4, noise, weights)
    total = weights.mean() ** 2 + noise ** 2 / n
    true = weights.mean() ** 2 / total
    expected = 1 - (noise ** 2 + weights.var(ddof=1)) / (n * total)
    estimate = np.mean(across_trial_variance(trials, trials_are='participant'))
    assert estimate == pytest.approx(expected, abs=0.005) and estimate < true - 0.05


def test_few_rows_make_the_estimate_of_a_weak_unit_too_high_by_a_term_of_one_over_the_rows():
    """Pure noise has a ceiling of 0; the values stop at 0, so the mean over the units is above 0 and falls with the
    rows. The median of many units with a signal is near the true value."""
    rng = np.random.default_rng(3)
    means = [np.mean(across_trial_variance(rng.standard_normal((rows, 3, 4000)), trials_are='repetition'))
             for rows in (10, 100, 1000)]
    assert means[0] > means[1] > means[2] > 0 and means[2] < 0.03
    weak = across_trial_variance(_trials(rng, 100, 3, 4000, noise=2.0), trials_are='repetition')
    assert np.median(weak) == pytest.approx(1 / (1 + 4 / 3), abs=0.02)


def test_it_equals_the_nsd_form_on_z_scored_trials():
    trials = _trials(np.random.default_rng(4), 300, 3, 500, noise=1.5) * [[[2.0], [0.5], [1.3]]] + 7
    z = (trials - trials.mean(axis=0)) / trials.std(axis=0)
    ours, theirs = np.asarray(across_trial_variance(z, trials_are='repetition')), _nsd_form(z)
    assert ((ours > 0) & (ours < 1)).mean() > 0.9
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_a_shift_of_a_trial_and_a_shift_and_scale_of_a_unit_change_nothing():
    trials = _trials(np.random.default_rng(5), 60, 4, 5)
    base = np.asarray(across_trial_variance(trials, trials_are='repetition'))
    shifted = trials + np.array([1.0, -3.0, 8.0, 0.0])[None, :, None]
    np.testing.assert_allclose(across_trial_variance(shifted, trials_are='repetition'), base, atol=1e-12)
    scaled = trials * np.array([1.0, 9.0, 0.1, 4.0, -2.0]) - 5
    np.testing.assert_allclose(across_trial_variance(scaled, trials_are='repetition'), base, atol=1e-12)


def test_a_constant_unit_and_a_unit_with_no_agreement_have_a_ceiling_of_zero():
    rows = np.arange(6.0)
    opposed = np.stack([rows, -rows], axis=1)               # the mean over the trials is constant
    noisy = np.stack([rows, -rows + 0.01 * rows ** 2], axis=1)
    trials = np.stack([np.full((6, 2), 0.1), opposed, noisy, np.stack([rows, rows], axis=1)], axis=2)
    assert np.asarray(across_trial_variance(trials, trials_are='repetition')).tolist() == [0, 0, 0, 1]


def test_the_blocks_of_units_change_no_value():
    trials = _trials(np.random.default_rng(6), 12, 3, 4100).astype(np.float32)
    whole = np.asarray(across_trial_variance(trials, trials_are='repetition'))
    for unit in (0, 4095, 4096, 4099):
        one = across_trial_variance(trials[:, :, unit], trials_are='repetition')
        assert one.shape == () and float(one) == pytest.approx(whole[unit], rel=1e-12)


@pytest.mark.parametrize('trials,cause', [
    (np.zeros((5, 1, 3)), 'at least 2 trials'),
    (np.zeros((1, 5, 3)), 'at least 2 trials'),
    (np.zeros(5), 'rows x trials x units'),
    (np.full((4, 3, 2), 'a'), 'rows x trials x units'),
    (np.where(np.arange(24).reshape(4, 3, 2) == 7, np.nan, 1.0), 'not a number'),
    (np.where(np.arange(24).reshape(4, 3, 2) == 7, np.inf, 1.0), 'not a number'),
])
def test_data_without_repeated_trials_is_refused(trials, cause):
    with pytest.raises(ValueError, match=cause):
        across_trial_variance(trials, trials_are='repetition')


@pytest.mark.parametrize('trials_are,status', [('repetition', 'unbiased'), ('participant', 'lower_bound')])
def test_the_ceiling_states_what_it_is(trials_are, status):
    ceiling = across_trial_variance(_trials(np.random.default_rng(7), 20, 3, 6), trials_are=trials_are)
    statement = {'status': status, 'estimator': 'across_trial_variance', 'trials': trials_are}
    assert isinstance(ceiling, Score) and ceiling.attrs == statement
    median = ceiling.median(keep_attrs=True)                # the documented way to one number
    assert float(median) == np.median(ceiling) and median.attrs == statement


@pytest.mark.parametrize('trials_are', ['session', None, 'repetitions'])
def test_an_unknown_kind_of_trial_is_refused(trials_are):
    with pytest.raises(ValueError, match='what a trial is'):
        across_trial_variance(np.zeros((4, 3, 2)), trials_are=trials_are)

"""``SklearnRidge`` predicts with the weights of a block of targets at a time, bit for bit equal to scikit-learn's
``Ridge``: in 32 and 64 bit, with ``columns``, with a last block that takes the rest, and in either memory order.

The blocks hold 512 targets here (2,048 in the benchmarks): the math library may multiply a narrow block in another
order, so no block is narrower than that."""
import numpy as np
import pytest
from sklearn.linear_model import Ridge

from brainscore.metrics import encoding
from brainscore.metrics.encoding import SklearnRidge


BLOCK = 512


def _data(dtype, rows=24, features=40, targets=2 * BLOCK + 37, order='C', seed=0):
    draw = np.random.default_rng(seed)
    X = np.asarray(draw.standard_normal((rows, features)), dtype=dtype, order=order)
    Y = np.asarray(draw.standard_normal((rows, features)) @ draw.standard_normal((features, targets))
                   + draw.standard_normal((rows, targets)), dtype=dtype, order=order)
    X_test = np.asarray(draw.standard_normal((9, features)), dtype=dtype, order=order)
    return X, Y, X_test


@pytest.fixture
def blocks(monkeypatch):
    """Blocks of ``BLOCK`` targets; counts the fits that took the block form."""
    taken = []
    in_blocks = encoding._sklearn_ridge_in_blocks

    def counted(*args):
        taken.append(1)
        return in_blocks(*args)
    monkeypatch.setattr(encoding, '_TARGET_BLOCK', BLOCK)
    monkeypatch.setattr(encoding, '_sklearn_ridge_in_blocks', counted)
    return taken


def _same(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', ['C', 'F'])
@pytest.mark.parametrize('alpha', [1.0, 0.25])
def test_blocks_of_targets_give_the_bits_of_ridge(blocks, dtype, order, alpha):
    X, Y, X_test = _data(dtype, order=order)                 # two blocks: 512 and 549 targets
    actual = SklearnRidge().prepare([X], Y, [X_test]).predict([alpha])
    _same(actual, Ridge(alpha=alpha).fit(X, Y).predict(X_test))
    assert blocks == [1]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_blocks_with_columns_give_the_bits_of_ridge(blocks, dtype):
    X, Y, X_test = _data(dtype, targets=3 * BLOCK)
    columns = np.r_[3:700, 800:1400]
    actual = SklearnRidge().prepare([X], Y, [X_test]).predict([1.0], columns=columns)
    _same(actual, Ridge(alpha=1.0).fit(X, Y[:, columns]).predict(X_test))
    assert blocks == [1]


def test_the_present_block_size_gives_the_bits_of_ridge(monkeypatch):
    """A block of 2,048 targets and a last one of 2,148 (the rest joins it): the block size of the benchmarks."""
    X, Y, X_test = _data(np.float32, rows=12, features=20, targets=2 * 2048 + 100)
    _same(SklearnRidge().prepare([X], Y, [X_test]).predict([1.0]), Ridge(alpha=1.0).fit(X, Y).predict(X_test))


@pytest.mark.parametrize('change', ['rows', 'one block', 'dtypes', 'not finite'])
def test_other_fits_are_fitted_by_ridge(blocks, change):
    X, Y, X_test = _data(np.float64)
    if change == 'rows':                                      # more rows than features: the primal path
        X, Y, X_test = _data(np.float64, rows=50, features=10)
    elif change == 'one block':
        Y = Y[:, :2 * BLOCK - 1]
    elif change == 'dtypes':
        X_test = X_test.astype(np.float32)
    else:
        Y[0, 0] = np.nan
        with pytest.raises(ValueError):
            SklearnRidge().prepare([X], Y, [X_test]).predict([1.0])
        assert blocks == []
        return
    _same(SklearnRidge().prepare([X], Y, [X_test]).predict([1.0]), Ridge(alpha=1.0).fit(X, Y).predict(X_test))
    assert blocks == []


def test_a_failed_solve_is_fitted_by_ridge(blocks, monkeypatch):
    """A block whose solve fails gives the fit of ``Ridge`` for all targets."""
    from scipy import linalg
    X, Y, X_test = _data(np.float64)
    solve = linalg.solve
    monkeypatch.setattr(linalg, 'solve', lambda *args, **kwargs: (_ for _ in ()).throw(np.linalg.LinAlgError('no')))
    with pytest.warns(UserWarning, match='Singular'):
        actual = SklearnRidge().prepare([X], Y, [X_test]).predict([1.0])
    monkeypatch.setattr(linalg, 'solve', solve)
    assert blocks == [1] and actual.shape == (9, 2 * BLOCK + 37)


def _error(fit):
    try:
        fit()
    except Exception as error:                                      # the error is the outcome
        return type(error), str(error)
    raise AssertionError('no error')


@pytest.mark.parametrize('case', ['no test rows', 'a penalty as text', 'rows that differ', 'a negative penalty'])
def test_inputs_that_the_blocks_do_not_take_give_the_errors_of_ridge(blocks, case):
    X, Y, X_test = _data(np.float64)
    alpha = 1.0
    if case == 'no test rows':
        X_test = X_test[:0]
    elif case == 'a penalty as text':
        alpha = '1'
    elif case == 'rows that differ':
        Y = Y[:-1]
    else:
        alpha = -1.0
    expected = _error(lambda: Ridge(alpha=alpha).fit(X, Y).predict(X_test))
    assert _error(lambda: SklearnRidge().prepare([X], Y, [X_test]).predict([alpha])) == expected
    assert blocks == []

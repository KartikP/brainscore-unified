"""One converter of a hooked output: each ``cast`` keeps the dtypes its callers had."""
import numpy as np
import pytest
import torch

from brainscore.model_helpers.extractors import as_array

pytestmark = pytest.mark.unit

_CASES = {
    torch.bfloat16: {'floats': np.float32, 'all': np.float32, 'none': np.float32},
    torch.float16: {'floats': np.float32, 'all': np.float32, 'none': np.float16},
    torch.float64: {'floats': np.float32, 'all': np.float32, 'none': np.float64},
    torch.int64: {'floats': np.int64, 'all': np.float32, 'none': np.int64},
}


@pytest.mark.parametrize('dtype', list(_CASES))
@pytest.mark.parametrize('cast', ['floats', 'all', 'none'])
def test_cast_keeps_the_dtype_of_each_caller(dtype, cast):
    output = (torch.arange(6).reshape(2, 3).to(dtype), 'ignored')
    array = as_array(output, cast=cast)
    assert array.dtype == _CASES[dtype][cast]
    assert np.array_equal(array, np.arange(6).reshape(2, 3))


def test_an_unknown_cast_is_refused():
    with pytest.raises(ValueError, match="'floats', 'all' or 'none'"):
        as_array(torch.zeros(1), cast='float32')

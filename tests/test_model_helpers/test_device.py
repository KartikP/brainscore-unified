import pytest

pytestmark = pytest.mark.unit


def test_select_device_honours_an_explicit_device():
    import torch
    from brainscore.model_helpers.device import select_device
    assert select_device('cpu') == torch.device('cpu')
    assert select_device() in {torch.device('cpu'), torch.device('cuda'), torch.device('mps')}


@pytest.fixture
def apple_gpu(monkeypatch):
    """An Apple GPU is there and CUDA is not. Gives a function that sets the linear pass and lists its calls."""
    import functools
    import torch
    from brainscore.model_helpers import device
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', functools.cache(lambda: True))

    def linear_pass(give):
        calls = []
        monkeypatch.setattr(device, '_mps_linear', lambda rows: calls.append(rows) or give(rows))
        return calls

    device._mps_is_correct.cache_clear()
    yield linear_pass
    device._mps_is_correct.cache_clear()           # the next test asks the real GPU again


def _fails(rows):
    raise RuntimeError('no pass on this GPU')


def test_a_correct_apple_gpu_is_selected_after_one_check(apple_gpu, recwarn):
    from brainscore.model_helpers.device import select_device
    calls = apple_gpu(lambda rows: [1.] * rows)
    assert [select_device().type for _ in range(3)] == ['mps'] * 3
    assert calls == [1, 2] and not recwarn.list


@pytest.mark.parametrize('give', [lambda rows: [1.] if rows == 1 else [0.] * rows, lambda rows: [0.] * rows, _fails])
def test_an_apple_gpu_that_fails_the_check_gives_the_cpu_and_one_warning(apple_gpu, give):
    import warnings
    from brainscore.model_helpers.device import select_device
    apple_gpu(give)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert [select_device().type for _ in range(3)] == ['cpu'] * 3
    assert len(caught) == 1 and 'a linear layer loses its bias' in str(caught[0].message)
    assert caught[0].filename == __file__          # the line that asked for a device


def test_no_check_for_a_stated_device_or_without_an_apple_gpu(apple_gpu, monkeypatch):
    import functools
    import torch
    from brainscore.model_helpers.device import select_device
    calls = apple_gpu(_fails)
    assert select_device('mps') == torch.device('mps')
    monkeypatch.setattr(torch.backends.mps, 'is_available', functools.cache(lambda: False))  # the CPU stand-in
    assert select_device() == torch.device('cpu')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.backends.mps, 'is_available', functools.cache(lambda: True))
    assert select_device() == torch.device('cuda')
    assert calls == []

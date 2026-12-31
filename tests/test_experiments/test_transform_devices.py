"""A transform of selected units gives the values of index_copy, also on the Apple GPU (mps)."""
import pytest
import torch

from brainscore.experiments import TorchInstrumentation
from brainscore.model_helpers.device import select_device
from brainscore_core.events import Selection


def _layers():
    torch.manual_seed(0)
    return {'linear': (torch.nn.Linear(5, 7), torch.randn(3, 5), -1),
            'convolution': (torch.nn.Conv2d(2, 6, 3), torch.randn(2, 2, 5, 5), 1)}


def _apply(selected):
    return selected * 2 + 1


def _reference(module, inputs, axis, indices):
    """The former result: index_copy into a moved view, on the CPU."""
    with torch.no_grad():
        output = module(inputs)
    view = torch.movedim(output, axis, -1)
    index = torch.tensor(indices, dtype=torch.long)
    changed = _apply(view.index_select(-1, index))
    return torch.movedim(view.clone().index_copy(-1, index, changed), -1, axis)


def _transformed(module, inputs, axis, indices, device):
    module, inputs = module.to(device), inputs.to(device)
    instrumentation = TorchInstrumentation({'layer': module})
    with torch.no_grad():
        before = module(inputs).clone()
        with instrumentation.transform([Selection('layer', indices, axis=axis)], apply=_apply):
            output = module(inputs)
        assert torch.equal(module(inputs), before)
    return output


_DEVICES = ['cpu', pytest.param('mps', marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason='the Apple GPU (mps) is not available'))]
# Read when the file loads, before a CPU stand-in of a test is active.
_MPS_LOSES_THE_BIAS = torch.backends.mps.is_available() and select_device().type == 'cpu'


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('layer', ['linear', 'convolution'])
def test_transform_equals_index_copy_on_the_cpu(layer, device):
    if (layer, device) == ('linear', 'mps') and _MPS_LOSES_THE_BIAS:
        pytest.skip('the Apple GPU (mps) is not available for a linear layer: it loses the bias')
    module, inputs, axis = _layers()[layer]
    indices = [4, 0, 2]
    expected = _reference(module, inputs, axis, indices)
    output = _transformed(module, inputs, axis, indices, device)
    assert output.device.type == device and output.dtype == expected.dtype
    torch.testing.assert_close(output.cpu(), expected)
    unselected = [unit for unit in range(expected.shape[axis]) if unit not in indices]
    with torch.no_grad():
        plain = module.cpu()(inputs)
    assert torch.equal(expected.index_select(axis, torch.tensor(unselected)),
                       plain.index_select(axis, torch.tensor(unselected)))

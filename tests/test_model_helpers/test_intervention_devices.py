"""Scale, drive and weight edits of selected units give the values of index_copy_, also on the
Apple GPU (mps)."""
import pytest
import torch

from brainscore.model_helpers.device import select_device
from brainscore.model_helpers.intervention import build_pytorch_intervention
from brainscore_core.events import Perturbation, Selection, StateChange

_DEVICES = ['cpu', pytest.param('mps', marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason='the Apple GPU (mps) is not available'))]
# Read when the file loads, before a CPU stand-in of a test is active.
_MPS_LOSES_THE_BIAS = torch.backends.mps.is_available() and select_device().type == 'cpu'
_PERTURBATIONS = {'scale': Perturbation('scale', scale=-1.7), 'drive': Perturbation('drive', amount=0.3)}
_INDICES = [3, 0, 2]


def _layer(layer):
    torch.manual_seed(0)
    if layer == 'linear':                               # the default flat axis, the last one
        return torch.nn.Sequential(torch.nn.Linear(5, 7)), torch.randn(3, 5), None
    return torch.nn.Sequential(torch.nn.Conv2d(2, 6, 3)), torch.randn(2, 2, 5, 5), -3   # channel axis


def _old(tensor, axis, index, perturbation):
    """The former code: index_copy_ of the changed slices, on the CPU."""
    part = tensor.index_select(axis, index)
    part = part * perturbation.scale if perturbation.kind == 'scale' else part + perturbation.amount
    return tensor.clone().index_copy_(axis, index, part)


def _check(result, expected, device):
    assert result.device.type == device and result.dtype == expected.dtype
    if device == 'cpu':
        assert torch.equal(result, expected)             # bit for bit
    else:
        torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('kind', ['scale', 'drive'])
@pytest.mark.parametrize('layer', ['linear', 'convolution'])
def test_an_activity_change_equals_index_copy(layer, kind, device):
    if (layer, device) == ('linear', 'mps') and _MPS_LOSES_THE_BIAS:
        pytest.skip('the Apple GPU (mps) is not available for a linear layer: it loses the bias')
    network, inputs, axis = _layer(layer)
    with torch.no_grad():
        plain = network(inputs)
    expected = _old(plain, -1 if axis is None else axis, torch.tensor(_INDICES), _PERTURBATIONS[kind])
    network, inputs = network.to(device), inputs.to(device)
    _, cleanup = build_pytorch_intervention(network)(StateChange(
        'ablation', target=Selection('0', _INDICES, axis=axis), perturbation=_PERTURBATIONS[kind]))
    with torch.no_grad():
        _check(network(inputs), expected, device)
        cleanup()
        torch.testing.assert_close(network(inputs).cpu(), plain)


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('kind', ['scale', 'drive'])
@pytest.mark.parametrize('axis', [-2, -1])                # a row and a column of the matrix
def test_a_weight_edit_equals_index_copy_and_is_undone(axis, kind, device):
    network, _, _ = _layer('linear')
    weight = network[0].weight
    original = weight.detach().clone()
    dim = weight.dim() - 1 if axis == -1 else axis
    expected = _old(original, dim, torch.tensor(_INDICES), _PERTURBATIONS[kind])
    network = network.to(device)
    weight = network[0].weight
    storage = weight.data.data_ptr()
    _, cleanup = build_pytorch_intervention(network)(StateChange(
        'weights', target=Selection('0.weight', _INDICES, axis=axis), perturbation=_PERTURBATIONS[kind]))
    assert network[0].weight is weight and weight.data.data_ptr() == storage      # changed in place
    _check(weight.detach(), expected, device)
    cleanup()
    assert torch.equal(weight.detach().cpu(), original)

"""Interventions beyond activations: parameter edits and attention-head edits, undone exactly."""
import pytest
import torch

from brainscore.brainscore_model import BrainScoreModel
from brainscore_core.events import Perturbation, Selection, StateChange
from brainscore_core.streaming_helpers import apply_state_change
from brainscore.model_helpers.intervention import build_pytorch_intervention

pytestmark = pytest.mark.unit


class Attention(torch.nn.Module):
    def __init__(self, heads=4, head_dim=2):
        super().__init__()
        self.head_dim = head_dim
        self.o_proj = torch.nn.Linear(heads * head_dim, 3)

    def forward(self, per_head):            # (batch, heads * head_dim), as after attention
        return self.o_proj(per_head)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(0)
            self.proj = torch.nn.Linear(3, 8)
            self.attn = Attention()


def _subject(net):
    return BrainScoreModel('net', model=net, in_channels={'vision:image'}, region_layer_map={'A': 'proj', 'B': 'attn'},
                           intervention={'lesion': build_pytorch_intervention(net)})


def test_a_weight_edit_changes_outputs_and_undo_restores_it_exactly():
    net = Net()
    subject = _subject(net)
    before = net.proj.weight.detach().clone()
    x = torch.ones(1, 3)
    applied = apply_state_change(subject, StateChange(
        kind='weights', target=Selection(layer='proj.weight', indices=[0, 2], axis=-2),
        perturbation=Perturbation(kind='zero')))
    assert torch.all(net.proj.weight[[0, 2]] == 0) and torch.equal(net.proj.weight[1], before[1])
    assert torch.all(net.proj(x)[0, [0, 2]] == net.proj.bias[[0, 2]])
    apply_state_change(subject, StateChange(kind='reset', handle_id=applied.handle_id))
    assert torch.equal(net.proj.weight, before)                     # bit for bit


def test_scaling_a_whole_parameter_and_reset():
    net = Net()
    subject = _subject(net)
    before = net.attn.o_proj.weight.detach().clone()
    apply_state_change(subject, StateChange(kind='weights', target=Selection(layer='attn.o_proj.weight'),
                                            perturbation=Perturbation(kind='scale', scale=0.5)))
    assert torch.allclose(net.attn.o_proj.weight, before * 0.5)
    subject.reset()
    assert torch.equal(net.attn.o_proj.weight, before)


def test_silencing_attention_heads():
    net = Net()
    subject = _subject(net)
    per_head = torch.arange(8.0).reshape(1, 8)
    expected_input = per_head.clone()
    expected_input[:, 2:4] = 0                                       # head 1 of 4, head_dim 2
    applied = apply_state_change(subject, StateChange(
        kind='attention_heads', target=Selection(layer='attn', indices=[1]),
        perturbation=Perturbation(kind='zero')))
    assert torch.allclose(net.attn(per_head), net.attn.o_proj.weight @ expected_input[0] + net.attn.o_proj.bias)
    apply_state_change(subject, StateChange(kind='reset', handle_id=applied.handle_id))
    assert not net.attn.o_proj._forward_pre_hooks


def test_editing_something_that_is_not_a_parameter_fails_before_any_change():
    net = Net()
    with pytest.raises(ValueError, match='not a parameter'):
        apply_state_change(_subject(net), StateChange(kind='weights', target=Selection(layer='proj'),
                                                      perturbation=Perturbation(kind='zero')))


@pytest.mark.parametrize('device', ['cpu', pytest.param('mps', marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason='the Apple GPU (mps) is not available'))])
@pytest.mark.parametrize('axis', [-1, None])
def test_an_indexed_edit_of_a_scalar_parameter_and_its_undo(device, axis):
    model = torch.nn.Module()
    model.alpha = torch.nn.Parameter(torch.tensor(2., device=device))
    _, undo = build_pytorch_intervention(model)(StateChange(
        'weights', target=Selection('alpha', [0], axis=axis), perturbation=Perturbation('scale', scale=3)))
    assert model.alpha.item() == 6
    undo()
    assert model.alpha.item() == 2


def _weight_edit(indices, axis):
    return StateChange('weights', target=Selection('proj.weight', indices, axis=axis), perturbation=Perturbation('zero'))


# 'proj.weight' has shape (8, 3): axis -2 holds 8 rows; axis -1 (also axis 1 and None) holds 3 columns.
@pytest.mark.parametrize('indices, axis, wrong, size, permitted', [
    ([0, 99], -2, [99], 8, '0 to 7'),            # a partial change before
    ([99], -2, [99], 8, '0 to 7'),
    ([3], -1, [3], 3, '0 to 2'),
    ([3], None, [3], 3, '0 to 2'),               # None: the last axis
    ([3], 1, [3], 3, '0 to 2'),
    ([-1], -1, [-1], 3, '0 to 2'),               # a negative index is refused, as for an activation
])
def test_a_weight_index_out_of_range_is_refused_before_any_change(indices, axis, wrong, size, permitted):
    net = Net()
    before = net.proj.weight.detach().clone()
    named = -1 if axis is None else axis
    with pytest.raises(ValueError) as error:
        build_pytorch_intervention(net)(_weight_edit(indices, axis))
    assert str(error.value) == (f"Selection indices {wrong} are out of range for axis {named} of 'proj.weight' "
                                f"(size {size}); the permitted indices are {permitted}. Nothing was changed.")
    assert torch.equal(net.proj.weight, before)


@pytest.mark.parametrize('axis', [-3, 2])
def test_an_axis_that_the_parameter_does_not_have_is_refused(axis):
    net = Net()
    with pytest.raises(ValueError, match=rf"Selection axis {axis} is not an axis of 'proj.weight' \(shape \(8, 3\)\); "
                                         r"the permitted axes are \[-2, -1, 1\]"):
        build_pytorch_intervention(net)(_weight_edit([0], axis))


def test_a_weight_index_that_is_not_an_integer_is_refused():
    with pytest.raises(ValueError, match=r"must be integers; got 1.5 \(float\) for axis -1 of 'proj.weight'"):
        build_pytorch_intervention(Net())(_weight_edit([1.5], -1))


def test_the_refusal_reads_no_tensor_so_it_is_the_same_on_each_device():
    """A tensor on the 'meta' device has a shape and no values, and torch checks no index on it,
    as on the Apple GPU (mps): the refusal comes from the shape alone, before any device work."""
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty(4, 3, device='meta'))
    with pytest.raises(ValueError, match=r"Selection indices \[99\] are out of range for axis -2 of 'weight' \(size 4\)"):
        build_pytorch_intervention(model)(StateChange(
            'weights', target=Selection('weight', [0, 99], axis=-2), perturbation=Perturbation('zero')))


def test_the_permitted_negative_axes_and_the_scalar_index_still_work():
    net = Net()
    edit = build_pytorch_intervention(net)
    for axis, rows in ((-2, (slice(1, 2), slice(None))), (-1, (slice(None), slice(2, 3))), (1, (slice(None), slice(2, 3)))):
        _, undo = edit(_weight_edit([1] if axis == -2 else [2], axis))
        assert torch.all(net.proj.weight[rows] == 0)
        undo()
    model = torch.nn.Module()
    model.alpha = torch.nn.Parameter(torch.tensor(2.))
    with pytest.raises(ValueError, match=r"Selection indices \[1\] are out of range for axis -1 of 'alpha' \(size 1\)"):
        build_pytorch_intervention(model)(StateChange('weights', target=Selection('alpha', [1]),
                                                      perturbation=Perturbation('zero')))


# A negative head number is refused, all of them: -1 gave an empty slice and -2 .. -4 a slice by accident.
@pytest.mark.parametrize('heads, wrong', [([4], [4]), ([1, 9], [9]), ([-1], [-1]), ([-2], [-2]), ([0, -4], [-4])])
def test_a_head_number_out_of_range_is_refused_before_any_change(heads, wrong):
    net = Net()
    with pytest.raises(ValueError) as error:
        build_pytorch_intervention(net)(StateChange('attention_heads', target=Selection('attn', heads),
                                                    perturbation=Perturbation('zero')))
    assert str(error.value) == (f"Selection head numbers {wrong} are out of range for the head axis of 'attn' "
                                "(size 4); the permitted head numbers are 0 to 3. Nothing was changed.")
    assert not net.attn.o_proj._forward_pre_hooks


def _identity_attention(num_heads):
    """An attention module of head_dim 2 whose projection (an Identity) states no in_features."""
    model, attention = torch.nn.Module(), torch.nn.Module()
    attention.head_dim, attention.num_heads, attention.o_proj = 2, num_heads, torch.nn.Identity()
    model.attn = attention
    return model, attention


def test_a_head_beyond_a_narrower_input_than_num_heads_is_refused_before_any_edit():
    model, attention = _identity_attention(num_heads=4)          # 4 heads stated, the input holds 2
    _, undo = build_pytorch_intervention(model)(StateChange('attention_heads', target=Selection('attn', [2]),
                                                            perturbation=Perturbation('zero')))
    with pytest.raises(ValueError, match=r"head numbers \[2\] are out of range .* \(size 2\)"):
        attention.o_proj(torch.ones(1, 4))
    undo()


def test_a_head_within_a_wider_input_than_num_heads_is_changed_and_undone():
    model, attention = _identity_attention(num_heads=2)          # 2 heads stated, the input holds 4
    _, undo = build_pytorch_intervention(model)(StateChange('attention_heads', target=Selection('attn', [2]),
                                                            perturbation=Perturbation('zero')))
    assert attention.o_proj(torch.ones(1, 8)).tolist() == [[1, 1, 1, 1, 0, 0, 1, 1]]
    undo()
    assert attention.o_proj(torch.ones(1, 8)).tolist() == [[1] * 8]

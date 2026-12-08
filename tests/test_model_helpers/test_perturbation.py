"""Tests for build_pytorch_intervention: interventions sent with
``apply_state_change`` on a real torch.nn.Module, through forward-hook
installation and removal.
"""

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from brainscore import BrainScoreModel
from brainscore_core.events import Perturbation, PerturbationApplied, Selection, StateChange
from brainscore.model_helpers.intervention import build_pytorch_intervention
from brainscore_core.streaming_helpers import apply_state_change


class _TwoLayerNet(torch.nn.Module):
    """Tiny model: linear → relu → linear. Outputs 8-dim feature vector."""

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8, bias=False)
        self.fc2 = torch.nn.Linear(8, 8, bias=False)
        # Set weights to identity-ish so we can predict outputs by hand
        with torch.no_grad():
            self.fc1.weight.copy_(torch.eye(8, 4))
            self.fc2.weight.copy_(torch.eye(8))

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


@pytest.fixture
def model_with_ablation():
    net = _TwoLayerNet()
    bs = BrainScoreModel(
        identifier='two-layer-test',
        model=net,
        region_layer_map={'V1': 'fc1', 'IT': 'fc2'},
        extractor={'vision': lambda stimuli, layers=None: stimuli},
        intervention=dict.fromkeys(('lesion', 'stimulation'), build_pytorch_intervention(net)),
    )
    return bs, net


# ── Whole-layer ablation ─────────────────────────────────────────────

class TestWholeLayerAblation:

    def test_baseline_then_zero_ablation(self, model_with_ablation):
        bs, net = model_with_ablation
        x = torch.tensor([[1., 2., 3., 4.]])

        # Baseline: input passes through fc1 → relu → fc2
        # With identity weights: fc1(x) = [1,2,3,4,0,0,0,0]
        # relu(...) is unchanged (all >=0)
        # fc2(...) is identity → output = [1,2,3,4,0,0,0,0]
        baseline = net(x).detach().clone()
        assert torch.allclose(baseline, torch.tensor([[1., 2., 3., 4., 0., 0., 0., 0.]]))

        # Apply ablation: zero out fc1's output entirely
        applied = apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='fc1'),
            perturbation=Perturbation(kind='zero'),
        ))
        assert isinstance(applied, PerturbationApplied)

        # Forward pass now produces all zeros (fc1 output is zeroed → relu(0)=0
        # → fc2(0)=0)
        lesioned = net(x).detach()
        assert torch.allclose(lesioned, torch.zeros(1, 8))

        # Reset removes the hook
        bs.reset()
        restored = net(x).detach()
        assert torch.allclose(restored, baseline)

    def test_scale_ablation(self, model_with_ablation):
        bs, net = model_with_ablation
        x = torch.tensor([[1., 2., 3., 4.]])
        baseline = net(x).detach().clone()

        apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='fc1'),
            perturbation=Perturbation(kind='scale', scale=0.5),
        ))
        scaled = net(x).detach()
        assert torch.allclose(scaled, baseline * 0.5)

        bs.reset()


# ── Indexed ablation ─────────────────────────────────────────────────

class TestIndexedAblation:

    def test_zero_only_specific_units(self, model_with_ablation):
        bs, net = model_with_ablation
        x = torch.tensor([[1., 2., 3., 4.]])

        # Ablate fc1 outputs at indices 0 and 2 only
        apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='fc1', indices=[0, 2]),
            perturbation=Perturbation(kind='zero'),
        ))

        out = net(x).detach()
        # fc1 output was [1,2,3,4,0,0,0,0]; after zeroing 0,2 -> [0,2,0,4,0,0,0,0]
        # relu unchanged (all >=0). fc2 identity -> [0,2,0,4,0,0,0,0]
        assert torch.allclose(out, torch.tensor([[0., 2., 0., 4., 0., 0., 0., 0.]]))

        bs.reset()
        # baseline restored
        out = net(x).detach()
        assert torch.allclose(out, torch.tensor([[1., 2., 3., 4., 0., 0., 0., 0.]]))

    def test_scale_specific_units(self, model_with_ablation):
        bs, net = model_with_ablation
        x = torch.tensor([[2., 4., 6., 8.]])

        apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='fc1', indices=[1, 3]),
            perturbation=Perturbation(kind='scale', scale=0.25),
        ))

        out = net(x).detach()
        # fc1 output: [2,4,6,8,0,0,0,0]; after scaling 1,3 by 0.25:
        #             [2,1,6,2,0,0,0,0]
        assert torch.allclose(out, torch.tensor([[2., 1., 6., 2., 0., 0., 0., 0.]]))

        bs.reset()


# ── Multiple concurrent ablations ────────────────────────────────────

class TestMultipleConcurrentAblations:

    def test_two_layers_perturbed_simultaneously(self, model_with_ablation):
        bs, net = model_with_ablation
        x = torch.tensor([[1., 2., 3., 4.]])

        # Ablate fc1 unit 0 AND fc2 unit 7
        a = apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='fc1', indices=[0]),
            perturbation=Perturbation(kind='zero'),
        ))
        b = apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='fc2', indices=[7]),
            perturbation=Perturbation(kind='zero'),
        ))
        assert a.handle_id != b.handle_id
        assert len(bs._interventions.active_interventions) == 2
        # Both act: fc1 unit 0 and fc2 unit 7 are zero (unit 7 is zero anyway).
        assert torch.equal(net(x).detach(), torch.tensor([[0., 2., 3., 4., 0., 0., 0., 0.]]))

        # Selectively undo just fc1 ablation; fc2 ablation remains
        apply_state_change(bs, StateChange(kind='reset', handle_id=a.handle_id))
        assert len(bs._interventions.active_interventions) == 1
        assert b.handle_id in bs._interventions.active_interventions
        assert torch.equal(net(x).detach(), torch.tensor([[1., 2., 3., 4., 0., 0., 0., 0.]]))

        bs.reset()
        assert len(bs._interventions.active_interventions) == 0


class TestUndoIsExact:

    def test_undo_by_handle_restores_the_same_outputs(self, model_with_ablation):
        bs, net = model_with_ablation
        # Positive inputs: the scaled units 1 and 3 are active, so the change is visible.
        # A random input left both units at zero in about 1 run of 64.
        x = torch.tensor([[1., 2., 3., 4.], [.5, 1.5, 2.5, 3.5], [4., 3., 2., 1.]])
        baseline = net(x).detach().clone()
        applied = apply_state_change(bs, StateChange(
            kind='ablation', target=Selection(layer='fc1', indices=[1, 3]),
            perturbation=Perturbation(kind='scale', scale=0.3)))
        assert not torch.equal(net(x).detach(), baseline)
        apply_state_change(bs, StateChange(kind='reset', handle_id=applied.handle_id))
        assert torch.equal(net(x).detach(), baseline)
        assert bs._interventions.active_interventions == {}

    def test_two_interventions_stack_and_undo_selectively(self, model_with_ablation):
        bs, net = model_with_ablation
        x = torch.tensor([[1., 2., 3., 4.]])
        scale = apply_state_change(bs, StateChange(
            kind='ablation', target=Selection(layer='fc1'),
            perturbation=Perturbation(kind='scale', scale=0.5)))
        drive = apply_state_change(bs, StateChange(
            kind='stimulation', target=Selection(layer='fc2', indices=[5]),
            perturbation=Perturbation(kind='drive', amount=1.0)))
        both = torch.tensor([[0.5, 1., 1.5, 2., 0., 1., 0., 0.]])
        assert torch.equal(net(x).detach(), both)
        apply_state_change(bs, StateChange(kind='reset', handle_id=scale.handle_id))
        assert torch.equal(net(x).detach(), torch.tensor([[1., 2., 3., 4., 0., 1., 0., 0.]]))
        apply_state_change(bs, StateChange(kind='reset', handle_id=drive.handle_id))
        assert torch.equal(net(x).detach(), torch.tensor([[1., 2., 3., 4., 0., 0., 0., 0.]]))


class TestIntactSwitchesChangesInPlace:
    """``intact()`` switches each change off and on where it is: hook order,
    handles and cleanups stay, and the network inside is the intact one."""

    def test_hook_order_and_handles_stay(self, model_with_ablation):
        bs, net = model_with_ablation
        x = torch.tensor([[1., 2., 3., 4.]])
        intact = net(x).detach().clone()
        handles = [apply_state_change(bs, change).handle_id for change in (
            StateChange(kind='ablation', target=Selection(layer='fc2'),
                        perturbation=Perturbation(kind='scale', scale=2.0)),
            StateChange(kind='weights', target=Selection(layer='fc1.weight', indices=[0]),
                        perturbation=Perturbation(kind='zero')))]
        net.fc2.register_forward_hook(lambda _m, _i, out: out + 1.0)   # added after: order matters
        changed = net(x).detach().clone()
        cleanups = dict(bs._interventions.active_interventions)
        with bs._interventions.intact():
            assert torch.equal(net(x).detach(), intact + 1.0)
        assert torch.equal(net(x).detach(), changed)
        assert bs._interventions.active_interventions == cleanups
        for handle in reversed(handles):
            apply_state_change(bs, StateChange(kind='reset', handle_id=handle))
        assert torch.equal(net(x).detach(), intact + 1.0)

    def test_another_intervention_part_is_refused_before_any_change(self):
        net = _TwoLayerNet()

        def intervention(change):
            handle = net.fc1.register_forward_hook(lambda _m, _i, out: out * 0)
            return PerturbationApplied(handle_id='own', target=change.target,
                                       perturbation=change.perturbation), handle.remove
        bs = BrainScoreModel('own', model=net, region_layer_map={'A': 'fc1'},
                             extractor={'vision': lambda stimuli, layers=None: stimuli},
                             intervention=None if intervention is None else {'lesion': intervention})
        apply_state_change(bs, StateChange(kind='ablation', target=Selection(layer='fc1'),
                                           perturbation=Perturbation(kind='zero')))
        x = torch.ones(1, 4)
        from brainscore_core.compatibility import ExecutionNotFeasibleError
        with pytest.raises(ExecutionNotFeasibleError, match='switched off in place'):
            with bs._interventions.intact():
                pass
        assert torch.equal(net(x), torch.zeros(1, 8))
        assert list(bs._interventions.active_interventions) == ['own']


# ── Layer-resolution edge cases ──────────────────────────────────────

class TestLayerResolution:

    def test_unknown_layer_raises(self, model_with_ablation):
        bs, _ = model_with_ablation
        with pytest.raises(AttributeError, match='Cannot resolve layer path'):
            apply_state_change(bs, StateChange(
                kind='ablation',
                target=Selection(layer='fc1.nonexistent'),
                perturbation=Perturbation(kind='zero'),
            ))

    def test_indexed_layer_path(self):
        # If the model contains a Sequential, dotted-int paths must resolve
        net = torch.nn.Sequential(
            torch.nn.Linear(4, 4, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 4, bias=False),
        )
        bs = BrainScoreModel(
            identifier='seq-test',
            model=net,
            region_layer_map={'A': '0'},
            extractor={'vision': lambda stimuli, layers=None: stimuli},
            intervention={'lesion': build_pytorch_intervention(net)},
        )
        with torch.no_grad():                   # fixed weights: layer 0 passes its input on
            net[0].weight.copy_(torch.eye(4))
            net[2].weight.copy_(torch.eye(4))
        x = torch.tensor([[1., 2., 3., 4.]])
        assert torch.equal(net[0](x), x)
        # Sequential's children are accessed by integer index
        applied = apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='0'),
            perturbation=Perturbation(kind='zero'),
        ))
        assert isinstance(applied, PerturbationApplied)
        assert torch.count_nonzero(net[0](x)) == 0             # the silenced layer outputs zero
        assert torch.count_nonzero(net(x)) == 0
        bs.reset()
        assert torch.equal(net[0](x), x)                        # and is back after reset()
        assert torch.equal(net(x), x)


# ── Drive (stimulation) ──────────────────────────────────────────────

class TestDrive:
    """The 'drive' kind adds `amount` to the selected units — a stimulation /
    excitation analog, the additive counterpart of ablation."""

    def test_whole_layer_drive(self, model_with_ablation):
        bs, net = model_with_ablation
        x = torch.tensor([[1., 2., 3., 4.]])
        baseline = net(x).detach().clone()

        apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='fc1'),
            perturbation=Perturbation(kind='drive', amount=2.0),
        ))
        # every fc1 unit is driven up by 2 (relu keeps them, fc2 is identity)
        driven = net(x).detach()
        assert torch.allclose(driven, baseline + 2.0)

        bs.reset()
        assert torch.allclose(net(x).detach(), baseline)

    def test_drive_specific_units(self, model_with_ablation):
        bs, net = model_with_ablation
        x = torch.tensor([[1., 2., 3., 4.]])
        baseline = net(x).detach().clone()

        # units 4 and 5 are 0 at baseline; drive them to +3, leave the rest
        apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='fc1', indices=[4, 5]),
            perturbation=Perturbation(kind='drive', amount=3.0),
        ))
        out = net(x).detach()
        assert torch.allclose(out, torch.tensor([[1., 2., 3., 4., 3., 3., 0., 0.]]))

        bs.reset()
        assert torch.allclose(net(x).detach(), baseline)


# ── Index validation (fail at apply, not mid-forward) ────────────────

class TestIndexValidation:

    def test_out_of_range_index_raises_at_apply(self, model_with_ablation):
        bs, net = model_with_ablation  # fc1 has 8 units
        with pytest.raises(ValueError, match="out of range"):
            apply_state_change(bs, StateChange(
                kind='ablation',
                target=Selection(layer='fc1', indices=[99]),
                perturbation=Perturbation(kind='zero'),
            ))

    def test_negative_index_raises_at_apply(self, model_with_ablation):
        bs, net = model_with_ablation
        with pytest.raises(ValueError, match="non-negative"):
            apply_state_change(bs, StateChange(
                kind='ablation',
                target=Selection(layer='fc1', indices=[-1]),
                perturbation=Perturbation(kind='zero'),
            ))

    def test_numpy_int_index_accepted(self, model_with_ablation):
        import numpy as np
        bs, net = model_with_ablation  # fc1 has 8 units
        apply_state_change(bs, StateChange(  # np.int64 within range must NOT be rejected
            kind='ablation',
            target=Selection(layer='fc1', indices=[np.int64(2)]),
            perturbation=Perturbation(kind='zero'),
        ))
        bs.reset()

    def test_conv_index_targets_last_axis_not_channels(self):
        # Index perturbation acts on axis -1 (spatial for conv), so index 5 is
        # VALID even though out_channels=4; it must APPLY (not be rejected) and
        # zero spatial column 5. This would fail against c5879b1.
        from brainscore_core.events import PerturbationApplied
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3))  # output (N, 4, H-2, W-2)
        bs = BrainScoreModel('conv', net, {'A': '0'}, extractor={'vision': lambda stimuli, layers=None: stimuli},
                             intervention={'lesion': build_pytorch_intervention(net)})
        applied = apply_state_change(bs, StateChange(
            kind='ablation',
            target=Selection(layer='0', indices=[5]),  # > out_channels, < width
            perturbation=Perturbation(kind='zero'),
        ))
        assert isinstance(applied, PerturbationApplied)  # applied, not rejected
        out = net(torch.ones(1, 3, 10, 10))              # output width 8
        assert torch.allclose(out[..., 5], torch.zeros_like(out[..., 5]))  # spatial col 5 zeroed
        assert not torch.allclose(out[..., 0], torch.zeros_like(out[..., 0]))  # col 0 untouched
        bs.reset()


# ── Kind validation (fail at apply, not mid-forward) ─────────────────

class TestKindValidation:

    @pytest.mark.parametrize('kind', ['replace', 'noise'])
    def test_an_activation_change_of_an_unknown_kind_raises_at_apply(self, model_with_ablation, kind):
        bs, net = model_with_ablation
        x = torch.ones(1, 4)
        baseline = net(x).detach().clone()
        with pytest.raises(ValueError, match="'zero', 'scale' or 'drive'"):
            apply_state_change(bs, StateChange(
                kind='ablation', target=Selection(layer='fc1'),
                perturbation=Perturbation(kind=kind, replacement=torch.zeros(1, 8))))
        assert torch.equal(net(x).detach(), baseline)

    def test_a_head_change_of_an_unknown_kind_raises_at_apply(self):
        class Attention(torch.nn.Module):
            head_dim = 2

            def __init__(self):
                super().__init__()
                self.o_proj = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.o_proj(x)
        net = torch.nn.Sequential(Attention())
        bs = BrainScoreModel(identifier='heads-test', model=net, region_layer_map={'A': '0'},
                             intervention={'lesion': build_pytorch_intervention(net)})
        x = torch.ones(1, 4)
        baseline = net(x).detach().clone()
        with pytest.raises(ValueError, match="'zero', 'scale', 'drive' or 'replace'"):
            apply_state_change(bs, StateChange(kind='attention_heads', target=Selection(layer='0', indices=[0]),
                                               perturbation=Perturbation(kind='noise')))
        assert torch.equal(net(x).detach(), baseline)

    @pytest.mark.parametrize('indices', [None, [0]])
    def test_a_weights_change_of_an_unknown_kind_raises_at_apply(self, model_with_ablation, indices):
        bs, net = model_with_ablation
        x = torch.ones(1, 4)
        baseline = net(x).detach().clone()
        weights = net.fc1.weight.detach().clone()
        with pytest.raises(ValueError, match='Unknown perturbation kind'):
            apply_state_change(bs, StateChange(
                kind='weights', target=Selection(layer='fc1.weight', indices=indices),
                perturbation=Perturbation(kind='noise')))
        assert torch.equal(net.fc1.weight.detach(), weights)
        assert torch.equal(net(x).detach(), baseline)


def test_perturbation_positional_api_preserved():
    # 'amount' (added for kind='drive') must not shift the (kind, scale,
    # replacement) positional order of the public dataclass.
    p = Perturbation('replace', 0.25, 'payload')
    assert (p.kind, p.scale, p.replacement, p.amount) == ('replace', 0.25, 'payload', 0.0)
    assert Perturbation(kind='drive', amount=8.0).amount == 8.0


# ── Input site (forward pre-hook) ────────────────────────────────────

class _GatedMLP(torch.nn.Module):
    """SwiGLU MLP shaped like Qwen/LLaMA: down(silu(gate(x)) * up(x)).
    The down_proj input is computed inline, so only a pre-hook reaches it."""

    def __init__(self, d=6, h=10):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(0)
            self.gate_proj = torch.nn.Linear(d, h, bias=False)
            self.up_proj = torch.nn.Linear(d, h, bias=False)
            self.down_proj = torch.nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class TestInputSite:

    def _bs(self, net):
        return BrainScoreModel(identifier='gated-mlp-test', model=net, region_layer_map={'A': 'down_proj'},
                               intervention={'lesion': build_pytorch_intervention(net)})

    def _steer(self, bs, layer, perturbation, indices=None):
        return apply_state_change(bs, StateChange(kind='steer', perturbation=perturbation,
                                      target=Selection(layer=layer, indices=indices)))

    def test_drive_down_proj_input_adds_weight_column(self):
        net = _GatedMLP()
        bs = self._bs(net)
        x = torch.randn(2, 5, 6, generator=torch.Generator().manual_seed(0))  # (batch, tokens, d)
        baseline = net(x).detach().clone()

        n, delta = 7, 2.5
        self._steer(bs, 'down_proj:input', Perturbation(kind='drive', amount=delta), [n])
        # every token's output moves by exactly delta * W_down[:, n]
        expected = baseline + delta * net.down_proj.weight[:, n].detach()
        assert torch.allclose(net(x).detach(), expected, atol=1e-6)

        bs.reset()
        assert torch.equal(net(x).detach(), baseline)

    def test_whole_layer_vector_drive(self):
        net = _GatedMLP()
        bs = self._bs(net)
        x = torch.randn(2, 5, 6, generator=torch.Generator().manual_seed(1))
        baseline = net(x).detach().clone()
        direction = torch.arange(6, dtype=torch.float64)  # dtype is matched to the layer
        self._steer(bs, 'down_proj', Perturbation(kind='drive', amount=direction))
        assert torch.allclose(net(x).detach(), baseline + direction.float(), atol=1e-6)

    def test_input_site_validates_against_in_features(self):
        net = _GatedMLP()
        with pytest.raises(ValueError, match='out of range'):
            self._steer(self._bs(net), 'down_proj:input', Perturbation(kind='drive', amount=1.0), [10])

    def test_unknown_site_rejected(self):
        net = _GatedMLP()
        with pytest.raises(ValueError, match='site'):
            self._steer(self._bs(net), 'down_proj:middle', Perturbation(kind='drive', amount=1.0))


# ── Array drive amounts never grow the activity ──────────────────────

def _drive(net, amount, layer='0', indices=None):
    return build_pytorch_intervention(net)(StateChange(
        kind='steer', target=Selection(layer=layer, indices=indices),
        perturbation=Perturbation(kind='drive', amount=amount)))


class TestArrayDrive:

    @pytest.mark.parametrize('amount', [torch.arange(3.), torch.arange(3.)[None],
                                        np.arange(3.), torch.tensor(2.), np.float32(2.)])
    def test_broadcastable_amounts_add_in_place(self, amount):
        net = torch.nn.Sequential(torch.nn.Identity())
        x = torch.ones(2, 4, 3)
        _, cleanup = _drive(net, amount)
        try:
            out = net(x)
            assert out.shape == x.shape and out.dtype == x.dtype
            assert torch.equal(out, x + torch.as_tensor(np.asarray(amount), dtype=x.dtype))
        finally:
            cleanup()
        assert torch.equal(net(x), x)

    @pytest.mark.parametrize('shape', [(2, 3), (4,), (1, 1, 3), (2, 1, 3)])
    def test_amounts_that_would_change_the_shape_are_rejected(self, shape):
        net = torch.nn.Sequential(torch.nn.Identity())
        _, cleanup = _drive(net, torch.ones(shape))
        try:
            with pytest.raises(ValueError, match='does not broadcast'):
                net(torch.ones(1, 3))
        finally:
            cleanup()

    def test_numpy_float64_follows_the_activity_dtype(self):
        net = torch.nn.Sequential(torch.nn.Identity())
        direction = np.array([0.1, 0.2, 0.3])
        for dtype in (torch.float32, torch.bfloat16):
            _, cleanup = _drive(net, direction)
            x = torch.ones(2, 3, dtype=dtype)
            out = net(x)
            assert out.dtype == dtype
            assert torch.equal(out, x + torch.from_numpy(direction).to(dtype))
            cleanup()

    def test_caller_edits_after_apply_do_not_change_a_numpy_amount(self):
        net = torch.nn.Sequential(torch.nn.Identity())
        direction = np.ones(3)
        _, cleanup = _drive(net, direction)
        direction[:] = 100.
        assert torch.equal(net(torch.zeros(1, 3)), torch.ones(1, 3))
        cleanup()

    def test_gradients_flow_to_activity_and_to_a_tensor_amount(self):
        net = torch.nn.Sequential(torch.nn.Identity())
        x = torch.ones(2, 3, requires_grad=True)
        _, cleanup = _drive(net, np.arange(3.))
        net(x).sum().backward()
        assert torch.equal(x.grad, torch.ones(2, 3))
        cleanup()
        amount = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        _, cleanup = _drive(net, amount)
        net(torch.ones(2, 3)).sum().backward()
        assert torch.equal(amount.grad, torch.full((3,), 2., dtype=torch.float64))
        cleanup()

    def test_indexed_drive_takes_only_a_scalar(self):
        net = torch.nn.Sequential(torch.nn.Identity())
        with pytest.raises(ValueError, match='scalar amount'):
            _drive(net, np.ones(2), indices=[0, 1])
        assert not net[0]._forward_hooks
        _, cleanup = _drive(net, np.array(2.), indices=[1])  # 0-d is a scalar
        assert torch.equal(net(torch.zeros(1, 3)), torch.tensor([[0., 2., 0.]]))
        cleanup()

    def test_other_amount_types_are_rejected(self):
        with pytest.raises(TypeError, match='drive amount'):
            _drive(torch.nn.Sequential(torch.nn.Identity()), [1., 2., 3.])

    def test_python_scalars_keep_their_arithmetic(self):
        net = torch.nn.Sequential(torch.nn.Identity())
        applied, cleanup = _drive(net, 2)
        x = torch.arange(3)  # an integer activity stays integer with an int amount
        assert torch.equal(net(x[None]), x[None] + 2) and applied.perturbation.amount == 2
        cleanup()


# ── Strict site parser ───────────────────────────────────────────────

from brainscore.model_helpers.selection import split_site


@pytest.mark.parametrize('layer, expected', [
    ('fc1', ('fc1', 'output', None)),
    ('model.layers.14.mlp.down_proj', ('model.layers.14.mlp.down_proj', 'output', None)),
    ('model.layers.14.mlp.down_proj:input', ('model.layers.14.mlp.down_proj', 'input', None)),
    ('0', ('0', 'output', None)), ('0:input', ('0', 'input', None)),
    ('layers.6-t1', ('layers.6', 'output', 1)), ('layers.6-t0:input', ('layers.6', 'input', 0)),
])
def test_split_site_accepts_paths_one_pass_and_one_input_suffix(layer, expected):
    assert split_site(layer) == expected


@pytest.mark.parametrize('layer', ['', ':input', ':', 'fc1:', 'fc1:output', 'fc1:middle:input',
                                   'fc1:input:input', 'fc1::input', 'fc1:Input'])
def test_split_site_rejects_malformed_addresses(layer):
    with pytest.raises(ValueError):
        split_site(layer)


@pytest.mark.parametrize('layer', [':input', 'fc1:middle:input', 'fc1:input:input'])
def test_perturbation_rejects_malformed_sites_before_hooking(layer):
    net = _TwoLayerNet()
    with pytest.raises(ValueError):
        _drive(net, 1.0, layer=layer)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in net.modules())


def test_index_out_of_range_for_the_selected_axis_fails_on_every_device():
    """Flattened-unit indices on a per-axis selection must raise, not be skipped.

    MPS ignores out-of-range indices silently, so the hook checks bounds itself.
    """
    conv = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1))
    apply_fn = build_pytorch_intervention(conv)
    apply_fn(StateChange(kind='ablation', target=Selection(layer='0', indices=[0, 7], axis=-1),
                         perturbation=Perturbation(kind='zero')))
    with pytest.raises(ValueError, match='out of range for axis'):
        conv(torch.ones(1, 1, 3, 3))


class _DictOutput(torch.nn.Module):
    """A module whose output has no leading tensor (a mapping, as a ModelOutput-like part)."""

    def forward(self, x):
        return {'hidden': x * 2}


class _NoneFirst(torch.nn.Module):
    def forward(self, x):
        return (None, x)


class _EmptyTuple(torch.nn.Module):
    def forward(self, x):
        return ()


@pytest.mark.parametrize('module', [_DictOutput(), _NoneFirst(), _EmptyTuple()],
                         ids=['mapping', 'tuple-led-by-none', 'empty-tuple'])
def test_an_intervention_on_an_output_with_no_leading_tensor_raises(module):
    """The change cannot be made; before the repair the output passed unchanged and silently."""
    net = torch.nn.Sequential(module)
    apply_fn = build_pytorch_intervention(net)
    _, cleanup = apply_fn(StateChange(kind='ablation', target=Selection(layer='0'),
                                      perturbation=Perturbation(kind='zero')))
    with pytest.raises(TypeError, match="'0' gives a .*, not a tensor"):
        net(torch.ones(1, 3))
    cleanup()
    net(torch.ones(1, 3))  # the network runs again once the change is undone


def test_ablate_tool_refuses_a_target_without_a_leading_tensor():
    from brainscore.experiments.tools import TorchInstrumentation
    instrumentation = TorchInstrumentation({'part': _DictOutput()})
    with instrumentation.ablate(['part']):
        with pytest.raises(TypeError, match='not a tensor'):
            instrumentation.targets['part'](torch.ones(1, 3))
    assert not instrumentation.targets['part']._forward_hooks


def test_an_intervention_refuses_a_pass_name_with_the_remedy(model_with_ablation):
    bs, _ = model_with_ablation
    with pytest.raises(ValueError, match='every call') as error:
        apply_state_change(bs, StateChange(kind='ablation', target=Selection(layer='fc1-t1'),
                                           perturbation=Perturbation(kind='zero')))
    assert "'fc1'" in str(error.value)


# ── A mapping of roots: a network whose region layers are in two towers ──

class _TwoTowers(torch.nn.Module):
    """A picture tower (``visual.blocks``) whose output goes through a text tower (``text.layers``)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.visual, self.text = torch.nn.Module(), torch.nn.Module()
        self.visual.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(2))
        self.text.layers = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(2))

    def forward(self, x):
        for module in (*self.visual.blocks, *self.text.layers):
            x = torch.tanh(module(x))
        return x


@pytest.mark.parametrize('region', ['IT', 'language_system'])
def test_a_lesion_named_by_a_region_layer_reaches_either_tower_and_its_undo_is_exact(region):
    from brainscore_core.contract import TaskContext
    from brainscore_core.streaming_helpers import stimulus_session
    from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    net = _TwoTowers()
    regions = {'IT': 'blocks.1', 'language_system': 'layers.1'}
    modules = {**dict(net.visual.named_modules()), **dict(net.text.named_modules())}

    def extract(stimuli, layers, **kwargs):
        captured = {}
        hooks = [modules[layer].register_forward_hook(lambda _m, _i, out, layer=layer: captured.update({layer: out}))
                 for layer in layers]
        with torch.no_grad():
            net(torch.arange(4.0 * len(stimuli)).reshape(-1, 4) / 10)
        for hook in hooks:
            hook.remove()
        ids = list(stimuli['stimulus_id'])
        return NeuroidAssembly(torch.cat([captured[layer] for layer in layers], 1).numpy(),
                               dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', ids), 'neuroid_id': ('neuroid', [f'{l}-{i}' for l in layers for i in range(4)]),
            'layer': ('neuroid', [l for l in layers for _ in range(4)])})
    subject = BrainScoreModel('two-towers', model=net, region_layer_map=regions, extractor={'vision': extract},
                              intervention={'lesion': build_pytorch_intervention({'blocks': net.visual.blocks,
                                                                 'layers': net.text.layers})})
    stimuli = StimulusSet({'stimulus_id': ['a', 'b', 'c'], 'image_path': ['a.png', 'b.png', 'c.png']})
    stimuli.identifier = 'two-towers'

    def record():
        session = stimulus_session(stimuli, [f'neural:{r}' for r in regions], TaskContext(task_type='passive'))
        subject.participate(session)
        return {r: session.collect(f'neural:{r}').values for r in regions}

    intact = record()
    applied = apply_state_change(subject, StateChange(
        kind='ablation', target=Selection(layer=regions[region], indices=[0, 1]), perturbation=Perturbation(kind='zero')))
    lesioned = record()
    assert (lesioned[region][:, :2] == 0).all() and np.array_equal(lesioned[region][:, 2:], intact[region][:, 2:])
    assert not np.array_equal(lesioned['language_system'], intact['language_system'])   # downstream of both
    apply_state_change(subject, StateChange(kind='reset', handle_id=applied.handle_id))
    restored = record()
    assert all(np.array_equal(restored[r], intact[r]) for r in regions)


def _counting_part(runs):
    def part(change):
        runs.append(change)
        return (PerturbationApplied(handle_id=str(len(runs)), target=change.target,
                                    perturbation=change.perturbation), lambda: None)
    return part


def test_a_subject_takes_a_change_only_on_the_channels_its_intervention_mapping_names():
    runs = []
    with pytest.raises(TypeError, match='mapping of channel to part'):
        BrainScoreModel('bare-part', region_layer_map={'IT': 'blocks.1'}, intervention=_counting_part(runs))
    subject = BrainScoreModel('lesion-only', region_layer_map={'IT': 'blocks.1'},
                              intervention={'lesion': _counting_part(runs)})
    assert 'lesion' in subject.in_channels
    assert not {'stimulation', 'pharmacological'} & set(subject.in_channels)
    with pytest.raises(ValueError):
        apply_state_change(subject, StateChange(kind='stimulation', target=Selection('blocks.1', [0]),
                                                perturbation=Perturbation(kind='drive', amount=1.0)))
    assert not runs
    apply_state_change(subject, StateChange(kind='ablation', target=Selection('blocks.1', [0]),
                                            perturbation=Perturbation(kind='zero')))
    assert len(runs) == 1


def test_a_target_outside_the_region_layers_is_refused_before_any_forward_call():
    net = _TwoTowers()
    calls = []
    for module in net.modules():
        module.register_forward_pre_hook(lambda *args: calls.append(1))
    subject = BrainScoreModel('two-towers', model=net, region_layer_map={'IT': 'blocks.1'}, intervention={
        'lesion': build_pytorch_intervention({'blocks': net.visual.blocks, 'layers': net.text.layers})})
    # Another layer of the same tower, a layer of the other tower, a name that only starts like the region layer.
    for layer in ('blocks.0', 'layers.1', 'blocks.10'):
        with pytest.raises(ValueError, match='is not one of them'):
            apply_state_change(subject, StateChange(kind='ablation', target=Selection(layer, [0]),
                                                    perturbation=Perturbation(kind='zero')))
    assert not calls
    # The region layer's input and a parameter under it are inside the declaration.
    for change in (StateChange(kind='ablation', target=Selection('blocks.1:input', [0]),
                               perturbation=Perturbation(kind='zero')),
                   StateChange(kind='weights', target=Selection('blocks.1.weight', [0]),
                               perturbation=Perturbation(kind='zero'))):
        assert isinstance(apply_state_change(subject, change), PerturbationApplied)
    subject.reset()


# ── The target rule holds for every target (Contract Rules 7.3, 7.5) ──

@pytest.mark.parametrize('target', [None, Selection(layer=None, indices=[0]), 'blocks.1',
                                    Selection('blocks.1-t0', [0]), Selection('blocks.1.', [0]),
                                    Selection('blocks.1..weight', [0])],
                         ids=['none', 'no-layer', 'not-a-selection', 'call-name', 'trailing-dot', 'empty-part'])
def test_a_missing_or_malformed_target_is_refused_before_the_part_runs(target):
    runs = []
    subject = BrainScoreModel('lesion-only', region_layer_map={'IT': 'blocks.1'},
                              intervention={'lesion': _counting_part(runs)})
    with pytest.raises(ValueError, match='Subject'):
        apply_state_change(subject, StateChange(kind='ablation', target=target,
                                                perturbation=Perturbation(kind='zero')))
    assert not runs


def test_a_region_layer_input_declares_that_input_only():
    from brainscore.selection import CompositeSelector
    runs = []
    subject = BrainScoreModel('input-site', region_layer_map={
        'MLP': 'blocks.1.down:input', 'IT': CompositeSelector((('blocks.2', (0, 1)), ('blocks.3', ())))},
        intervention={'lesion': _counting_part(runs)})
    # The module's output and parameters, and a layer from which the region takes no unit, are not declared.
    for layer in ('blocks.1.down', 'blocks.1.down.weight', 'blocks.3'):
        with pytest.raises(ValueError, match='is not one of them'):
            apply_state_change(subject, StateChange(kind='ablation', target=Selection(layer, [0]),
                                                    perturbation=Perturbation(kind='zero')))
    assert not runs
    for layer in ('blocks.1.down:input', 'blocks.2', 'blocks.2.weight'):
        apply_state_change(subject, StateChange(kind='ablation', target=Selection(layer, [0]),
                                                perturbation=Perturbation(kind='zero')))
    assert len(runs) == 3


def test_an_intervention_channel_comes_only_from_a_part():
    part = _counting_part([])
    for channels in ({'stimulation'}, {'lesion'}):
        with pytest.raises(ValueError, match='intervention='):
            BrainScoreModel('stated', region_layer_map={'IT': 'blocks.1'}, in_channels=channels,
                            intervention={'lesion': part})
    # With no region layer there is no target, so no intervention channel is declared.
    subject = BrainScoreModel('no-regions', intervention={'lesion': part})
    assert 'lesion' not in subject.in_channels and 'perturbation' not in subject.out_channels


@pytest.mark.parametrize('kind, layer', [('weights', 'blocks.1.weight:input'),
                                         ('attention_heads', 'blocks.1:input')])
def test_a_parameter_or_head_change_refuses_an_input_site(kind, layer):
    net = _TwoTowers()
    subject = BrainScoreModel('two-towers', model=net, region_layer_map={'IT': 'blocks.1'}, intervention={
        'lesion': build_pytorch_intervention({'blocks': net.visual.blocks})})
    with pytest.raises(ValueError, match="':input'"):
        apply_state_change(subject, StateChange(kind=kind, target=Selection(layer, [0]),
                                                perturbation=Perturbation(kind='zero')))

"""Build the ``intervention`` part of a PyTorch subject.

Lives in ``unified`` (not ``core``) because it depends on ``torch``.
:func:`build_pytorch_intervention` turns a torch module into an intervention
part that installs a forward hook to zero, scale or drive units at a layer.
A parameter edit (``kind='weights'``) also takes ``'replace'``; attention
heads take ``'zero'``, ``'scale'``, ``'drive'`` or ``'replace'``.
The hook is installed when the subject receives the intervention and removed
when the intervention is undone by its handle, or by ``reset()``. Each change
also has an on/off switch, so a readout can be fitted on the intact network
(``readout_fit='intact'``) while every change stays in place.

Usage::

    from brainscore import BrainScoreModel
    from brainscore.model_helpers.intervention import build_pytorch_intervention
    from brainscore_core import Perturbation, Selection, StateChange
    from brainscore_core.streaming_helpers import apply_state_change

    subject = BrainScoreModel(
        identifier='clip-with-ablation',
        model=clip_model,
        ...,
        intervention={'lesion': build_pytorch_intervention(clip_model)},
    )

    # Apply: zero units 0-99 at the last text-encoder block
    applied = apply_state_change(subject, StateChange(
        kind='ablation',
        target=Selection(layer='text_model.encoder.layers.11',
                         indices=list(range(100))),
        perturbation=Perturbation(kind='zero'),
    ))

    # ... run a session here and measure the changed subject ...

    # Undo this intervention only; subject.reset() undoes all of them.
    apply_state_change(subject, StateChange(kind='reset', handle_id=applied.handle_id))
"""

from collections.abc import Mapping
from typing import Any, Callable, Tuple
import dataclasses
import uuid
import weakref

import numpy as np

from brainscore.model_helpers.sites import split_site
from brainscore_core.events import Perturbation, PerturbationApplied, Selection, StateChange

__all__ = ['build_pytorch_intervention']

# The catalog's intervention input channels; the target is in the payload (rule 3.1).
INTERVENTION_CHANNELS = ('lesion', 'stimulation', 'pharmacological')

# The on/off switch of each change made here, keyed by its cleanup: switch(False)
# makes the network intact and switch(True) makes the change again. The change
# stays installed, so its hook keeps its place among the other hooks of the
# network, and its handle and cleanup stay the same.
_SWITCHES = weakref.WeakKeyDictionary()

# The kinds an activation change takes, and the kinds a head change takes.
_ACTIVATION_KINDS = ('zero', 'scale', 'drive')
_HEAD_KINDS = ('zero', 'scale', 'drive', 'replace')


def _put(tensor: Any, axis: int, index: Any, values: Any) -> None:
    """``tensor.index_copy_(axis, index, values)`` by indexed assignment: the Apple GPU (mps)
    has no index_copy. ``axis`` may be negative. A tensor of rank zero (a scalar parameter, whose
    index the caller's index_select has checked) takes ``values`` whole, as index_copy_ did."""
    if tensor.dim() == 0:
        tensor.copy_(values.reshape(()))
        return
    position = [slice(None)] * tensor.dim()
    position[axis] = index
    tensor[tuple(position)] = values


def _checked_indices(indices: Any, size: int, where: str, noun: str = 'indices') -> list:
    """``indices`` as a list of integers in ``0 .. size - 1``, else a ValueError that names
    ``where`` (the parameter or module and its axis), the size, the wrong numbers and the
    permitted range. It reads no tensor, so the answer is the same on every device."""
    import operator
    numbers = []
    for i in indices:
        try:
            numbers.append(operator.index(i))   # an int or a NumPy integer; not a float or a str
        except TypeError:
            raise ValueError(f"Selection.indices must be integers; got {i!r} ({type(i).__name__}) "
                             f"for {where}.") from None
    wrong = [i for i in numbers if not 0 <= i < size]
    if wrong:
        permitted = f"0 to {size - 1}" if size else "none: the axis is empty"
        raise ValueError(f"Selection {noun} {wrong} are out of range for {where} (size {size}); "
                         f"the permitted {noun} are {permitted}. Nothing was changed.")
    return numbers


def _hooked(module, hook, site: str) -> Callable[[], None]:
    """Install ``hook`` on ``module`` behind a switch; return its cleanup.

    ``site == 'input'`` installs a forward pre-hook, otherwise a forward hook.
    While the switch is off, the hook returns None and leaves the value as it is.
    """
    on = [True]

    def gated(*args):
        return hook(*args) if on[0] else None
    handle = (module.register_forward_pre_hook(gated) if site == 'input'
              else module.register_forward_hook(gated))

    def cleanup() -> None:
        handle.remove()
    _SWITCHES[cleanup] = lambda active: on.__setitem__(0, active)
    return cleanup


def build_pytorch_intervention(model: Any) -> Callable:
    """Build an ``intervention`` part that changes units via a torch forward hook.

    The returned closure understands these perturbation kinds:

    - ``'zero'``: zero out the selected units (or the entire layer if
      ``indices`` is None).
    - ``'scale'``: multiply the selected units by ``perturbation.scale``.
    - ``'drive'``: add ``perturbation.amount``. A Python number is added
      as is. A NumPy array or torch tensor is cast to the activity's dtype
      and device first. With ``indices=None`` the array may be a vector, e.g.
      a residual-space direction, but it must broadcast to exactly the
      activity's shape: it never adds batch, token or feature dimensions.
      With ``indices`` set, the amount must be a scalar (a number or a
      zero-dimensional array).

    Two more kinds reach beyond activations, both undone exactly:

    - ``kind='weights'``: edit a parameter. ``target.layer`` is its path
      (``'layers.3.mlp.down_proj.weight'``); ``indices`` pick slices along
      ``axis``, counted from the end (-1 columns, -2 rows). The parameter's
      value before its first edit is kept; the active edits are applied to it
      in the order they came, so undoing one keeps the others and ``reset()``
      gives back that value exactly.
    - ``kind='attention_heads'``: silence or scale heads of an attention module
      (``target.layer``; ``indices`` are head numbers) by editing each head's
      slice of the input to its output projection. Heads take the kinds
      ``'zero'``, ``'scale'``, ``'drive'`` and ``'replace'``; ``'replace'``
      needs ``perturbation.replacement``.

    For both, an index or a head number out of range, or an axis that the
    parameter does not have, is refused before any change, with the same text
    on every device. Negative indices and negative head numbers are refused:
    count from 0. The heads are counted in the width that the projection gets:
    its ``in_features`` when it has one, else the width of its input, checked in
    the hook before any edit.

    For ``kind='ablation'`` (the canonical case), the hook is installed on
    the layer named by ``state_change.target.layer``. The layer path is
    resolved by ``getattr``-walking the model: ``'a.b.c'`` becomes
    ``getattr(getattr(getattr(model, 'a'), 'b'), 'c')``. Standard PyTorch
    ``Module.named_modules()`` paths work directly.

    The hook modifies the layer's forward output, so downstream layers see
    the lesioned activations. Suffix the layer with ``':input'`` (e.g.
    ``'model.layers.14.mlp.down_proj:input'``) to modify the layer's first
    input instead (a forward pre-hook) -- needed for values computed inline
    that no module outputs, such as the gated MLP activation entering a
    transformer's ``down_proj``. Recording accepts the same suffix. For multi-tensor
    outputs (some attention layers return tuples), the hook ablates the
    first element and leaves the rest untouched — adequate for typical
    transformer blocks.

    :param model: The torch ``nn.Module`` whose layers will be changed, or a mapping of
        root names to modules (for a network whose region layers are in two towers): a path
        then starts with a root name, so ``{'blocks': visual.blocks, 'layers': text.layers}``
        reaches ``'blocks.31'`` and ``'layers.20'``. The modules are shared, not copied, so
        recording and generation see the change.
    :returns: An intervention part for ``BrainScoreModel(intervention=...)``.
    """
    import torch  # local import: keeps this module's import-time cheap
    if isinstance(model, Mapping):
        model = torch.nn.ModuleDict(model)
    # Each edited parameter: its value before its first active edit, and its
    # active edits in the order they were applied. The parameter is always that
    # value with the edits that are switched on applied in order, so undoing one
    # edit keeps the others, also where their slices overlap.
    edited = {}     # id(parameter) -> (parameter, base, [edit, ...])

    def intervention(
        state_change: StateChange,
    ) -> Tuple[PerturbationApplied, Callable[[], None]]:
        if state_change.target is None or state_change.perturbation is None:
            raise ValueError(
                f"StateChange(kind={state_change.kind!r}) for "
                f"build_pytorch_intervention requires both target and "
                f"perturbation to be set."
            )
        path, site, call = split_site(state_change.target.layer)
        if call is not None:
            raise ValueError(
                f"An intervention on {state_change.target.layer!r} acts on every call of the module, "
                f"and a layer name with '-t<n>' names one call; name the module as {path!r}.")
        if state_change.kind in ('weights', 'attention_heads'):
            if site == 'input':
                raise ValueError(
                    f"StateChange(kind={state_change.kind!r}) names a parameter or an attention module, "
                    f"and ':input' in {state_change.target.layer!r} names an activation; change it with "
                    f"kind='ablation' or 'stimulation'.")
            if state_change.kind == 'weights':
                return _change_weights(model, edited, state_change)
            return _change_heads(model, state_change)
        if state_change.perturbation.kind not in _ACTIVATION_KINDS:
            raise ValueError(
                f"Perturbation(kind={state_change.perturbation.kind!r}) cannot change the activity of "
                f"{state_change.target.layer!r}: an activation change takes 'zero', 'scale' or 'drive' "
                "('replace' edits a parameter with StateChange(kind='weights')).")
        layer = _resolve_layer(model, path)
        perturbation = _normalized(state_change)
        # Validate indices at apply-time, not cryptically mid-forward-pass.
        if state_change.target.indices is not None:
            _check_activation_indices(state_change, layer, site)
        cleanup = _hooked(layer, _activation_hook(state_change.target, perturbation), site)
        applied = PerturbationApplied(
            handle_id=str(uuid.uuid4()),
            target=state_change.target,
            perturbation=state_change.perturbation,
        )
        return applied, cleanup

    return intervention


def _resolve_layer(model, layer_path: str):
    """The module at ``layer_path`` in ``model``: each part is an attribute or, when a number, an index."""
    layer = model
    for part in layer_path.split('.'):
        try:
            idx = int(part)
            layer = layer[idx]
        except (ValueError, TypeError):
            if not hasattr(layer, part):
                raise AttributeError(
                    f"Cannot resolve layer path {layer_path!r} on model "
                    f"{type(model).__name__}: missing attribute {part!r} "
                    f"on {type(layer).__name__}."
                )
            layer = getattr(layer, part)
    return layer


def _check_activation_indices(state_change: StateChange, layer, site: str) -> None:
    """Refuse indices of an activation change that are not integers, are negative, or are out of
    range for a layer that states its width on the last axis."""
    import operator
    norm = []
    for i in state_change.target.indices:
        try:
            ii = operator.index(i)  # accepts int + numpy ints, rejects float/str
        except TypeError:
            raise ValueError(
                f"Selection.indices must be integers, got {i!r} "
                f"({type(i).__name__})."
            )
        if ii < 0:
            raise ValueError(
                f"Selection.indices must be non-negative, got {ii}."
            )
        norm.append(ii)
    # Index perturbation targets the LAST output axis: the feature axis
    # for Linear and (N, L, D) transformer-block outputs. It is NOT the
    # channel axis for conv (out_channels is axis 1, not last), so we do
    # not range-check conv here — a conv channel index would otherwise be
    # validated against the wrong axis. Layers with no last-axis width
    # attr are validated at forward time.
    width = 'in_features' if site == 'input' else 'out_features'
    n_units = (getattr(layer, width, None)
               if state_change.target.axis == -1 else None)
    if n_units is not None and norm and max(norm) >= n_units:
        raise ValueError(
            f"Selection index {max(norm)} is out of range for layer "
            f"'{state_change.target.layer}' with {n_units} units "
            f"(valid 0..{n_units - 1})."
        )


def _activation_hook(selection: Selection, perturbation: Perturbation):
    """The forward hook (or, for an ``':input'`` site, the pre-hook) that returns the changed activity."""
    import torch
    indices = selection.indices
    kind = perturbation.kind
    scale = perturbation.scale
    amount = perturbation.amount

    def _amount_like(tensor):
        if not isinstance(amount, torch.Tensor):
            return amount  # a Python number: unchanged scalar arithmetic
        value = amount.to(device=tensor.device, dtype=tensor.dtype)
        try:
            fits = torch.broadcast_shapes(value.shape, tensor.shape) == tensor.shape
        except RuntimeError:
            fits = False
        if not fits:
            raise ValueError(
                f"drive amount of shape {tuple(value.shape)} does not broadcast to "
                f"the activity's shape {tuple(tensor.shape)} without changing it.")
        return value

    def pre_hook(_module, args):
        # site='input': perturb the first positional input, e.g. the gated
        # MLP activation entering down_proj, which no module outputs.
        return (_apply(args[0]), *args[1:])

    def hook(_module, _inputs, output):
        # Some layers return tuples (e.g., MultiheadAttention).
        # We modify the leading tensor only; the rest pass through.
        if isinstance(output, tuple) and output:
            head, *rest = output
            head = _apply(head)
            return (head, *rest)
        return _apply(output)

    def _apply(tensor):
        """The changed copy of ``tensor``; the tensor itself is not changed."""
        if not isinstance(tensor, torch.Tensor):
            # The change would not be made and nothing would say so.
            raise TypeError(
                f"'{selection.layer}' gives a {type(tensor).__name__}, not a tensor: an "
                f"intervention changes a tensor or the leading tensor of a tuple. Select "
                f"a module whose output (or ':input' first argument) is a tensor.")
        from brainscore.model_helpers.sites import selection_view
        view, axis = selection_view(tensor, selection)
        if indices is None:
            # ablate the whole layer
            if kind == 'zero':
                return torch.zeros_like(tensor)
            elif kind == 'scale':
                return tensor * scale
            elif kind == 'drive':
                return tensor + _amount_like(tensor)
            raise ValueError(f"Unknown perturbation kind {kind!r}")
        # Use the same coordinates as recording; never reinterpret indices.
        # Some devices (MPS) silently ignore out-of-range indices; fail everywhere.
        if max(indices) >= view.shape[axis]:
            raise ValueError(
                f"Selection index {max(indices)} is out of range for axis {axis} of "
                f"'{selection.layer}' (size {view.shape[axis]}); check the selection's "
                f"axis and expected_shape match how its units were recorded.")
        modified = view.clone()
        idx = torch.tensor(indices, dtype=torch.long, device=tensor.device)
        if kind == 'zero':
            modified.index_fill_(axis, idx, 0)
        elif kind == 'scale':
            vals = modified.index_select(axis, idx) * scale
            _put(modified, axis, idx, vals)
        elif kind == 'drive':
            vals = modified.index_select(axis, idx) + _amount_like(tensor)
            _put(modified, axis, idx, vals)
        else:
            raise ValueError(f"Unknown perturbation kind {kind!r}")
        return modified.reshape(tensor.shape)

    return pre_hook if split_site(selection.layer)[1] == 'input' else hook


def _normalized(state_change: StateChange) -> Perturbation:
    """The perturbation with a drive amount as a tensor, refused when it is not a number or an array."""
    import torch
    # Arrays become tensors once, here, so a NumPy amount neither promotes
    # the activity's dtype nor breaks gradients or devices at forward time.
    perturbation = state_change.perturbation
    amount = perturbation.amount
    if perturbation.kind != 'drive' or isinstance(amount, (int, float)):
        return perturbation
    if isinstance(amount, (np.ndarray, np.generic)):
        amount = torch.tensor(np.asarray(amount))  # a copy: later edits do not leak in
    elif not isinstance(amount, torch.Tensor):
        raise TypeError(
            f"drive amount must be a number, NumPy array or torch tensor; "
            f"got {type(amount).__name__}.")
    if state_change.target.indices is not None and amount.ndim != 0:
        raise ValueError(
            "drive with Selection.indices takes a scalar amount; a vector amount "
            "is only supported for the whole layer (indices=None).")
    return dataclasses.replace(perturbation, amount=amount)


def _apply_in_place(tensor, perturbation):
    """The perturbation's effect on a tensor (or a slice of one), in place."""
    import torch
    if perturbation.kind == 'zero':
        tensor.zero_()
    elif perturbation.kind == 'scale':
        tensor.mul_(perturbation.scale)
    elif perturbation.kind == 'drive':
        tensor.add_(torch.as_tensor(perturbation.amount, dtype=tensor.dtype, device=tensor.device))
    elif perturbation.kind == 'replace':
        tensor.copy_(torch.as_tensor(perturbation.replacement, dtype=tensor.dtype, device=tensor.device))
    else:
        raise ValueError(f"Unknown perturbation kind {perturbation.kind!r}")


def _compose(edited, key):
    """The parameter of ``key`` set to its base value with its switched-on edits applied in order."""
    import torch
    parameter, base, edits = edited[key]
    with torch.no_grad():
        parameter.data.copy_(base)
        for edit in edits:
            if edit['on']:
                edit['write'](parameter)


def _forget_or_compose(edited, key):
    """After an edit leaves: the base again when none is left, else the rest composed."""
    _compose(edited, key)
    if not edited[key][2]:
        del edited[key]


def _change_weights(model, edited, state_change):
    """Edit a parameter: ``target.layer`` is its path (``'layers.3.mlp.down_proj.weight'``),
    ``indices`` pick slices along ``axis``, counted from the end (-1: columns,
    -2: rows of a matrix). Undo removes this edit and keeps the others."""
    import torch
    module_path, _, name = state_change.target.layer.rpartition('.')
    module = _resolve_layer(model, module_path) if module_path else model
    parameter = getattr(module, name, None)
    if not isinstance(parameter, torch.nn.Parameter):
        raise ValueError(f"{state_change.target.layer!r} is not a parameter of the model.")
    indices, axis = state_change.target.indices, state_change.target.axis
    perturbation = state_change.perturbation
    if indices is not None:
        # Checked here, before any change: torch refuses a wrong index on the CPU with a
        # bare IndexError, and on the Apple GPU (mps) it writes wrong elements silently.
        # A scalar parameter has one element on its only axis, -1.
        rank = parameter.dim()
        axes = list(range(-max(rank, 1), 0)) + list(range(1, rank))
        if axis is not None and axis not in axes:
            raise ValueError(
                f"Selection axis {axis} is not an axis of {state_change.target.layer!r} (shape "
                f"{tuple(parameter.shape)}); the permitted axes are {axes}, counted from the end "
                "when negative, or None for the last axis. Nothing was changed.")
        dim = rank - 1 if axis in (None, -1) else axis
        size = parameter.shape[dim] if rank else 1
        indices = _checked_indices(indices, size,
                                   f"axis {-1 if axis is None else axis} of {state_change.target.layer!r}")

    def write(parameter):
        if indices is None:
            _apply_in_place(parameter.data, perturbation)
        else:
            index = torch.tensor(indices, device=parameter.device)
            part = parameter.data.index_select(dim, index)
            _apply_in_place(part, perturbation)
            _put(parameter.data, dim, index, part)

    key = id(parameter)
    if key not in edited:
        edited[key] = (parameter, parameter.detach().clone(), [])
    edit = {'write': write, 'on': True}
    edited[key][2].append(edit)
    try:
        _compose(edited, key)
    except BaseException:
        edited[key][2].remove(edit)
        _forget_or_compose(edited, key)
        raise

    def cleanup():
        edited[key][2].remove(edit)
        _forget_or_compose(edited, key)

    def switch(active):
        edit['on'] = active
        _compose(edited, key)
    _SWITCHES[cleanup] = switch
    return PerturbationApplied(handle_id=str(uuid.uuid4()), target=state_change.target,
                               perturbation=state_change.perturbation), cleanup


def _change_heads(model, state_change):
    """Silence or scale attention heads: ``target.layer`` is the attention module,
    ``indices`` the heads. Edits each head's slice of the output projection's input."""
    if state_change.perturbation.kind not in _HEAD_KINDS:
        raise ValueError(
            f"Perturbation(kind={state_change.perturbation.kind!r}) cannot change attention heads: "
            "kind='attention_heads' takes 'zero', 'scale', 'drive' or 'replace'.")
    attention = _resolve_layer(model, state_change.target.layer)
    head_dim = getattr(attention, 'head_dim', None)
    projection = getattr(attention, 'o_proj', None) or getattr(attention, 'out_proj', None)
    if head_dim is None or projection is None:
        raise ValueError(f"{state_change.target.layer!r} needs head_dim and an o_proj or out_proj "
                         "to edit heads; target the projection's input with kind='ablation' instead.")
    heads = list(state_change.target.indices or ())
    if not heads:
        raise ValueError("kind='attention_heads' needs Selection.indices: the heads to change.")
    # A head number out of range gives an empty or a wrong slice, which changes nothing or
    # the wrong columns silently. The heads are counted in the width that the projection gets.
    width = getattr(projection, 'in_features', None)
    where = f"the head axis of {state_change.target.layer!r}"
    if width:
        heads = _checked_indices(heads, width // head_dim, where, 'head numbers')

    def hook(_module, args):
        if not width:           # the width is known only from the input
            _checked_indices(heads, args[0].shape[-1] // head_dim, where, 'head numbers')
        hidden = args[0].clone()
        for head in heads:
            _apply_in_place(hidden[..., head * head_dim:(head + 1) * head_dim], state_change.perturbation)
        return (hidden, *args[1:])
    return PerturbationApplied(handle_id=str(uuid.uuid4()), target=state_change.target,
                               perturbation=state_change.perturbation), _hooked(projection, hook, 'input')

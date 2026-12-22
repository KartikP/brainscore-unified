"""The steps the capabilities of BrainScoreModel call: ``record`` and ``act``.

``record`` records the regions that the recording request set from a stimulus
table; ``act`` asks the policy for one closed-loop step. A capability calls
them directly, and ``BrainScoreModel.process`` calls ``act``; nothing here selects a
part. The extractor for an input is chosen by ``extractor_keys``, except
that when a table brings two or more input types and every one of them is an
input of a fused (tuple-key) extractor, ``fused_for`` picks that extractor
for all requested layers (the fused extractor need not get all its inputs).
"""

from collections.abc import Mapping
from contextlib import contextmanager
from functools import partial
from typing import List, Set
from copy import deepcopy
import warnings

from brainscore_core.compatibility import ExecutionNotFeasibleError
from brainscore_core.extraction_cache import activation_cache_disabled
from brainscore_core.io_catalog import (
    BOTH, INPUT, MODALITY_TO_INPUT_CHANNEL, canonical_modality, column_channel, get, has, stimulus_columns,
)
from brainscore_core.streaming import parse_channel
import numpy as np
import pandas as pd
import xarray as xr
from brainscore.model_helpers.sites import split_site
from . import parts


def fused_for(owner, detected):
    """The first fused extractor whose inputs include every detected input type
    (two or more detected), if one is registered. Its other inputs may be absent."""
    if len(detected) < 2:
        return None
    for types, extractor in owner._fused_extractors:
        if set(detected) <= types:
            return extractor
    return None


def extractor_for(owner, modality: str, stimuli, layers=()):
    """The extractor that records ``layers`` of ``modality`` from ``stimuli``, or None.

    ``stimuli`` is a stimulus table, or None for a policy step (no columns). The choice is
    the first of ``extractor_keys`` for the input channels of its columns.
    """
    columns = getattr(stimuli, 'columns', None)
    channels = (None if columns is None else
                {column_channel(column) for column in columns} - {None})
    keys = extractor_keys(owner, modality, layers, channels)
    return owner._extractors[keys[0]] if keys else None


def extractor_keys(owner, modality, layers=(), channels=None) -> List[str]:
    """The extractor keys that can record ``layers`` of ``modality``, best first.

    The resolver of declarations, pre-flight and the run, except for a fused
    extractor: when a table brings two or more input types that are all inputs
    of a fused extractor, ``fused_for`` picks it for every requested layer, and
    that choice can differ from this one. A key serves
    ``modality`` when it is of its input family (``vision`` and ``video`` both
    serve ``vision``; every key when ``modality`` is None), and it can record
    when its extractor has all of ``layers`` (an extractor without
    ``layer_names()`` cannot list its layers, so it is taken to have them).
    With an image and a video extractor, ``channels`` are the input channels
    supplied: only the extractors for them remain, the video one first when
    clips are supplied, else the image one first. ``channels`` None (no
    table) keeps both, the image one first.
    """
    family = [key for key in owner._extractors if modality is None
              or canonical_modality(key) == canonical_modality(modality)]
    bases = {split_site(path)[0] for path in layers}

    def has_layers(extractor):
        try:
            layer_names = extractor.layer_names
        except AttributeError:
            return True
        return bases <= set(layer_names())

    keys = [key for key in family if has_layers(owner._extractors[key])]
    channel = lambda key: MODALITY_TO_INPUT_CHANNEL.get(key, key)
    forms = {channel(key) for key in family
             if canonical_modality(key) == 'vision'}
    if len(forms) > 1:
        if channels is not None:
            keys = [key for key in keys
                    if canonical_modality(key) != 'vision' or channel(key) in channels]
        first = 'vision:video' if channels is not None and 'vision:video' in channels else 'vision:image'
        keys.sort(key=lambda key: channel(key) != first)
    return keys


def normalize_extractors(owner, extractor):
    """The ``extractor`` argument as a modality -> extractor mapping.

    A fused extractor is registered under every input type it takes at once,
    ``{('vision', 'text'): fused}``. It also serves each type alone unless a
    single-type extractor is registered for it.
    """

    if extractor is None:
        return {}
    if not isinstance(extractor, Mapping):
        raise TypeError(
            'extractor must be a mapping {modality: extractor}; the keys declare '
            'the inputs, for example extractor={"vision": wrapper}.')
    owner._fused_extractors = [
        (frozenset(canonical_modality(m) for m in key), value)
        for key, value in extractor.items() if isinstance(key, tuple)]
    extractors = {}
    # The raw key names stay: ``video`` declares ``vision:video``. Dispatch
    # canonicalizes when it looks an extractor up.
    for key, value in extractor.items():
        if isinstance(key, tuple):
            for modality in key:
                extractors.setdefault(modality, value)
    extractors.update({key: value for key, value in extractor.items()
                       if not isinstance(key, tuple)})
    if any(not callable(value) for value in extractors.values()):
        raise TypeError(
            'Every extractor must be callable as extractor(stimuli, layers=...). '
            'Check the values passed in extractor={modality: extractor}.')
    for key, value in extractors.items():
        _check_input_key(key)
    return extractors


def _check_input_key(key) -> None:
    """Refuse an extractor key that is no input type: the model would declare an input that no benchmark sends."""
    if key in MODALITY_TO_INPUT_CHANNEL:
        return
    if isinstance(key, str) and ':' not in key and has(key) and get(key).direction in (INPUT, BOTH):
        return                          # an input family of its own (register_channel)
    channel = column_channel(key) or key
    meant = [name for name, of in MODALITY_TO_INPUT_CHANNEL.items() if of == channel]
    raise ValueError(
        f'extractor={{{key!r}: ...}}: {key!r} is not an input type.' + (f' Use {meant[0]!r}.' if meant else '')
        + " The keys are 'vision' (images), 'video' (clips), 'text', 'audio', a tuple of them for one network that "
        'takes several, or an input channel that you registered with register_channel() (from '
        'brainscore_core.io_catalog) before you build the model.')


@contextmanager
def one_call_per_extractor(model, stimuli, plan):
    """Inside, the first request to an extractor in ``plan``
    (``[(extractor, layers), ...]``) on ``stimuli`` runs all its listed layers
    once, and each request of those layers gets its part of that output
    (``_SharedCall``). The caller lists only extractors that declare
    ``independent_layers``. Every other request runs as before."""
    previous = model._shared_calls
    model._shared_calls = (stimuli, {id(extractor): _SharedCall(extractor, layers)
                                     for extractor, layers in plan})
    try:
        yield
    finally:
        model._shared_calls = previous


def record(model, stimuli, multi_modality: bool = False, check_only: bool = False):
    """The activity of the regions the recording request set, for a stimulus table.

    The one step that records from the extractors: the neural capability,
    and the readout call it. Without ``multi_modality`` one input
    modality is read (the one the recorded regions name, else the first in
    ``_MODALITY_PRIORITY``); with it, every detected one, concatenated along
    ``neuroid`` with a ``modality`` coordinate. Several recording time bins
    repeat a static response across the bins, as legacy vision models do.
    ``check_only`` makes the dispatch refusals of the recording and calls no
    extractor: a session's plan checks every region before the first pass. In
    that check, a missing input and an extractor that cannot record the
    region are ``ExecutionNotFeasibleError`` (Status terms); a direct call
    keeps ``ValueError`` and ``NotImplementedError`` with the same messages.
    """
    if not model._input_keys:
        raise TypeError(f"Subject '{model.identifier}' declares no input, so it cannot take "
                        f"{type(stimuli).__name__}.")
    if check_only:
        _record(model, stimuli, multi_modality, check_only=True)
        return None
    output = _record(model, stimuli, multi_modality)
    time_bins = model._recording_request.time_bins
    if time_bins is not None and len(time_bins) > 1:
        from brainscore_core.legacy_facade import repeat_over_time_bins
        output = repeat_over_time_bins(output, time_bins)
    return output


def _record(model, stimuli, multi_modality, check_only=False):
    request = model._recording_request
    detected = detect_modalities(model, stimuli)
    if not detected:
        columns = {key: sorted(c for c, channel in stimulus_columns().items()
                               if channel == MODALITY_TO_INPUT_CHANNEL.get(key, key))
                   for key in (*MODALITY_TO_INPUT_CHANNEL, *sorted(model._input_keys - set(MODALITY_TO_INPUT_CHANNEL)))}
        accepted = {key: names for key, names in columns.items() if key in model._input_keys}
        others = {key: names for key, names in columns.items() if key not in model._input_keys}
        raise ValueError(
            f"No column in this stimulus set says what kind of input it holds "
            f"(columns present: {list(stimuli.columns)}; a column of an input that this subject does not take "
            f"was removed before this list was made). Add one column per input "
            f"this subject takes; each row holds the input itself or its file path, "
            f"for example stimuli['image_path'] = [...] for images. Columns this "
            f"subject reads, by its extractor key: {accepted}. If your table has one of the other input columns, the "
            f"model needs an extractor under the key of that column: {others}. "
            f"A stimulus_paths dict alone is not enough: the column names the input type."
        )

    layers = request.current_layers()
    modality = pick_modality(model, detected)
    requested_modalities = {canonical_modality(model._region_modality_map[r])
                            for r in request.recording_regions if r in model._region_modality_map}
    missing = requested_modalities - detected
    if missing:
        raise (ExecutionNotFeasibleError if check_only else ValueError)(
            f'Recording targets require missing input modalities: {sorted(missing)}.')
    if len(requested_modalities) == 1:
        modality = next(iter(requested_modalities))
    elif len(requested_modalities) > 1 and not multi_modality:
        raise ValueError('Recording targets span modalities; pass multi_modality=True.')

    # With regions mapped but none recorded, no region was requested.
    # Only the modalities that run are checked, so a plain callable on the
    # selected input is not refused because another tower is layer-aware.
    will_run = detected if (multi_modality and len(detected) > 1) else {modality}
    if (not layers and model._region_layer_map_dict
            and not request.composite_recording
            and any(supports_layer_extraction(model, m) for m in will_run)):
        raise ValueError(
            f"Subject '{model.identifier}' records no region: request a "
            f"neural channel in the session, for example "
            f"stimulus_session(stimuli, ['neural:IT']). Without one the "
            f"recording has 0 neuroids. Known regions: "
            f"{sorted(model._region_layer_map_dict.keys())}."
        )

    if (multi_modality or fused_for(model, detected) is not None) and len(detected) > 1:
        return extract_modalities(model, stimuli, detected, layers, check_only)
    if not multi_modality and len(detected) > 1 and not check_only:
        warnings.warn(
            f"Stimulus set contains multiple supported modalities "
            f"{sorted(detected)} for subject '{model.identifier}'. "
            f"Default process(..., multi_modality=False) will use "
            f"'{modality}' via recording-target routing or the modality order. Pass "
            f"multi_modality=True to extract all supported modalities, "
            f"or provide stimulus columns for only the modality you want.",
            UserWarning,
            stacklevel=3,
        )
    if request.composite_recording and supports_layer_extraction(model, modality):
        return request.process_composite_regions(stimuli, modality, check_only)
    layers = request.filter_layers_for_modality(layers, modality)
    if check_only:
        extractor_or_refuse(model, stimuli, modality, layers, in_session=True)
        return None
    assembly = extract_for_modality(model, stimuli, modality, layers)
    if request.is_multi_region and supports_layer_extraction(model, modality):
        assembly = request.tag_neuroids_with_regions(assembly, modality)
    return assembly


def act(model, row):
    """The policy's outputs for one closed-loop step.

    A step is a row: a mapping of channel -> payload (a message from another
    agent is a ``text`` entry, with the sender in the event meta). The policy
    returns a mapping of output channel -> payload, for example
    ``{'motor': action}``; it needs no Brain-Score import. Device payloads are
    checked by their harness (``brainscore.harnesses.robotics``), not here.
    """
    if model._policy is None:
        raise NotImplementedError(
            f"Subject '{model.identifier}' has no policy. Closed-loop evaluation "
            f"requires BrainScoreModel(policy=...), a callable "
            f"policy(row) -> {{output channel: payload}}."
        )
    log = parts.active()
    if log is not None:
        log.calling = id(model._policy)    # settings stated inside the call are the noted policy's
    try:
        outputs = model._policy(row)
    finally:
        if log is not None:
            log.calling = None
    if isinstance(outputs, Mapping):
        parts.note('policy', model._policy, serves=list(outputs))   # the channels it answered
    if not isinstance(outputs, Mapping):
        raise TypeError(
            f"Subject '{model.identifier}' policy returned {type(outputs).__name__}; "
            f"expected a mapping of output channel -> payload, for example "
            f"{{'motor': action}}."
        )
    return outputs


def _declares(model, modality: str) -> bool:
    """Whether a declared input key is ``modality`` or canonicalizes to it
    (a ``video`` key is temporal vision)."""
    keys = model._input_keys
    return modality in keys or any(canonical_modality(key) == modality for key in keys)


def detect_modalities(model, stimuli) -> Set[str]:
    """Declared input modalities whose columns appear in ``stimuli``."""
    detected: Set[str] = set()
    for col in stimuli.columns:
        channel = column_channel(col)
        if channel is None:
            continue
        # The channel family is the modality: vision:image and vision:video are vision.
        modality = canonical_modality(parse_channel(channel)[0])
        if _declares(model, modality):
            detected.add(modality)
    return detected


def pick_modality(model, detected: Set[str]) -> str:
    for m in model._MODALITY_PRIORITY:
        if m in detected:
            return m
    return sorted(detected)[0]


def supports_layer_extraction(model, modality: str) -> bool:
    return any(canonical_modality(key) == canonical_modality(modality)
               for key in model._extractors)


def extract_for_modality(model, stimuli, modality: str, layers: List[str]):
    """Call the extractor for ``modality`` and the form of ``stimuli``."""
    return _extract(model, stimuli, extractor_or_refuse(model, stimuli, modality, layers), layers)


def call_extractor(extractor, stimuli, layers):
    """The one place where the model receives a result from an extractor: its values in C order.

    An extractor with its own store (the legacy vision ``PytorchWrapper``) returns
    stored activations in another memory layout than computed ones, and later
    reductions round by the layout; ``c_order`` makes the store-on result equal
    the store-off result bit for bit, and leaves a C-ordered result as it is.
    """
    from brainscore.model_helpers.extractors import c_order
    parts.note('extractor', extractor, layers)    # it runs: listed for the outputs being served
    try:
        result = extractor(stimuli, layers=layers)
    except TypeError as error:
        if not _takes_no_layers(error):
            raise
        raise TypeError(
            f'the extractor {type(extractor).__name__} does not take layers: an extractor is called as '
            f'extractor(stimuli, layers=[...]) and returns the activity of those layers. If it is a network, wrap it, '
            f"for example extractor={{'vision': PytorchWrapper(identifier=..., model=network, preprocessing=...)}} "
            f'(docs/class_map.md lists the wrapper of each input type), and give the network itself as model=.') from error
    return c_order(result)


def _takes_no_layers(error) -> bool:
    """Whether the call of the extractor itself, and no call inside it, refused the argument ``layers``. A network and an
    extractor that is a torch module look the same before this call: no code finds an ability by a class check."""
    if "unexpected keyword argument 'layers'" not in str(error):
        return False
    inside = error.__traceback__.tb_next        # the frames below call_extractor: none, or those of Module.__call__
    while inside is not None and inside.tb_frame.f_globals.get('__name__') == 'torch.nn.modules.module':
        inside = inside.tb_next
    return inside is None


def _extract(model, stimuli, extractor, layers: List[str]):
    """Call ``extractor``, or its share of the session's call on ``stimuli`` (``one_call_per_extractor``).

    The one path of every recording from a table, a fused extractor's too.
    An intervention is a forward hook the activation cache key does not see,
    so the cache is bypassed while any intervention is active.
    """
    shared = model._shared_calls
    call = (shared[1].get(id(extractor))
            if shared is not None and shared[0] is stimuli else None)
    if call is None:
        call = partial(call_extractor, extractor)
    if model._interventions.active_interventions:
        with activation_cache_disabled():
            return call(stimuli, layers)
    return call(stimuli, layers)


def extractor_or_refuse(model, stimuli, modality: str, layers: List[str], in_session: bool = False):
    """The extractor that records ``layers`` of ``modality`` from ``stimuli``; refuse when there is none.

    ``in_session``: the refusal is a session's (``ExecutionNotFeasibleError``); a direct
    call raises ``ValueError`` or ``NotImplementedError`` with the same message.
    """
    extractor = extractor_for(model, modality, stimuli, layers)
    if extractor is not None:
        return extractor
    modality = canonical_modality(modality)
    if extractor_keys(model, modality):
        raise (ExecutionNotFeasibleError if in_session else ValueError)(
            f"Subject '{model.identifier}' has no {modality!r} extractor for the inputs "
            f"in this stimulus set that has all of the layers {list(layers)}.")
    raise (ExecutionNotFeasibleError if in_session else NotImplementedError)(
        f"Subject '{model.identifier}' declares {modality!r} input but has no "
        'activation extractor for it. Pass extractor={modality: extractor} to '
        'record internal activity, or use a behavioral task for an output-only model.')


def extract_modalities(model, stimuli, detected: Set[str], layers: List[str], check_only: bool = False):
    """Invoke every detected-and-supported wrapper and concat assemblies.

    ``check_only``: make the refusals of each call and call no extractor.
    """

    request = model._recording_request
    fused = fused_for(model, detected)
    if fused is not None:
        if check_only:
            return None
        # One fused extractor takes every input type: one forward pass.
        assembly = _extract(model, stimuli, fused, layers)
        if request.is_multi_region:
            assembly = request.tag_neuroids_with_regions(assembly)
        return assembly
    priority = model._MODALITY_PRIORITY
    ordered = sorted(detected, key=lambda m: (
        priority.index(m) if m in priority else len(priority)))

    sub_assemblies = []
    for modality in ordered:
        if not _declares(model, modality):
            continue
        modality_layers = request.filter_layers_for_modality(layers, modality)
        if (model._region_modality_map
                and not modality_layers
                and request.recording_regions):
            continue
        if check_only:
            if request.composite_recording:
                request.process_composite_regions(stimuli, modality, check_only=True)
            else:
                extractor_or_refuse(model, stimuli, modality, modality_layers, in_session=True)
            sub_assemblies.append(None)
            continue
        sub = (request.process_composite_regions(stimuli, modality)
               if request.composite_recording else
               extract_for_modality(model, stimuli, modality, modality_layers))
        if not hasattr(sub, 'dims') or 'neuroid' not in sub.dims:
            raise TypeError(
                f"multi_modality dispatch requires every extractor "
                f"to return an xarray-shaped assembly with a 'neuroid' "
                f"dim; modality '{modality}' returned "
                f"{type(sub).__name__}. Pass a layer-aware extractor "
                f"(TextWrapper / VLMVisionWrapper) via "
                f"extractor={{modality: extractor}}."
            )
        if request.is_multi_region and not request.composite_recording:
            sub = request.tag_neuroids_with_regions(sub, modality)
        n_neuroid = sub.sizes['neuroid']
        sub = sub.assign_coords(
            modality=('neuroid', np.array([modality] * n_neuroid))
        )
        sub_assemblies.append(sub)

    if not sub_assemblies:
        raise ValueError(
            f"multi_modality=True but no detected modality had a "
            f"matching extractor. detected={detected}, "
            f"available={set(model._input_keys)}."
        )
    if check_only:
        return None
    return _concat_modalities_along_neuroid(sub_assemblies, xr)


class _SharedCall:
    """One extractor call that answers several requests of the same stimuli.

    For an extractor that declares ``independent_layers = True``: its output
    for some layers, restricted to the neuroids of a subset of them, equals its
    output for that subset alone (values, coordinates, attributes). The first
    request runs every listed layer once; each request then gets its own copy
    of its layers' neuroids. A request is passed to the extractor unchanged
    when it names a layer outside the list, or when the shared output does not
    give its layers, by a per-neuroid ``layer`` coordinate, in the order the
    request names them (an extractor that orders layers otherwise, or that
    omits one, is called as before). When the listed layers have different
    dtypes, one assembly cannot keep each layer's dtype: the extractor refuses
    the shared call (``LayerDtypesDiffer``) and every request is called alone.
    So too when the store reads only stored results (``RESULTCACHING_CACHEDONLY``)
    and a listed layer is not stored (``NotCachedError``): a request for stored
    layers is read, and a request for a layer that is not stored still fails.
    """

    def __init__(self, extractor, layers) -> None:
        self.extractor = extractor
        self.layers = list(layers)
        self.output = None
        self.shared = True

    def __call__(self, stimuli, layers):
        from result_caching import NotCachedError
        from brainscore.model_helpers.extractors import LayerDtypesDiffer
        if self.shared and set(layers) <= set(self.layers):
            if self.output is None:
                try:
                    with parts.unnoted():     # each request of the shared pass notes its own layers
                        self.output = call_extractor(self.extractor, stimuli, self.layers)
                except (LayerDtypesDiffer, NotCachedError):
                    self.shared = False
                    return call_extractor(self.extractor, stimuli, layers)
            part = _layers_of(self.output, list(layers))
            if part is not None:
                parts.note('extractor', self.extractor, layers)
                return part
        return call_extractor(self.extractor, stimuli, layers)


def _layers_of(output, layers):
    """The neuroids of ``layers`` in ``output``, or None when ``output`` cannot
    show them in that order. A new assembly with its own attributes."""
    try:
        labels = output['layer']
    except (KeyError, TypeError):
        return None
    if labels.dims != ('neuroid',):
        return None
    labels = np.asarray(labels.values)
    positions = np.flatnonzero(np.isin(labels, layers))
    if list(dict.fromkeys(labels[positions].tolist())) != layers:
        return None
    part = output.isel(neuroid=positions)
    index = part.indexes.get('neuroid')
    if index is not None and getattr(index, 'nlevels', 1) > 1:
        # Index the part as a call for these layers alone builds its index:
        # from its own neuroids, not the levels of the shared call.
        from brainscore._xarray_forms import with_multi_index
        part = with_multi_index(part, 'neuroid', pd.MultiIndex.from_arrays(
            [index.get_level_values(level) for level in range(index.nlevels)], names=index.names))
    part.attrs = deepcopy(dict(output.attrs))
    return part


def _concat_modalities_along_neuroid(sub_assemblies, xr):
    """Concat modality assemblies without letting presentation indexes collide."""
    from brainscore_core.time_axis import require_one_time_axis
    require_one_time_axis(sub_assemblies)
    flattened = [
        _reset_presentation_index(assembly)
        for assembly in sub_assemblies
    ]
    combined = xr.concat(flattened, dim='neuroid', coords='different', compat='equals', join='outer')
    presentation_coords = [
        name for name, coord in combined.coords.items()
        if name != 'presentation' and coord.dims == ('presentation',)
    ]
    if presentation_coords:
        combined = combined.set_index(presentation=presentation_coords)
    return combined


def _reset_presentation_index(assembly):
    """Expose presentation MultiIndex levels as plain coords for concat."""
    if 'presentation' not in getattr(assembly, 'indexes', {}):
        return assembly
    index = assembly.indexes['presentation']
    if index.__class__.__name__ != 'MultiIndex':
        return assembly
    return assembly.reset_index('presentation')



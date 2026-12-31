"""Record requested neural channels, each exactly as it would be recorded alone.

A session may request regions that different extractors record (a video
region and an audio region), or several regions of one extractor. Outputs of
different extractors have their own time axes and coordinates, so they are
never merged here: every channel runs the standalone path, and its payload
equals the payload of that channel requested alone. Channels run in the
model's usual source order.

Regions that one extractor records share its call when the extractor declares
``independent_layers = True``: the extractor runs once on the session's
stimuli for the layers of all those regions, and each channel's own request
gets its layers' part of that output (``dispatch.one_call_per_extractor``).
Every other step of the standalone path still runs per channel. Regions of an
extractor without the declaration run one call each, as before (``_shared_layers``).

The environment variable ``BRAINSCORE_REGIONS_PER_PASS`` selects the plan:
``all`` (the default) shares the call as above; ``one`` gives every region its
own call (lower peak memory, more model passes). Each channel's payload is
the same under both values. ``BrainScoreModel.participate`` reads and checks
it once, when any session starts (``regions_per_pass``), so a benchmark can set
it for its own run and an invalid value fails before any compute. A task
answered by a readout honors it too (the readout layer and each region get
their own call under ``one``). The pass that answers through ``answer``,
``reply`` or ``likelihood``, and a policy step, is one pass by nature: every
region requested with it is recorded during that pass under both values.
"""

import os
from contextlib import contextmanager
from typing import Dict, List, Sequence, Tuple

from brainscore_core.io_catalog import canonical_modality
from brainscore_core.compatibility import ExecutionNotFeasibleError
import numpy as np
from brainscore._xarray_forms import text_labels
from . import parts
from .dispatch import extractor_for, one_call_per_extractor, record
from .recording import region_modality, region_selector


REGIONS_PER_PASS = 'BRAINSCORE_REGIONS_PER_PASS'


@contextmanager
def _request_kept(model):
    """The recording request as it is now, given back when the block ends: a change made in the block is undone."""
    state = model._recording_request.snapshot()
    try:
        yield
    finally:
        model._recording_request.restore(state)


def regions_per_pass() -> str:
    """The extraction plan in ``BRAINSCORE_REGIONS_PER_PASS``: ``'all'`` (default) or ``'one'``.

    ``all``: one model pass records every requested region of an extractor
    that declares ``independent_layers``. ``one``: one pass per region, for
    lower peak memory at the cost of more passes. Read at the start of every
    session; a recording during an answering pass or a policy step is that one
    pass under both values.
    """
    value = os.environ.get(REGIONS_PER_PASS, 'all')
    if value not in ('all', 'one'):
        raise ValueError(f"{REGIONS_PER_PASS} must be 'all' (one pass for all regions, the "
                         f"default) or 'one' (one pass per region); got {value!r}.")
    return value


def plan_channels(model, stimuli, regions: Sequence[str], time_bins=None,
                  multi_modality: bool = False, plan: str = 'all') -> Tuple[tuple, tuple]:
    """The order of ``regions`` and the calls they share; every region checked before the first pass.

    Returns ``(order, shared)`` as ``run_neural_channels`` uses them. Each region
    makes the dispatch refusals of its recording here, with no extractor called:
    a duplicate channel and no stimulus column (``ValueError``), a missing input
    and no extractor with the region's layers (``ExecutionNotFeasibleError``, the
    session's class). A session decides this once, in its plan, for a table its
    source presents; otherwise ``run_neural_channels`` decides it for each batch.
    """
    regions = list(regions)
    _refuse_duplicates([f'neural:{region}' for region in regions])
    with _request_kept(model):
        _start(model, regions[0] if len(regions) == 1 else regions, time_bins)
        order = _plan(model, stimuli, regions)
        shared = _shared_layers(model, stimuli, order) if plan == 'all' else []
        for region in order:
            _start(model, region, time_bins)
            record(model, stimuli, multi_modality, check_only=True)
    return tuple(order), tuple(shared)


def run_neural_channels(model, stimuli, channel_regions: Sequence[Tuple[str, str]],
                        time_bins=None, multi_modality: bool = False,
                        plan: str = 'all', planned=None, layers_per_pass=None) -> Dict[str, object]:
    """Return ``{channel: payload}`` for the requested ``neural:<region>`` channels.

    ``plan`` is the session's ``regions_per_pass()``: with ``'one'`` no call is shared.
    ``planned`` is ``(order, shared)`` from the session's plan (``plan_channels``);
    without it they are decided here. ``layers_per_pass`` (the session's setting): a region
    whose selector gathers units of more layers than that is recorded in parts, one pass per
    ``layers_per_pass`` layers, in the selector's order; its payload is then an iterator of
    ``(part, assembly)`` that records each part when it is read (``_record_parts``), and no
    call is shared; a call shared by several regions holds no more than ``layers_per_pass`` layers, else each
    region has its own call. Every other region is recorded as before.
    """
    regions = [region for _, region in channel_regions]
    if planned is None:     # a batch with no plan of its own: checked and planned here, before its first pass
        planned = plan_channels(model, stimuli, regions, time_bins, multi_modality, plan)
    _start(model, regions[0] if len(regions) == 1 else regions, time_bins)
    with _request_kept(model):      # the combined recording, as before
        payloads = {}
        order, shared = list(planned[0]), list(planned[1])
        split = {region: _part_layers(model, stimuli, region, layers_per_pass) for region in order}
        if any(split.values()):
            shared = []         # a shared call would record every layer in one pass
        if layers_per_pass is not None:     # a shared call is one pass: no more layers than the setting
            shared = [(extractor, layers) for extractor, layers in shared if len(layers) <= layers_per_pass]
        with one_call_per_extractor(model, stimuli, shared):
            for region in order:
                if split[region]:
                    payloads[region] = _record_parts(
                        model, stimuli, region, time_bins, multi_modality, split[region],
                        [channel for channel, r in channel_regions if r == region])
                    continue
                _start(model, region, time_bins)
                with parts.serving([channel for channel, r in channel_regions if r == region]):
                    output = record(model, stimuli, multi_modality)
                check_layer_provenance(model, output, region)
                payloads[region] = output
        return {channel: payloads[region] for channel, region in channel_regions}


def _part_layers(model, stimuli, region: str, layers_per_pass) -> List[Tuple[str, ...]]:
    """The layers of each part of ``region`` (its required layers, in order), or ``[]`` when the region is
    answered in one event: no setting; a selector that does not choose units layer by layer
    (``splits_by_layer``) or names a layer twice; an extractor that does not declare
    ``independent_layers = True`` (the one reader, ``_declares_independent_layers``, as for a shared call); no
    more layers than one part holds. The values are then the same as in one event, which holds the whole
    response."""
    if layers_per_pass is None:
        return []
    selector = region_selector(model, region)
    paths = list(selector.layer_paths)
    layers = list(dict.fromkeys(selector.required_layers))
    if not selector.splits_by_layer or len(set(paths)) != len(paths) or len(layers) <= layers_per_pass:
        return []
    modality = region_modality(model, region)
    extractor = None if modality is None else extractor_for(model, modality, stimuli, layers)
    if extractor is None or not _declares_independent_layers(extractor):
        return []
    return [tuple(layers[start:start + layers_per_pass]) for start in range(0, len(layers), layers_per_pass)]


def _record_parts(model, stimuli, region, time_bins, multi_modality, part_layers, channels):
    """``(part, assembly)`` of each part of ``region``; a part is recorded only when it is read, so the
    caller holds one part at a time. The part is named by its layers, joined by ``+``."""
    dtype = None
    for layers in part_layers:
        with _request_kept(model):
            _start(model, region, time_bins)
            model._recording_request.part_layers = layers
            with parts.serving(channels):
                output = record(model, stimuli, multi_modality)
        check_layer_provenance(model, output, region, layers)
        dtype = output.dtype if dtype is None else dtype
        if output.dtype != dtype:       # one pass of every layer refuses this too (LayerDtypesDiffer)
            raise ValueError(f'Region {region!r}: the part {"+".join(layers)!r} has dtype {output.dtype}, an '
                             f'earlier part {dtype}. The layers of a region have one dtype.')
        yield '+'.join(layers), output
        del output


def _refuse_duplicates(channels: List[str]) -> None:
    repeated = sorted({channel for channel in channels if channels.count(channel) > 1})
    if repeated:
        raise ValueError(
            f'Duplicate output channels requested: {repeated}. Request each '
            'neural:<region> channel once.')


def _plan(model, stimuli, regions: List[str]) -> List[str]:
    """The order in which ``regions`` run. Nothing runs here.

    Every input is checked first. Regions run in the model's source order
    (``_MODALITY_PRIORITY`` of the input each reads, then request order), the
    order in which a combined recording would run its extractors.
    """
    detected = model._detect_modalities(stimuli)
    routing = model._region_modality_map
    modality_of = {region: canonical_modality(routing[region])
                   for region in regions if region in routing}
    missing = set(modality_of.values()) - set(detected)
    if missing:
        # A session's refusal (``_plan`` serves sessions only): execution not feasible.
        raise ExecutionNotFeasibleError(
            f'Recording targets require missing input modalities: {sorted(missing)}.',
            channels={f'neural:{region}' for region, modality in modality_of.items() if modality in missing})

    priority = list(model._MODALITY_PRIORITY)
    rank = lambda modality: (priority.index(modality) if modality in priority
                             else len(priority))

    def source_rank(region):
        modality = modality_of.get(region)
        return rank(modality) if modality is not None else min(
            (rank(m) for m in detected), default=len(priority))

    return sorted(regions, key=lambda r: (source_rank(r), regions.index(r)))


def _shared_layers(model, stimuli, regions: List[str]) -> List[Tuple[object, List[str]]]:
    """``(extractor, layers)`` for each extractor that records two or more of ``regions``
    and declares ``independent_layers``: one call records the layers of those regions.

    The extractor of a region is the one dispatch selects for the input the
    region reads (``region_modality``, then ``extractor_for``), so two
    registration keys that hold different extractors never share. A region
    whose input is not named, when several inputs could serve it, shares nothing.
    A call records only the layers of the regions the session asks.

    Limit: with the store on, sessions that each ask one region of the same
    stimuli make one pass each (a benchmark family asked region by region, V1,
    V2, V4 and IT, runs the network once per region); no pass records a region
    that its session did not ask. The cost is time, no value.
    """
    groups: Dict[int, Tuple[object, List[str], int]] = {}
    for region in regions:
        modality = region_modality(model, region)
        extractor = None if modality is None else extractor_for(
            model, modality, stimuli, region_selector(model, region).layer_paths)
        if extractor is None or not _declares_independent_layers(extractor):
            continue
        _, layers, count = groups.get(id(extractor), (extractor, [], 0))
        new = [path for path in region_selector(model, region).layer_paths if path not in layers]
        layers.extend(new)
        groups[id(extractor)] = (extractor, layers, count + 1)
    return [(extractor, layers) for extractor, layers, count in groups.values() if count > 1]


def _declares_independent_layers(extractor) -> bool:
    try:
        return extractor.independent_layers is True
    except AttributeError:
        return False


def check_layer_provenance(model, output, region: str, part=None) -> None:
    """Every neuroid names a layer the region records, and every required layer has one (of the
    layers of ``part``, one part of the region, when it is given)."""

    selector = region_selector(model, region)
    allowed, required = set(selector.layer_paths), set(selector.required_layers)
    if part is not None:
        allowed, required = allowed & set(part), required & set(part)
    if not hasattr(output, 'dims') or 'neuroid' not in output.dims:
        raise ValueError(f"Neural output for region {region!r} has no 'neuroid' dimension.")
    for dim, index in output.indexes.items():     # a later xarray also has a key for each level: only dimensions
        if dim in output.dims and dim != 'neuroid' and 'layer' in (getattr(index, 'names', None) or ()):
            raise ValueError(
                f"Neural output for region {region!r} has a 'layer' coordinate on "
                f"{dim!r}; expected it on 'neuroid'.")
    if not output.sizes['neuroid']:
        raise ValueError(f'Neural output for region {region!r} contains no neuroids.')
    try:
        layer = output['layer']
    except KeyError:
        if len(allowed) == 1:
            return      # one layer: attribution is unambiguous
        raise ValueError(
            f"Neural output for region {region!r} has no per-neuroid 'layer' "
            'coordinate; attribution by concatenation order is not allowed.')
    if layer.dims != ('neuroid',):
        raise ValueError(
            f"Neural output for region {region!r} has a 'layer' coordinate with dims "
            f"{layer.dims}; expected ('neuroid',).")
    labels = set(text_labels(layer.values).tolist())
    unknown = labels - allowed
    if unknown:
        raise ValueError(
            f'Neural output for region {region!r} contains neuroids from layers '
            f'{sorted(unknown)}, which it does not record (expected {sorted(allowed)}).')
    uncovered = required - labels
    if uncovered:
        raise ValueError(
            f'Neural output for region {region!r} contains no neuroids for the '
            f'requested layers {sorted(uncovered)}.')


def _start(model, target, time_bins) -> None:
    model._recording_request.start_recording(target, time_bins)

"""Explicit same-input replay and comparison of completed experiment records."""
from contextlib import contextmanager
from pathlib import Path
import json
from copy import deepcopy
import numpy as np
import xarray as xr
from brainscore.run_record import RunRecord
from brainscore_core.streaming import CONTROL_CHANNEL, Session, StreamEvent
from .runner import SessionProtocol, CallableProtocol, _SESSION_CONTEXT_FIELDS


__all__ = ['read_events', 'replay_sessions', 'replay_calls', 'compare_outputs']


def read_events(directory):
    """Load verified events only from a completed experiment and recorder."""
    directory = Path(directory)
    manifest = json.loads((directory / 'experiment.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Replay requires a completed experiment')
    record = RunRecord(directory)
    if record.manifest['status'] != 'complete':
        raise ValueError('Replay requires a completed record')
    return list(record.events())


def _source(directory):
    path = Path(directory)
    record = RunRecord(path / 'inputs_outputs')
    return {'source': str(path.resolve()), 'source_record_id': record.manifest['run_id'],
            'source_events_sha256': record.manifest['events_sha256']}


def replay_sessions(directory):
    """Replay saved session inputs, preserving repetitions and event timestamps.

    This is open-loop: outputs cannot change the saved future observations.
    It does not restart a simulator or reproduce a conversational environment.
    The normal SessionProtocol reset policy applies to each repetition.
    """
    events = read_events(directory)
    schedule = [(e.get('condition', 'default'), e['repetition_id'])
                for e in events if e['kind'] == 'repetition_start']
    conditions = list(dict.fromkeys(condition for condition, _ in schedule))
    repetitions = list(dict.fromkeys(repetition for _, repetition in schedule))
    if schedule != [(condition, repetition) for condition in conditions for repetition in repetitions]:
        raise ValueError('Saved sessions must use a complete condition-by-repetition schedule')
    inputs = {key: [] for key in schedule}
    settings = {key: {} for key in schedule}
    trial_outputs = {key: set() for key in schedule}
    outputs = set()
    for event in events:
        key = (event.get('condition', 'default'), event['repetition_id'])
        if event['kind'] == 'input':
            if not isinstance(event['payload'], StreamEvent):
                raise TypeError('Use replay_calls for recorded method calls')
            inputs[key].append(event['payload'])
        elif event['kind'] == 'session_context':
            if not isinstance(event['payload'], dict) or set(event['payload']) - set(_SESSION_CONTEXT_FIELDS):
                raise ValueError('Unsupported saved session settings')
            settings[key] = event['payload']
        elif event['kind'] == 'output':
            if isinstance(event['payload'], StreamEvent):
                outputs.add(event['payload'].channel)
                trial_outputs[key].add(event['payload'].channel)
    @contextmanager
    def factory(repetition):
        # Independent copies prevent a mutating subject altering another replay.
        key = (repetition.condition, repetition.identifier)
        saved = deepcopy(inputs[key])
        context = deepcopy(settings[key])
        # The source decides the delivery: a recorded stream replays as one.
        session = Session(iter(saved) if context.pop('streaming', False) else saved,
                          layers_per_pass=context.pop('layers_per_pass', None))     # checked as when it was made
        for name, value in context.items():
            setattr(session, name, value)
        if 'outputs' not in settings[key]:
            # No requested outputs in the record: an older record (with no request metadata) or a session
            # that requested none. The observed channel names, when there are any, stay scoped to this
            # repetition rather than mixing different repetitions.
            if trial_outputs[key]:
                session.outputs = tuple(sorted(trial_outputs[key]))
            # The recorded session requested no outputs, so its collect() gave its events;
            # the replay does the same. A channel is collected as in any session.
            collect = session.collect
            session.collect = lambda channel=None: (list(session.emitted) if channel is None
                                                    else collect(channel))
        yield session
    return SessionProtocol('saved-session-inputs', factory, conditions=conditions, repetitions=repetitions,
        required_input_channels={e.channel for group in inputs.values() for e in group
                        if e.channel != CONTROL_CHANNEL},
        requested_output_channels=outputs,
        metadata={**_source(directory), 'mode': 'open_loop_saved_inputs'})


def replay_calls(directory, *, methods, reset):
    """Replay explicit allowlisted methods with caller-supplied reset behavior.

    reset(subject) runs before and after the saved call sequence. Use a no-op
    only for a known stateless subject. Restart remote policy RNG separately
    when its API offers no reset. Never infer reset behavior from a method name.
    """
    events = read_events(directory)
    requests = [e['payload'] for e in events if e['kind'] == 'input']
    if not requests:
        raise ValueError('No saved calls')
    for request in requests:
        if not isinstance(request, dict) or request.get('method') not in methods:
            raise ValueError('Saved method is not explicitly allowed')
    def evaluate(subject, context):
        results = []
        try:
            reset(subject)
            for request in requests:
                request = deepcopy(request)
                results.append(getattr(subject, request['method'])(*request['args'], **request['kwargs']))
        finally:
            reset(subject)
        return results
    return CallableProtocol('saved-method-inputs', evaluate, methods=methods,
        metadata={**_source(directory), 'mode': 'open_loop_saved_calls',
                  'reset_policy': 'caller supplied; before and after sequence'})


def _without_attrs(array):
    bare = array.copy(deep=False)
    bare.attrs = {}
    return bare


def _equal(left, right):
    if isinstance(left, StreamEvent) and isinstance(right, StreamEvent):
        return (left.channel == right.channel and left.t_ms == right.t_ms
                and _equal(left.meta, right.meta) and _equal(left.payload, right.payload))
    if isinstance(left, xr.DataArray) or isinstance(right, xr.DataArray):
        # Values and coordinates by xarray; the attributes, which can hold arrays, by this function.
        return (type(left) is type(right) and left.dtype == right.dtype
                and _without_attrs(left).identical(_without_attrs(right)) and _equal(left.attrs, right.attrs))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
                and left.dtype == right.dtype and np.array_equal(
                    left, right, equal_nan=left.dtype.kind in 'fc'))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (float, np.floating)) and np.isnan(left) and np.isnan(right):
        return True             # as the array branch: NaN equals NaN (equal_nan)
    result = left == right
    if not isinstance(result, (bool, np.bool_)):
        raise TypeError('Supply a domain metric for unsupported comparison payloads')
    return bool(result)


def compare_outputs(reference, candidate):
    """Exact sequential output comparison, not a benchmark score or causal claim."""
    left = [e['payload'] for e in read_events(reference) if e['kind'] == 'output']
    right = [e['payload'] for e in read_events(candidate) if e['kind'] == 'output']
    different = [i for i, (a, b) in enumerate(zip(left, right)) if not _equal(a, b)]
    different.extend(range(min(len(left), len(right)), max(len(left), len(right))))
    return {'reference_outputs': len(left), 'candidate_outputs': len(right),
            'different_indices': different, 'equal': bool(left) and not different,
            'scope': 'exact sequential outputs; not task success or simulator equivalence'}

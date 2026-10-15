"""EML screens, typed responses, and a response-gated UMI v2 session.

Only participant-visible fields cross the session boundary. Human targets and
comprehension answer keys stay in the harness. Behavior payloads are JSON text
on the existing ``behavior`` channel, keyed by EML query tag.
"""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from html.parser import HTMLParser
import json
import math
from pathlib import Path
from typing import Any

from brainscore_core.streaming import Session, StreamEvent


RESPONSE_TYPES = frozenset({
    'multi-choice', 'multi-select', 'single-slider', 'multi-slider',
    'textbox', 'ranking',
})


class ProtocolError(ValueError):
    """An experiment or subject violated the presentation contract."""


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in {'p', 'br', 'li', 'div'}:
            self.parts.append('\n')


def participant_text(html: str) -> str:
    """Translate simple EML HTML into text without losing word boundaries."""
    parser = _Text()
    parser.feed(html)
    return ''.join(parser.parts).strip()


def public_query(query: dict) -> dict:
    """Whitelist presentation fields; never forward answer keys or metadata."""
    keys = ('prompt', 'type', 'tag', 'option', 'required', 'randomize_order')
    result = {key: deepcopy(query[key]) for key in keys if key in query}
    if 'slider_config' in query:
        result['slider_config'] = {
            key: deepcopy(value) for key, value in query['slider_config'].items()
            if key in {'min', 'max', 'step', 'labels', 'show_label_values',
                       'default_value', 'num_clicks'}
        }
    return result


def response_schema(queries: list[dict]) -> dict:
    """A JSON Schema preserving EML response types (including multi-hot sets)."""
    properties = {}
    for q in queries:
        kind = q['type']
        if kind == 'text-instruction':
            continue
        if kind not in RESPONSE_TYPES:
            raise ProtocolError(f'Unsupported EML query type: {kind}')
        tag = q.get('tag')
        if not tag or tag in properties:
            raise ProtocolError(f'Missing or duplicate query tag: {tag!r}')
        options = q.get('option', [])
        if kind in {'multi-choice', 'multi-select', 'multi-slider', 'ranking'}:
            if not options or len(options) != len(set(options)):
                raise ProtocolError(f'{tag}: options must be nonempty and unique')
        if q.get('randomize_order'):
            raise ProtocolError('Option randomization needs an explicit realized order')
        if q.get('sampling_size') is not None:
            raise ProtocolError('Option sampling needs an explicit realized subset')
        if kind in {'single-slider', 'multi-slider'}:
            cfg = q.get('slider_config', {})
            low, high = cfg.get('min', 0), cfg.get('max', 100)
            step = cfg.get('step', 1)
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       and math.isfinite(v) for v in (low, high, step)):
                raise ProtocolError(f'{tag}: invalid slider bounds')
            if low >= high or step <= 0:
                raise ProtocolError(f'{tag}: invalid slider range or step')
            number = {'type': 'number', 'minimum': low, 'maximum': high}
            if step == 1 and int(low) == low:
                number['type'] = 'integer'
            clicks = cfg.get('num_clicks', 1)
            if not isinstance(clicks, int) or isinstance(clicks, bool) or clicks < 1:
                raise ProtocolError(f'{tag}: invalid num_clicks')
            value = number if clicks == 1 else {
                'type': 'array', 'items': number, 'minItems': clicks, 'maxItems': clicks}
            if kind == 'multi-slider':
                value = {'type': 'object', 'properties': {o: number for o in options},
                         'required': options, 'additionalProperties': False}
        elif kind == 'multi-select':
            value = {'type': 'array', 'items': {'type': 'integer', 'enum': [0, 1]},
                     'minItems': len(options), 'maxItems': len(options)}
        elif kind == 'multi-choice':
            value = {'type': 'object', 'properties': {
                'idx': {'type': 'integer', 'minimum': 0, 'maximum': len(options) - 1},
                'option_text': {'type': 'string', 'enum': options}},
                'required': ['idx', 'option_text'], 'additionalProperties': False}
        elif kind == 'ranking':
            value = {'type': 'array', 'minItems': len(options), 'maxItems': len(options),
                     'items': {'type': 'object', 'properties': {
                         'idx': {'type': 'integer', 'minimum': 0,
                                 'maximum': len(options) - 1},
                         'option_text': {'type': 'string', 'enum': options},
                         'rank': {'type': 'integer', 'minimum': 1,
                                  'maximum': len(options)}},
                         'required': ['idx', 'option_text', 'rank'],
                         'additionalProperties': False}}
        else:
            value = {'type': 'string'}
        properties[tag] = value if q.get('required', False) else {
            'anyOf': [value, {'type': 'null'}]}
    return {'type': 'object', 'properties': properties,
            'required': list(properties), 'additionalProperties': False}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError(f'Duplicate response key: {key}')
        result[key] = value
    return result


def decode_response(raw: str, queries: list[dict]) -> dict:
    """Strict JSON and semantic validation; invalid responses never get defaults."""
    from jsonschema import Draft202012Validator
    schema = response_schema(queries)
    try:
        values = json.loads(raw, object_pairs_hook=_unique_object,
                            parse_constant=lambda s: (_ for _ in ()).throw(
                                ProtocolError(f'Nonfinite response: {s}')))
    except (TypeError, json.JSONDecodeError) as error:
        raise ProtocolError(f'Response is not JSON: {error}') from error
    errors = list(Draft202012Validator(schema).iter_errors(values))
    if errors:
        raise ProtocolError(errors[0].message)
    for q in queries:
        kind, tag = q['type'], q.get('tag')
        if kind == 'text-instruction' or values[tag] is None:
            continue
        value, options = values[tag], q.get('option', [])
        if kind == 'multi-choice' and options[value['idx']] != value['option_text']:
            raise ProtocolError(f'{tag}: option index and text disagree')
        if kind == 'multi-select':
            if q.get('required') and not any(value):
                raise ProtocolError(f'{tag}: selection required')
            # This is a response constraint, not knowledge of the right answer.
            exclusive = q.get('exclusive_option')
            if exclusive in options and value[options.index(exclusive)] and sum(value) != 1:
                raise ProtocolError(f'{tag}: {exclusive} is exclusive')
        if kind == 'ranking':
            if {r['idx'] for r in value} != set(range(len(options))) or {
                    r['rank'] for r in value} != set(range(1, len(options) + 1)):
                raise ProtocolError(f'{tag}: ranking must be a permutation')
            if any(options[r['idx']] != r['option_text'] for r in value):
                raise ProtocolError(f'{tag}: ranked index and text disagree')
        if kind in {'single-slider', 'multi-slider'}:
            numbers = list(value.values()) if isinstance(value, dict) else (
                value if isinstance(value, list) else [value])
            cfg = q.get('slider_config', {})
            low, step = cfg.get('min', 0), cfg.get('step', 1)
            if any(not math.isfinite(n) or not math.isclose(
                    (n - low) / step, round((n - low) / step), abs_tol=1e-8)
                   for n in numbers):
                raise ProtocolError(f'{tag}: value is not on the slider step')
    return values


@dataclass
class Screen:
    identifier: str
    stimuli: list[dict]
    queries: list[dict] = field(default_factory=list)
    role: str = 'trial'
    # These two fields never enter a StreamEvent.
    correct: dict = field(default_factory=dict)
    retry_from: int | None = None
    feedback: str | None = None
    delay_ms: float = 0


class EMLSession(Session):
    """Sequential screens with a response barrier and bounded comprehension retries."""
    requested_output_channels = ('behavior',)
    contract = 'eml-response-v1'

    def __init__(self, screens: list[Screen], *, max_quiz_attempts: int = 3, identity: dict | None = None):
        if not screens or max_quiz_attempts < 1:
            raise ProtocolError('A session needs screens and a positive retry limit')
        self.screens = deepcopy(screens)
        self.max_quiz_attempts = max_quiz_attempts
        self.identity = deepcopy(identity or {})
        self.responses = []
        self.status = 'running'
        self._index = 0
        self._queue = deque()
        self._awaiting = None
        self._attempts = {}
        self._event_counter = 0
        self._request_counter = 0
        for screen in self.screens:
            response_schema(screen.queries)

    def _event(self, channel, payload, meta):
        event = StreamEvent(channel, payload, float(self._event_counter), meta)
        self._event_counter += 1
        return event

    def next_input(self) -> StreamEvent | None:
        if self._queue:
            return self._queue.popleft()
        if self._awaiting is not None:
            raise ProtocolError('Subject requested another screen without answering')
        if self.status != 'running':
            return None
        if self._index == len(self.screens):
            self.status = 'complete'
            return None
        screen = self.screens[self._index]
        self._index += 1
        public = [public_query(q) for q in screen.queries]
        schema = response_schema(public)
        self._request_counter += 1
        request_id = str(self._request_counter)
        meta = {'screen_id': screen.identifier, 'request_id': request_id,
                'clock': 'logical_event_index', 'contract': self.contract}
        for stimulus in screen.stimuli:
            kind = stimulus['input_type']
            if kind == 'text':
                channel = 'instruction' if screen.role == 'instruction' else 'text'
                self._queue.append(self._event(channel, participant_text(stimulus['text']),
                                               dict(meta)))
            elif kind in {'img', 'video'}:
                for path in stimulus['media_url']:
                    self._queue.append(self._event('vision', str(path),
                                                   {**meta, 'media_type': kind}))
            else:
                raise ProtocolError(f'Unsupported EML stimulus: {kind}')
        payload = '\n\n'.join(participant_text(q['prompt']) for q in public)
        self._queue.append(self._event('text', payload, {
            **meta, 'screen_end': True, 'queries': public,
            'response_schema': schema, 'requires_response': bool(schema['properties']),
            'delay_ms': screen.delay_ms,
        }))
        if schema['properties']:
            self._awaiting = (screen, request_id)
        return self._queue.popleft()

    def emit(self, event: StreamEvent) -> None:
        if self._queue or self._awaiting is None:
            raise ProtocolError('Unexpected or premature response')
        screen, request_id = self._awaiting
        if event.channel != 'behavior' or event.meta.get('request_id') != request_id:
            raise ProtocolError('Response channel or request identity mismatch')
        if event.meta.get('screen_id') != screen.identifier:
            raise ProtocolError('Response screen identity mismatch')
        self._awaiting = None
        try:
            values = decode_response(event.payload, screen.queries)
            error = None
        except ProtocolError as exc:
            values, error = None, str(exc)
        record = {'screen_id': screen.identifier, 'request_id': request_id,
                  'role': screen.role, 'raw': event.payload, 'values': values,
                  'error': error}
        self.responses.append(record)
        if screen.correct:
            passed = values is not None and all(
                values.get(tag) == answer for tag, answer in screen.correct.items())
            record['comprehension_passed'] = passed
            if not passed:
                attempts = self._attempts.get(screen.identifier, 0) + 1
                self._attempts[screen.identifier] = attempts
                if attempts >= self.max_quiz_attempts or screen.retry_from is None:
                    self.status = 'comprehension_failed'
                else:
                    self._index = screen.retry_from
                    self._queue.extend([
                        self._event('instruction', screen.feedback or
                                    'Please review the instructions and try again.', {}),
                        self._event('text', '', {'screen_end': True,
                                                'requires_response': False}),
                    ])

    def assert_complete(self) -> None:
        if self.status != 'complete' or self._awaiting or self._queue:
            raise ProtocolError(f'Incomplete experiment: {self.status}')


def resolve_media(root: Path, stimuli: list[dict]) -> list[dict]:
    """Resolve only files inside a study root, including symlink containment."""
    root = root.resolve()
    result = deepcopy(stimuli)
    for stimulus in result:
        for index, name in enumerate(stimulus.get('media_url', [])):
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ProtocolError(f'Missing or escaping study asset: {name}')
            stimulus['media_url'][index] = str(path)
    return result

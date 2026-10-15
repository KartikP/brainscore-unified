"""Native UMI v2 adapter for models that answer typed EML questions."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from typing import Callable

from brainscore_core.model_interface import Subject
from brainscore_core.streaming import StreamEvent
from brainscore.harnesses.eml import EMLSession, ProtocolError, participant_text


class EMLSubject(Subject):
    """Translate participant-visible events into an ordered multimodal history.

    ``generate(messages, schema) -> JSON text`` is supplied by the model. The
    adapter never receives human responses or comprehension answer keys.
    Caching is safe only for deterministic generators; the complete history,
    media bytes, and model configuration participate in each request key.
    """
    session_contracts = frozenset({'eml-response-v1'})
    response_types = frozenset({'multi-choice', 'multi-select', 'single-slider',
                                'multi-slider', 'textbox', 'ranking'})
    _use_generation_for_task = True

    def __init__(self, identifier: str, generate: Callable, *,
                 configuration: dict, cache_dir: Path | None = None,
                 temporal_vision: bool = True, on_response: Callable | None = None):
        self._identifier = identifier
        self.generate = generate
        self.configuration = deepcopy(configuration)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.temporal_vision = temporal_vision
        self.on_response = on_response
        self.reset()

    @property
    def identifier(self):
        return self._identifier

    @property
    def region_layer_map(self):
        return {}

    @property
    def supported_modalities(self):
        return {'vision', 'text'}

    @property
    def in_channels(self):
        return {'vision', 'text', 'instruction'}

    @property
    def out_channels(self):
        return {'behavior'}

    def reset(self) -> None:
        self.history = []
        self.request_log = []
        self._media_hashes = {}

    def process(self, input_event):
        raise NotImplementedError('EML subjects use interact(EMLSession) for typed responses')

    def _fingerprint(self, schema: dict, session_identity: dict) -> str:
        history = deepcopy(self.history)
        for message in history:
            for part in message['content']:
                for kind in ('image', 'video'):
                    if part['type'] == kind:
                        path = Path(part[kind])
                        stat = path.stat()
                        key = (str(path), stat.st_mtime_ns, stat.st_size)
                        if key not in self._media_hashes:
                            self._media_hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
                        part[kind] = self._media_hashes[key]
        value = {'model': self.identifier, 'configuration': self.configuration,
                 'history': history, 'schema': schema, 'session': session_identity,
                 'adapter': 'eml-response-v1'}
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def interact(self, session: EMLSession) -> None:
        if getattr(session, 'contract', None) not in self.session_contracts:
            raise ProtocolError('Subject requires the eml-response-v1 session contract')
        pending = []
        while (event := session.next_input()) is not None:
            if event.channel in {'instruction', 'text'}:
                if event.payload:
                    pending.append({'type': 'text', 'text': event.payload})
            elif event.channel == 'vision':
                kind = 'video' if event.meta.get('media_type') == 'video' else 'image'
                if kind == 'video' and not self.temporal_vision:
                    raise ProtocolError('Subject does not support temporal vision')
                pending.append({'type': kind, kind: event.payload})
            else:
                raise ProtocolError(f'Unsupported input channel: {event.channel}')
            if not event.meta.get('screen_end'):
                continue
            queries = event.meta.get('queries', [])
            schema = event.meta.get('response_schema', {})
            if event.meta['requires_response']:
                # Types/options/anchors are experimental instructions. The schema
                # describes representation only and cannot contain answer keys.
                presentation = [{**q, 'prompt': participant_text(q['prompt'])} for q in queries]
                pending.append({'type': 'text', 'text':
                    'Question controls: ' + json.dumps(presentation, ensure_ascii=False) +
                    '\nReturn one JSON object keyed by question tag. For multi-select, '
                    'use a 0/1 vector in the displayed option order. For a choice, '
                    'return idx and option_text. Return only JSON matching this schema: ' +
                    json.dumps(schema, ensure_ascii=False)})
            if pending:
                # Merge successive instruction screens into one user turn while
                # preserving content order; do not invent acknowledgement answers.
                if self.history and self.history[-1]['role'] == 'user':
                    self.history[-1]['content'].extend(pending)
                else:
                    self.history.append({'role': 'user', 'content': pending})
            pending = []
            if not event.meta['requires_response']:
                continue
            key = self._fingerprint(schema, session.identity)
            cached = self.cache_dir / f'{key}.json' if self.cache_dir else None
            started = time.monotonic()
            hit = cached is not None and cached.exists()
            if hit:
                record = json.loads(cached.read_text())
                if record.get('key') != key:
                    raise ProtocolError('Response cache identity mismatch')
                raw = record['raw']
            else:
                raw = self.generate(deepcopy(self.history), deepcopy(schema))
                if not isinstance(raw, str):
                    raise ProtocolError('Generator must return raw JSON text')
                if cached is not None:
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    temporary = cached.with_suffix('.tmp')
                    temporary.write_text(json.dumps({'key': key, 'raw': raw}))
                    temporary.replace(cached)
            record = {'key': key, 'screen_id': event.meta['screen_id'],
                      'request_id': event.meta['request_id'], 'raw': raw,
                      'cache_hit': hit, 'elapsed_seconds': time.monotonic() - started}
            if not hit:
                record['inference'] = deepcopy(getattr(self, 'inference_metadata', {}))
            self.request_log.append(record)
            self.history.append({'role': 'assistant', 'content': [{'type': 'text', 'text': raw}]})
            session.emit(StreamEvent('behavior', raw, event.t_ms, {
                'request_id': event.meta['request_id'], 'screen_id': event.meta['screen_id']}))
            if self.on_response:
                self.on_response({**record, 'response': deepcopy(session.responses[-1])})


class RandomEMLSubject(EMLSubject):
    """Seeded, uninformed null with valid typed responses, including empty sets."""
    def __init__(self, seed: int = 0):
        self.seed = seed
        super().__init__('eml-random', self._generate,
                         configuration={'seed': seed, 'sampling': 'uniform-response-space'})

    def reset(self) -> None:
        import random
        super().reset()
        self._rng = random.Random(self.seed)

    def _generate(self, messages, schema):
        def sample(spec):
            if 'anyOf' in spec:
                spec = spec['anyOf'][0]
            if 'enum' in spec:
                return self._rng.choice(spec['enum'])
            kind = spec['type']
            if kind == 'object':
                values = {k: sample(v) for k, v in spec['properties'].items()}
                if 'idx' in values and 'option_text' in values:
                    values['option_text'] = spec['properties']['option_text']['enum'][values['idx']]
                return values
            if kind == 'array':
                return [sample(spec['items']) for _ in range(spec['minItems'])]
            if kind == 'integer':
                return self._rng.randint(spec.get('minimum', 0), spec.get('maximum', 100))
            if kind == 'number':
                return self._rng.uniform(spec.get('minimum', 0), spec.get('maximum', 100))
            return ''
        result = sample(schema)
        # Selection-control semantics come from the displayed controls, not targets.
        controls = messages[-1]['content'][-1]['text'].split('Question controls: ', 1)[1]
        queries = json.JSONDecoder().raw_decode(controls)[0]
        for q in queries:
            if q['type'] == 'ranking':
                order = list(range(len(q['option'])))
                self._rng.shuffle(order)
                result[q['tag']] = [{'idx': i, 'option_text': q['option'][i], 'rank': rank}
                                    for rank, i in enumerate(order, 1)]
            if q['type'] in {'single-slider', 'multi-slider'}:
                cfg = q.get('slider_config', {})
                low, high, step = cfg.get('min', 0), cfg.get('max', 100), cfg.get('step', 1)
                def slider():
                    return low + step * self._rng.randint(0, round((high - low) // step))
                if q['type'] == 'multi-slider':
                    result[q['tag']] = {o: slider() for o in q['option']}
                else:
                    clicks = cfg.get('num_clicks', 1)
                    result[q['tag']] = slider() if clicks == 1 else [slider() for _ in range(clicks)]
            if q['type'] == 'multi-select' and 'None' in q.get('option', []):
                values = result[q['tag']]
                index = q['option'].index('None')
                values[index] = int(not any(v for i, v in enumerate(values) if i != index))
            elif q['type'] == 'multi-select' and q.get('required') and not any(result[q['tag']]):
                result[q['tag']][self._rng.randrange(len(q['option']))] = 1
        return json.dumps(result)

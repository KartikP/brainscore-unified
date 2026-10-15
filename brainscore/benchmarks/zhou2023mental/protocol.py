"""Build executable screen sequences without exposing evaluator-only data."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from brainscore.harnesses.eml import ProtocolError, Screen, resolve_media
from brainscore.data.zhou2023mental.data import read_jsonl


SOURCE_REVISION = 'dc3bca49fa407d4cecdadcd4bad2694978ab432c'


def build_screens(bundle: dict, condition: str, sequence: str = 'seq_1',
                  protocol: str = 'coggym') -> tuple[list[Screen], dict]:
    if protocol not in {'coggym', 'original'}:
        raise ProtocolError(f'Unknown protocol: {protocol}')
    root = bundle['root']
    config, trials, instructions = bundle['config'], bundle['trials'], bundle['instructions']
    provenance = {'protocol': protocol, 'bundle_sha256': bundle['fingerprint'],
                  'sequence': sequence, 'condition': condition,
                  'fidelity': 'supplied EML; CogGym model runner unavailable'}
    original = None
    if protocol == 'original':
        root = root.parent / 'original' / root.name
        manifest_path = root / 'provenance.json'
        if not manifest_path.is_file():
            raise ProtocolError(
                f'Original-procedure assets are not prepared: {manifest_path}. '
                'See benchmarks/zhou2023mental/README.md. Static EML examples '
                'cannot replace the original warm-up animations.')
        original = json.loads(manifest_path.read_text())
        required = {'source_revision', 'interpretation', 'adaptations', 'files', 'warmups'}
        if required - original.keys() or original['source_revision'] != SOURCE_REVISION:
            raise ProtocolError('Original provenance manifest is missing source identity')
        if not original['interpretation'] or not isinstance(original['adaptations'], list):
            raise ProtocolError('Original protocol needs an explicit source interpretation')
        for name, digest in original['files'].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ProtocolError(f'Missing original asset: {name}')
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ProtocolError(f'Original asset checksum mismatch: {name}')
        for name in ('config.json', 'trial.jsonl', 'instruction.jsonl'):
            if name not in original['files']:
                raise ProtocolError(f'Original manifest must fingerprint {name}')
        config = json.loads((root / 'config.json').read_text())
        trials, instructions = read_jsonl(root / 'trial.jsonl'), read_jsonl(root / 'instruction.jsonl')
        provenance.update({'fidelity': 'documented original-procedure reconstruction',
                           'original': original})
    flow = next((f for f in config['experimentFlow'] if f['condition'] == condition), None)
    if flow is None:
        raise ProtocolError(f'Unknown condition: {condition}')
    selected = next((s for s in flow['sequences'] if s['seq_id'] == sequence), None)
    if selected is None:
        raise ProtocolError(f'Unknown sequence: {sequence}')
    items = {i['id']: i for i in instructions}
    trial_map = {t['id']: t for t in trials}
    screens = []
    for identifier in [i for block in selected['blocks'] for i in block]:
        item = deepcopy(trial_map.get(identifier, items.get(identifier)))
        if item is None:
            raise ProtocolError(f'Unknown flow item: {identifier}')
        kind = item.get('type', 'trial')
        if kind == 'instruction':
            stimuli = [{'input_type': 'text', 'text': item.get('text', '')}]
            for media in item.get('media_url', []):
                stimuli.append({'input_type': 'video' if Path(media).suffix in {'.mp4', '.webm'}
                                else 'img', 'media_url': [media]})
            screens.append(Screen(identifier, resolve_media(root, stimuli), role='instruction'))
            continue
        presentation = item
        if kind == 'test_trial':
            # The referenced trial supplies stimuli and questions; feedback and
            # timing stay with the flow item that referenced it.
            item = deepcopy(trial_map[item['stimuli_id']])
        queries = item.get('queries', [])
        for q in queries:
            if q['type'] == 'multi-select' and 'None' in q.get('option', []):
                q['exclusive_option'] = 'None'
        correct = {}
        if kind == 'comprehension_quiz':
            for q in queries:
                if q['type'] != 'text-instruction' and 'answer' in q:
                    answer = q['answer']
                    correct[q['tag']] = ({'idx': answer, 'option_text': q['option'][answer]}
                                         if q['type'] == 'multi-choice' else answer)
            if not correct:
                raise ProtocolError('Comprehension quiz has no answer key')
        role = 'quiz' if kind == 'comprehension_quiz' else (
            'practice' if kind == 'test_trial' else ('check' if kind == 'postcheck' else 'trial'))
        screens.append(Screen(item['id'], resolve_media(root, item.get('stimuli', [])),
                              queries, role, correct,
                              retry_from=0 if correct else None,
                              feedback=presentation.get('feedback'),
                              delay_ms=presentation.get('delay', 0)))
    if original is not None:
        shown = [s for screen in screens for s in screen.stimuli if s['input_type'] == 'video']
        videos = [str(Path(p).relative_to(root.resolve())) for s in shown for p in s['media_url']]
        expected_videos = original['warmups'].get(condition, [])
        if len(expected_videos) != 5 or videos != expected_videos:
            raise ProtocolError('Original flow must present at least five warm-up videos')
        media = [str(Path(p).relative_to(root.resolve())) for screen in screens
                 for s in screen.stimuli for p in s.get('media_url', [])]
        if set(media) - original['files'].keys():
            raise ProtocolError('Original manifest must fingerprint every presented asset')
    # An edited flow must not silently turn a partial item set into a full score.
    reference_flow = next(f for f in bundle['config']['experimentFlow']
                          if f['condition'] == condition)
    reference_sequence = next(s for s in reference_flow['sequences'] if s['seq_id'] == sequence)
    canonical = {t['id']: t for t in bundle['trials']}
    expected = [i for block in reference_sequence['blocks'] for i in block if i in canonical]
    expected = [i for i in expected if canonical[i].get('metadata', {}).get('role') != 'comprehension']
    actual = [s.identifier for s in screens if s.role == 'trial']
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ProtocolError('Protocol main trials differ from the matched target item set')
    for screen in screens:
        if screen.role != 'trial':
            continue
        source_queries = canonical[screen.identifier]['queries']
        identity = lambda qs: [(q.get('tag'), q['type'], q.get('option', []),
                               {k: q.get('slider_config', {}).get(k) for k in ('min', 'max', 'step')})
                              for q in qs]
        if identity(screen.queries) != identity(source_queries):
            raise ProtocolError('Protocol response identity differs from human target mapping')
    provenance['media_sha256'] = {
        str(Path(p).relative_to(root.resolve())): hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for screen in screens for stimulus in screen.stimuli for p in stimulus.get('media_url', [])}
    return screens, provenance

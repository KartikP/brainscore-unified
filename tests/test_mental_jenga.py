"""Model-free tests of protocol fidelity, typed responses, and human alignment."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from brainscore_core.streaming import StreamEvent
from brainscore.harnesses.eml import (
    EMLSession, ProtocolError, Screen, decode_response, public_query, resolve_media,
)
from brainscore.model_helpers.eml_subject import EMLSubject, RandomEMLSubject


def selection(required=False):
    return {'type': 'multi-select', 'tag': 'selected', 'prompt': 'Select bricks.',
            'option': ['Brick 1', 'Brick 2', 'None'], 'required': required,
            'exclusive_option': 'None'}


def slider():
    return {'type': 'single-slider', 'tag': 'rating', 'prompt': 'Rate support.',
            'required': True, 'slider_config': {'min': 0, 'max': 100, 'step': 1,
                                              'labels': [{'value': 0, 'label': 'not at all'}]}}


@pytest.mark.parametrize('value', [[0, 0, 0], [0, 0, 1], [1, 1, 0], None])
def test_empty_explicit_none_and_multiple_selections_are_distinct(value):
    assert decode_response(json.dumps({'selected': value}), [selection()])['selected'] == value


@pytest.mark.parametrize('raw', ['{}', '{"selected":[1,0]}', '{"selected":[1,0,1]}',
                                 '{"selected":[true,0,0]}', '{"selected":[0.5,0,0]}',
                                 '{"selected":[0,0,0],"selected":[1,0,0]}', 'invalid'])
def test_invalid_selections_never_become_empty(raw):
    with pytest.raises(ProtocolError):
        decode_response(raw, [selection()])


@pytest.mark.parametrize('raw', ['{"rating":101}', '{"rating":2.5}', '{"rating":NaN}',
                                 '{"rating":null}', '{"rating":1e1000}'])
def test_invalid_slider(raw):
    with pytest.raises(ProtocolError):
        decode_response(raw, [slider()])


def test_choice_and_rank_identity():
    choice = {'type': 'multi-choice', 'tag': 'q', 'prompt': 'Choose.', 'option': ['a', 'b']}
    with pytest.raises(ProtocolError, match='disagree'):
        decode_response('{"q":{"idx":0,"option_text":"b"}}', [choice])
    rank = {**choice, 'type': 'ranking'}
    with pytest.raises(ProtocolError, match='permutation'):
        decode_response(json.dumps({'q': [{'idx': 0, 'option_text': 'a', 'rank': 1}] * 2}), [rank])


def test_public_query_hides_answers_and_unrecognized_metadata():
    q = {**slider(), 'answer': 97, 'metadata': {'human_mean': 97}, 'geometry': [1, 2]}
    public = public_query(q)
    assert set(public) == {'type', 'tag', 'prompt', 'required', 'slider_config'}
    assert public['slider_config']['labels'] == q['slider_config']['labels']


def test_response_barrier_identity_and_invalid_record():
    session = EMLSession([Screen('a', [], [slider()]), Screen('b', [], [slider()])])
    event = session.next_input()
    with pytest.raises(ProtocolError, match='without answering'):
        session.next_input()
    with pytest.raises(ProtocolError, match='identity'):
        session.emit(StreamEvent('behavior', '{"rating":0}', 0, {'request_id': 'wrong'}))
    session.emit(StreamEvent('behavior', 'not JSON', 0, event.meta))
    assert session.responses[0]['values'] is None
    assert session.responses[0]['raw'] == 'not JSON'
    assert session.next_input().meta['screen_id'] == 'b'


def test_quiz_failure_replays_instructions_and_never_leaks_key():
    q = {'type': 'multi-choice', 'tag': 'color', 'prompt': 'Color?',
         'option': ['red', 'blue'], 'required': True, 'answer': 0}
    correct = {'color': {'idx': 0, 'option_text': 'red'}}
    screens = [Screen('instructions', [{'input_type': 'text', 'text': 'Bricks are red.'}], role='instruction'),
               Screen('quiz', [], [q], 'quiz', correct, retry_from=0, feedback='Review instructions.'),
               Screen('main', [], [slider()])]
    answers = iter(['{"color":{"idx":1,"option_text":"blue"}}', json.dumps(correct), '{"rating":40}'])
    histories = []
    def generate(messages, schema):
        histories.append(messages)
        assert '"answer"' not in json.dumps(messages)
        return next(answers)
    session = EMLSession(screens)
    EMLSubject('fake', generate, configuration={}).interact(session)
    session.assert_complete()
    assert [r['screen_id'] for r in session.responses] == ['quiz', 'quiz', 'main']
    assert 'Review instructions.' in json.dumps(histories[1])
    assert json.dumps(histories[1]).count('Bricks are red.') == 2
    failed = EMLSession(screens, max_quiz_attempts=1)
    EMLSubject('fake', lambda *_: '{"color":{"idx":1,"option_text":"blue"}}',
               configuration={}).interact(failed)
    assert failed.status == 'comprehension_failed'
    with pytest.raises(ProtocolError, match='Incomplete'):
        failed.assert_complete()


def test_media_containment(tmp_path):
    outside = tmp_path / 'outside.png'
    outside.write_bytes(b'image')
    root = tmp_path / 'study'
    root.mkdir()
    (root / 'escape.png').symlink_to(outside)
    for name in ['../outside.png', 'escape.png']:
        with pytest.raises(ProtocolError):
            resolve_media(root, [{'input_type': 'img', 'media_url': [name]}])


def test_cache_covers_media_history_and_configuration(tmp_path):
    media = tmp_path / 'image.png'
    media.write_bytes(b'one')
    calls = []
    def generate(messages, schema):
        calls.append(deepcopy(messages))
        return '{"rating":25}'
    subject = EMLSubject('fake', generate, configuration={'revision': 'a'}, cache_dir=tmp_path / 'cache')
    def run(text='instructions'):
        screens = [Screen('i', [{'input_type': 'text', 'text': text}], role='instruction'),
                   Screen('t', [{'input_type': 'img', 'media_url': [str(media)]}], [slider()])]
        subject.reset()
        subject.interact(EMLSession(screens))
    run()
    run()
    assert len(calls) == 1 and subject.request_log[0]['cache_hit']
    media.write_bytes(b'two')
    run()
    run('different instructions')
    subject.configuration['revision'] = 'b'
    run('different instructions')
    assert len(calls) == 4


def test_random_subject_handles_all_advertised_controls():
    queries = [selection(), slider(),
               {'type': 'multi-choice', 'tag': 'choice', 'prompt': '', 'option': ['a', 'b']},
               {'type': 'ranking', 'tag': 'rank', 'prompt': '', 'option': ['a', 'b']},
               {'type': 'textbox', 'tag': 'text', 'prompt': ''},
               {'type': 'multi-slider', 'tag': 'sliders', 'prompt': '', 'option': ['a', 'b'],
                'slider_config': {'min': 0.25, 'max': 1.25, 'step': 0.25}}]
    session = EMLSession([Screen('test', [], queries)])
    RandomEMLSubject().interact(session)
    session.assert_complete()
    assert session.responses[0]['error'] is None


def test_qwen_preparation_preserves_images_video_metadata_and_context_limit():
    from brainscore.models.qwen3_vl_eml.model import InferenceConfig, prepare_inputs
    calls = {}
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            calls['messages'] = messages
            return 'chat'
        def __call__(self, **kwargs):
            calls['inputs'] = kwargs
            return {'input_ids': np.zeros((1, 12))}
    def loader(messages, **kwargs):
        assert kwargs['return_video_metadata'] and kwargs['image_patch_size'] == 16
        return ['image1', 'image2'], [('frames', {'fps': 8})], {'fps': [8]}
    messages = [{'role': 'user', 'content': [{'type': 'image', 'image': 'a'},
                                            {'type': 'image', 'image': 'b'},
                                            {'type': 'video', 'video': 'c'}]}]
    prepare_inputs(messages, Processor(), loader, InferenceConfig())
    assert calls['inputs']['images'] == ['image1', 'image2']
    assert calls['inputs']['video_metadata'] == [{'fps': 8}]
    assert calls['inputs']['do_resize'] is False
    assert 'fps' not in messages[0]['content'][2]
    video = calls['messages'][0]['content'][2]
    assert video['min_pixels'] <= video['max_pixels']
    with pytest.raises(ProtocolError, match='No history was truncated'):
        prepare_inputs(messages, Processor(), loader, InferenceConfig(max_context_tokens=20))


def test_qwen_typed_grammar_keeps_full_binary_vector():
    import re
    from brainscore.harnesses.eml import response_schema
    from brainscore.models.qwen3_vl_eml.model import response_regex
    query = selection()
    query['option'] = [f'Brick {i}' for i in range(20)] + ['None']
    regex = response_regex(response_schema([query]))
    raw = json.dumps({'selected': [1, 0] * 10 + [0]})
    assert re.fullmatch(regex, raw)
    assert not re.fullmatch(regex, json.dumps({'selected': [1] * 5}))
    assert not re.fullmatch(regex, json.dumps({'selected': [2] * 21}))
    assert re.fullmatch(regex, '{"selected":null}')


def test_qwen_lmfe_accepts_all_binary_array_elements():
    lmfe = pytest.importorskip('lmformatenforcer')
    from brainscore.harnesses.eml import response_schema
    from brainscore.models.qwen3_vl_eml.model import response_regex
    query = selection()
    query['option'] = [f'Brick {i}' for i in range(20)] + ['None']
    parser = lmfe.RegexParser(response_regex(response_schema([query])))
    raw = json.dumps({'selected': [1, 0] * 10 + [0]})
    for character in raw:
        assert character in parser.get_allowed_characters()
        parser = parser.add_character(character)
    assert parser.can_end()


def test_qwen_cpu_rejection_precedes_weight_download(monkeypatch):
    import torch
    from brainscore.models.qwen3_vl_eml.model import get_model
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    def unexpected(*args, **kwargs):
        raise AssertionError('Weight preflight reached on a CPU host')
    monkeypatch.setattr('brainscore.models._downloads.hf_preflight', unexpected)
    with pytest.raises(RuntimeError, match='CUDA'):
        get_model()


@pytest.fixture
def local_study():
    from brainscore.data.zhou2023mental.data import study_root
    try:
        root = study_root()
    except (FileNotFoundError, RuntimeError):
        pytest.skip('Local Mental Jenga study not installed')
    if not (root / 'exp1/config.json').is_file():
        pytest.skip('Local Mental Jenga study not installed')
    return root


@pytest.mark.integration
@pytest.mark.parametrize('experiment,condition', [(e, c) for e in (1, 2, 3)
                         for c in (('selection', 'prediction', 'responsibility') if e < 3
                                   else ('prediction', 'responsibility'))])
def test_full_coggym_condition(local_study, experiment, condition):
    from brainscore.benchmarks.zhou2023mental.benchmark import MentalJenga
    benchmark = MentalJenga(experiment, condition)
    subject = RandomEMLSubject()
    score = benchmark(subject)
    assert score.attrs['complete']
    assert score.attrs['invalid_responses'] == 0
    assert score.attrs['n_target_trials'] == (41 if experiment == 1 else 42)
    assert len(score.attrs['catch_responses']) == 1
    assert subject.history == []  # Reset after each simulated participant.
    assert np.isnan(float(benchmark.ceiling))


@pytest.mark.integration
def test_invalid_main_response_prevents_selective_score(local_study):
    from brainscore.benchmarks.zhou2023mental.benchmark import MentalJenga
    score = MentalJenga(1, 'selection')(EMLSubject('bad', lambda *_: '{}', configuration={}))
    assert np.isnan(float(score))
    assert score.attrs['invalid_responses'] == 42
    assert not score.attrs['complete']


@pytest.mark.integration
def test_original_cannot_silently_fall_back_to_coggym(local_study, tmp_path):
    from brainscore.data.zhou2023mental.data import load_bundle
    from brainscore.benchmarks.zhou2023mental.protocol import build_screens
    bundle = load_bundle(1, local_study)
    bundle['root'] = tmp_path / 'exp1'
    with pytest.raises(ProtocolError, match='not prepared'):
        build_screens(bundle, 'selection', protocol='original')


def test_scoring_weights_bricks_and_reports_none_separately():
    import xarray as xr
    from brainscore.benchmarks.zhou2023mental.benchmark import MentalJenga
    benchmark = object.__new__(MentalJenga)
    benchmark.targets = xr.DataArray([0, 1, 0, 1, 0, 0], dims=['presentation'], coords={
        'stimulus_id': ('presentation', ['a'] * 3 + ['b'] * 3),
        'query_tag': ('presentation', ['selected'] * 6),
        'option_index': ('presentation', [0, 1, 2] * 2),
        'option_text': ('presentation', ['Brick 1', 'Brick 2', 'None'] * 2),
    }, attrs={'ceiling_status': 'unavailable'})
    benchmark.screens = [Screen(sid, [], [selection()]) for sid in ['a', 'b']]
    benchmark.physical_outcomes = {}
    benchmark.protocol, benchmark.sequence, benchmark.provenance = 'coggym', 'seq_1', {}
    session = EMLSession(benchmark.screens)
    values = iter(['{"selected":[0,1,0]}', '{"selected":[1,0,0]}'])
    EMLSubject('fixture', lambda *_: next(values), configuration={}).interact(session)
    score = benchmark._score(session)
    assert float(score) == pytest.approx(1)
    assert score.attrs['n_scored_values'] == 4
    assert score.attrs['rmse'] == 0
    assert score.attrs['none_rmse'] == 0


@pytest.mark.integration
@pytest.mark.parametrize('experiment,condition', [(e, c) for e in (1, 2, 3)
                         for c in (('selection', 'prediction', 'responsibility') if e < 3
                                   else ('prediction', 'responsibility'))])
def test_full_original_condition(local_study, experiment, condition):
    if not (local_study / f'original/exp{experiment}/provenance.json').is_file():
        pytest.skip('Prepared original assets not installed')
    from brainscore.benchmarks.zhou2023mental.benchmark import MentalJenga
    class ScriptedChecks(RandomEMLSubject):
        """Testing oracle for check branches only; never a model baseline."""
        def _generate(self, messages, schema):
            values = json.loads(super()._generate(messages, schema))
            for tag, spec in schema['properties'].items():
                if tag.startswith('check_'):
                    options = spec['properties']['option_text']['enum']
                    answer = next(o for o in options if o in ('red', 'stable', 'red and black'))
                    values[tag] = {'idx': options.index(answer), 'option_text': answer}
            return json.dumps(values)
    benchmark = MentalJenga(experiment, condition, 'original')
    score = benchmark(ScriptedChecks())
    assert score.attrs['complete'] and score.attrs['invalid_responses'] == 0
    assert score.attrs['n_target_trials'] == (41 if experiment == 1 else 42)
    roles = [s.role for s in benchmark.screens]
    assert ('quiz' in roles) == (experiment == 3)
    assert roles[-1] == ('trial' if experiment == 3 else 'check')
    videos = [v for s in benchmark.screens for v in s.stimuli if v['input_type'] == 'video']
    assert len(videos) == 5


@pytest.mark.integration
def test_original_manifest_tampering_and_coverage(local_study, tmp_path):
    import hashlib
    import shutil
    from brainscore.data.zhou2023mental.data import load_bundle
    from brainscore.benchmarks.zhou2023mental.protocol import build_screens
    source = local_study / 'original/exp1'
    if not (source / 'provenance.json').is_file():
        pytest.skip('Prepared original assets not installed')
    root = tmp_path / 'original/exp1'
    shutil.copytree(source, root)
    bundle = load_bundle(1, local_study)
    bundle['root'] = tmp_path / 'exp1'
    config_path = root / 'config.json'
    config = json.loads(config_path.read_text())
    config['experimentFlow'][0]['sequences'][0]['blocks'][1].pop()
    config_path.write_text(json.dumps(config))
    with pytest.raises(ProtocolError, match='checksum mismatch'):
        build_screens(bundle, 'selection', protocol='original')
    manifest_path = root / 'provenance.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['files']['config.json'] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ProtocolError, match='item set'):
        build_screens(bundle, 'selection', protocol='original')


@pytest.mark.integration
def test_standard_scoring_metadata_preserves_protocol_variant(local_study):
    from brainscore import score
    from brainscore.benchmarks.zhou2023mental.benchmark import MentalJenga
    result = score(RandomEMLSubject(), MentalJenga(1, 'prediction'), check_mem=False)
    assert result.attrs['protocol'] == 'behavior:generation'
    assert result.attrs['experiment_protocol'] == 'coggym'
    assert result.attrs['physical_rmse'] >= 0


def test_typed_grammar_rules_out_index_label_disagreement():
    """A mismatched idx/option_text costs the condition its score, so the
    grammar must not be able to produce one; it still hides which is correct."""
    import re
    from brainscore.harnesses.eml import response_schema
    from brainscore.models.qwen3_vl_eml.model import response_regex
    choice = {'type': 'multi-choice', 'tag': 'q', 'prompt': 'Choose.',
              'option': ['blue', 'yellow', 'red'], 'required': True}
    regex = response_regex(response_schema([choice]))
    for index, option in enumerate(choice['option']):
        assert re.fullmatch(regex, json.dumps({'q': {'idx': index, 'option_text': option}}))
    assert not re.fullmatch(regex, '{"q":{"idx":0,"option_text":"red"}}')
    assert not re.fullmatch(regex, '{"q":{"idx":2,"option_text":"blue"}}')


def test_typed_grammar_bounds_whitespace_runs():
    """Unbounded whitespace could burn the output budget before terminating."""
    import re
    from brainscore.harnesses.eml import response_schema
    from brainscore.models.qwen3_vl_eml.model import MAX_SPACE_RUN, response_regex
    regex = response_regex(response_schema([slider()]))
    assert re.fullmatch(regex, ' ' * MAX_SPACE_RUN + '{"rating":10}')
    assert not re.fullmatch(regex, ' ' * (MAX_SPACE_RUN + 1) + '{"rating":10}')
    assert not re.fullmatch(regex, '{"rating":10}' + '\n' * (MAX_SPACE_RUN + 1))


def test_qwen_builds_the_token_enforcer_table_once(monkeypatch):
    """Scanning a 150k-token vocabulary per trial is pure overhead."""
    import sys
    import types
    import torch
    import transformers
    from brainscore.models.qwen3_vl_eml import model as qwen

    builds, parsers = [], []
    enforcer = types.ModuleType('lmformatenforcer')
    enforcer.RegexParser = lambda regex: parsers.append(regex) or ('parser', regex)
    integration = types.ModuleType('lmformatenforcer.integrations.transformers')
    integration.build_token_enforcer_tokenizer_data = lambda tokenizer: builds.append(tokenizer) or 'table'
    integration.build_transformers_prefix_allowed_tokens_fn = lambda data, parser: (data, parser)
    utils = types.ModuleType('qwen_vl_utils')
    utils.process_vision_info = lambda *a, **k: (None, None, {})
    vision_process = types.ModuleType('qwen_vl_utils.vision_process')
    vision_process.get_video_reader_backend = lambda: 'torchvision'
    for name, module in [('lmformatenforcer', enforcer),
                         ('lmformatenforcer.integrations', types.ModuleType('lmformatenforcer.integrations')),
                         ('lmformatenforcer.integrations.transformers', integration),
                         ('qwen_vl_utils', utils),
                         ('qwen_vl_utils.vision_process', vision_process)]:
        monkeypatch.setitem(sys.modules, name, module)

    class Loaded:
        device = 'cuda:0'
        def eval(self):
            return self
        def generate(self, **kwargs):
            return torch.zeros((1, 14), dtype=torch.long)

    class Processor:
        tokenizer = 'tokenizer-object'
        def apply_chat_template(self, messages, **kwargs):
            return 'chat'
        def __call__(self, **kwargs):
            return {'input_ids': torch.zeros((1, 12), dtype=torch.long)}

    class Inputs(dict):
        def to(self, device):
            return self

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda *a: 'test-gpu')
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda *a: 0)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda *a: 0)
    monkeypatch.setattr('brainscore.models._downloads.hf_preflight', lambda *a, **k: {})
    monkeypatch.setattr('huggingface_hub.snapshot_download', lambda *a, **k: 'snapshot')
    monkeypatch.setattr(transformers.AutoProcessor, 'from_pretrained',
                        classmethod(lambda cls, *a, **k: Processor()))
    monkeypatch.setattr(transformers.Qwen3VLForConditionalGeneration, 'from_pretrained',
                        classmethod(lambda cls, *a, **k: Loaded()))
    monkeypatch.setattr(qwen, 'prepare_inputs', lambda *a, **k: Inputs(
        input_ids=torch.zeros((1, 12), dtype=torch.long)))
    monkeypatch.setattr('importlib.metadata.version', lambda name: 'test')
    monkeypatch.setattr(Processor, 'tokenizer', types.SimpleNamespace(decode=lambda *a, **k: '{"rating":3}'))

    subject = qwen.get_model()
    schema = __import__('brainscore.harnesses.eml', fromlist=['x']).response_schema([slider()])
    for _ in range(3):
        subject.generate([], schema)
    assert len(builds) == 1, 'the vocabulary table must be built once, not per trial'
    assert len(parsers) == 3, 'the per-question grammar is still rebuilt per trial'
    # Allocated bytes under-report the card's real footprint by about half, and
    # sizing a GPU from them alone picks one that is too small.
    assert set(subject.inference_metadata) == {
        'input_tokens', 'output_tokens', 'peak_gpu_bytes', 'peak_gpu_reserved_bytes'}
    # Different video decoders sample different frames, so resume must notice.
    assert subject.configuration['video_reader_backend'] == 'torchvision'


def test_test_trial_feedback_comes_from_the_referencing_flow_item(tmp_path, local_study):
    """EML attaches practice feedback to the flow item, not the reused trial."""
    from brainscore.data.zhou2023mental.data import load_bundle
    from brainscore.benchmarks.zhou2023mental.protocol import build_screens
    bundle = load_bundle(3, local_study)
    bundle = deepcopy(bundle)
    for item in bundle['instructions']:
        if item.get('type') == 'test_trial':
            item['feedback'] = 'Practice feedback from the flow item.'
    for trial in bundle['trials']:
        trial['feedback'] = 'Never shown: belongs to the reused trial.'
    screens, _ = build_screens(bundle, 'prediction')
    practice = next(s for s in screens if s.role == 'practice')
    assert practice.feedback == 'Practice feedback from the flow item.'

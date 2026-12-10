"""A registration wires each input and output that its model supports (Contract Rule 2.6).

Each check builds a registered model with stand-in towers (no weights), runs the newly wired ability through
``participate``, shows that an existing region still receives only its own input, and that a session the new
part cannot serve is refused before any tower runs (rule 2.4).
"""
from unittest.mock import MagicMock

import numpy as np
import pytest

from brainscore_core.streaming_helpers import neural_response
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

pytestmark = pytest.mark.unit


class Tower:
    """A stand-in extractor: its layer names; each call is logged and answers ones."""

    def __init__(self, name, layers, log):
        self.name, self._layers, self.log = name, list(layers), log

    def layer_names(self):
        return list(self._layers)

    def __call__(self, stimuli, layers, **_):
        self.log.append((self.name, tuple(layers)))
        ids = list(stimuli['stimulus_id'])
        return NeuroidAssembly(np.ones((len(ids), len(layers))), dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', ids), 'stimulus_path': ('presentation', ids),
            'neuroid_id': ('neuroid', list(layers)), 'layer': ('neuroid', list(layers))})


def sentences():
    table = StimulusSet({'stimulus_id': ['t0', 't1'], 'sentence': ['a real word', 'blick']})
    table.identifier = 'made-up-sentences'
    return table


def pictures(tmp_path):
    paths = [tmp_path / f'p{i}.png' for i in range(2)]
    for path in paths:
        path.write_bytes(b'')
    table = StimulusSet({'stimulus_id': ['p0', 'p1'], 'image_file_name': [str(p) for p in paths]})
    table.identifier = 'made-up-pictures'
    table.stimulus_paths = dict(zip(table['stimulus_id'], table['image_file_name']))
    return table


# --- A5: the CLIP pairs record the language system from CLIP's text tower ---------------------------------------

CLIP_PAIRS = ['clip-wav2vec2', 'random-clip-wav2vec2', 'clip-random-wav2vec2', 'random-clip-random-wav2vec2']


def _clip_pair(identifier, monkeypatch, log):
    from brainscore.models.clip_vit_b_32 import model as family
    from brainscore.models.multimodal_av_clip_wav2vec2 import model as registration
    built = {}

    def text_extractor(clip_model, clip_processor, identifier):
        built['text'] = (clip_model, identifier)
        return Tower('text', [f'encoder.layers.{i}' for i in range(12)], log)

    monkeypatch.setattr(family, 'load_clip', lambda random_init=False: (MagicMock(name='clip'), MagicMock()))
    monkeypatch.setattr(family, 'picture_extractor',
                        lambda *a, **k: Tower('vision', [f'encoder.layers.{i}{part}' for i in range(12) for part in ('', '.mlp.activation_fn')], log))
    monkeypatch.setattr(family, 'text_extractor', text_extractor)
    monkeypatch.setattr(registration, 'build_audio_wrapper',
                        lambda *a, **k: (Tower('audio', [f'encoder.layers.{i}' for i in range(12)], log), None))
    return registration.get_model(identifier), built


@pytest.mark.parametrize('identifier', CLIP_PAIRS)
def test_a_clip_pair_records_the_language_system_from_its_text_tower(identifier, monkeypatch, tmp_path):
    from brainscore.models.clip_vit_b_32.model import REGION_LAYER_MAP as CLIP
    log = []
    subject, built = _clip_pair(identifier, monkeypatch, log)
    assert 'text' in subject.in_channels and 'neural:language_system' in subject.out_channels
    assert built['text'][1] == f'{identifier}-text'          # its own store name, as its picture tower has
    neural_response(subject, sentences(), ['neural:language_system'])
    assert log == [('text', (CLIP['language_system'],))]
    log.clear()
    neural_response(subject, pictures(tmp_path), ['neural:IT'])    # a picture region still sees only the picture
    assert log == [('vision', (CLIP['IT'],))]


def test_a_clip_pair_refuses_a_picture_region_on_sentences_before_any_tower(monkeypatch):
    log = []
    subject, _ = _clip_pair('clip-wav2vec2', monkeypatch, log)
    with pytest.raises(Exception):
        neural_response(subject, sentences(), ['neural:IT'])
    assert log == []


# --- A1 acts, A2, A3, A4: the grid game (and a task on a screen) through the shared policy parts -------------------

def play_grid(subject, channels=('vision:image',)):
    """One grid episode through ``participate`` on the board form ``channels``; returns the first move the
    environment got."""
    from brainscore.harnesses.grid_game import GridGameEnv, GridGameEnvironment
    from brainscore_core.streaming_helpers import environment_session
    session = environment_session(GridGameEnvironment(GridGameEnv(size=3, seed=0), channels=channels),
                                  require_specs=True)
    subject.participate(session)
    assert session.complete
    return session.source.action_events[0]


class Reply:
    """A stand-in ``reply`` part: logs the parts of each prompt and answers the action 1."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(tuple(prompt.names))
        return 'Action: 1'


QWEN25_VL = ['qwen2.5-vl-3b', 'qwen2.5-vl-3b-bf16', 'qwen2.5-vl-3b-vwfa', 'qwen2.5-vl-7b', 'qwen2.5-vl-7b-vwfa']


def _qwen25_vl(identifier, monkeypatch, reply):
    import brainscore
    from brainscore.model_helpers import replies, text_wrapper, vlm_vision_wrapper, intervention, provenance
    from brainscore.models.qwen25_vl_3b import model as registration
    log = []
    monkeypatch.setattr(registration, 'load_qwen', lambda identifier, size: (MagicMock(), MagicMock(), {}))
    monkeypatch.setattr(registration, '_bf16_provenance', lambda *a: {})
    monkeypatch.setattr(vlm_vision_wrapper, 'VLMVisionWrapper',
                        lambda **k: Tower('vision', [f'blocks.{i}{part}' for i in range(32)
                                                     for part in ('', '.mlp.hidden')], log))
    monkeypatch.setattr(text_wrapper, 'TextWrapper', lambda **k: Tower('text', [f'layers.{i}' for i in range(36)], log))
    monkeypatch.setattr(replies, 'chat_parts', lambda *a, **k: (reply, lambda *a, **k: None))
    monkeypatch.setattr(intervention, 'build_pytorch_intervention', lambda module: (lambda change: None))
    return brainscore.model_registry[identifier]()


@pytest.mark.parametrize('identifier', QWEN25_VL)
def test_a_qwen25_vl_model_plays_the_grid_game_and_acts_on_a_screen_by_its_reply(identifier, monkeypatch):
    reply = Reply()
    subject = _qwen25_vl(identifier, monkeypatch, reply)
    assert {'motor', 'motor:key', 'motor:pointer'} <= subject.out_channels
    assert 'vision:video' not in subject.in_channels           # no clips: the screen task's last screen only
    assert play_grid(subject).payload == 1
    assert reply.prompts and all('image' in names for names in reply.prompts)    # the frame is shown


def test_an_act_named_on_the_action_line_is_a_move(monkeypatch):
    """The answer form of qwen2.5-vl-3b, ``Action: right``, reaches the grid game as the move right."""
    subject = _qwen25_vl('qwen2.5-vl-3b', monkeypatch, lambda prompt: 'Action: right')
    move = play_grid(subject)
    assert move.payload == 3 and move.meta['valid']


def test_qwen36_plays_the_grid_game_and_keeps_its_clips(monkeypatch):
    import sys
    import transformers  # noqa: F401  (the stand-in class goes into the loaded package)
    import brainscore
    from brainscore.model_helpers import replies, text_wrapper, vlm_vision_wrapper, vlm_video_wrapper, intervention
    from brainscore.model_helpers import downloads as _downloads
    from brainscore.models.qwen36_27b import model as registration
    reply, log, blocks = Reply(), [], [f'blocks.{i}' for i in range(27)]
    monkeypatch.setattr(_downloads, 'hf_preflight', lambda *a, **k: {})
    monkeypatch.setitem(sys.modules['transformers'].__dict__, 'Qwen3_5ForConditionalGeneration', MagicMock())
    monkeypatch.setattr(sys.modules['transformers'], 'AutoProcessor', MagicMock())
    monkeypatch.setattr('brainscore_core.hf_compat.pin_image_processor', lambda p, *a, **k: p)
    monkeypatch.setattr(vlm_vision_wrapper, 'VLMVisionWrapper', lambda **k: Tower('vision', blocks, log))
    monkeypatch.setattr(vlm_video_wrapper, 'VLMVideoWrapper', lambda *a, **k: Tower('video', blocks, log))
    monkeypatch.setattr(text_wrapper, 'TextWrapper', lambda **k: Tower('text', ['layers.40'], log))
    monkeypatch.setattr(replies, 'chat_parts', lambda *a, **k: (reply, lambda *a, **k: None))
    monkeypatch.setattr(intervention, 'build_pytorch_intervention', lambda module: (lambda change: None))
    subject = brainscore.model_registry['qwen3.6-27b']()
    assert {'motor', 'motor:key', 'motor:pointer'} <= subject.out_channels and 'vision:video' in subject.in_channels
    assert play_grid(subject).payload == 1 and reply.prompts


def _api(identifier, monkeypatch):
    import brainscore
    from brainscore.model_helpers import api_behavioral
    from brainscore.models.api_closed.model import REGISTRY
    asked = []

    def call(model, system, messages, settings):
        asked.append([part['type'] for part in messages[0]['content']])
        return 'Action: 1'
    monkeypatch.setitem(api_behavioral.PROVIDERS, REGISTRY[identifier]['provider'], call)
    return brainscore.model_registry[identifier](), asked


@pytest.mark.parametrize('identifier', ['deepseek-chat-behavioral', 'deepseek-r1-behavioral',
                                        'llama-3.3-70b-behavioral'])
def test_a_text_api_model_plays_the_grid_game_from_the_text_board(identifier, monkeypatch):
    import brainscore
    subject, asked = _api(identifier, monkeypatch)
    assert 'motor' in subject.out_channels and 'observation' in subject.in_channels
    # The picture board: N/A before any request.
    assert np.isnan(float(brainscore.score(subject, brainscore.load_benchmark('GridGame-reach-5x5'),
                                           check_mem=False)))
    assert not asked
    assert play_grid(subject, channels=('text',)).payload == 1
    assert asked and all(parts == ['text'] for parts in asked)             # the board, no picture


@pytest.mark.parametrize('identifier', ['claude-opus-5-5-bedrock', 'gpt-4o-behavioral', 'qwen3-vl-235b-a22b-bedrock'])
def test_a_picture_api_model_plays_the_grid_game_from_the_frame(identifier, monkeypatch):
    subject, asked = _api(identifier, monkeypatch)
    assert {'motor', 'motor:key', 'motor:pointer'} <= subject.out_channels
    assert play_grid(subject).payload == 1
    assert asked and all('image' in parts for parts in asked)
    asked.clear()                                                          # the same model on the text board
    assert play_grid(subject, channels=('text',)).payload == 1
    assert asked and all(parts == ['text'] for parts in asked)


def test_a_causal_lm_subject_plays_the_grid_game_from_the_text_board(monkeypatch):
    from brainscore.model_helpers import causal_lm
    reply = Reply()
    monkeypatch.setattr(causal_lm, 'CausalLMParts', lambda *a, **k: MagicMock(reply=reply))
    monkeypatch.setattr(causal_lm, 'TextWrapper', lambda *a, **k: Tower('text', ['model.layers.23'], []))
    monkeypatch.setattr(causal_lm, 'build_pytorch_intervention', lambda module: (lambda change: None))
    subject = causal_lm.build_causal_lm_subject('made-up-lm', MagicMock(), MagicMock(),
                                                region_layer_map={'language_system': 'model.layers.23'})
    assert 'motor' in subject.out_channels
    assert play_grid(subject, channels=('text',)).payload == 1
    assert reply.prompts and all('image' not in p for p in reply.prompts)


def test_a_text_model_refuses_a_task_on_a_screen_before_any_request(monkeypatch):
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    subject, asked = _api('deepseek-chat-behavioral', monkeypatch)

    class Screen:
        identifier, trial_memory = 'made-up-screen-task', 'none'
        required_input_channels = frozenset({'instruction', 'observation', 'vision:image'})
        requested_output_channels = frozenset({'motor:key'})
    with pytest.raises(CompatibilityError):
        check_compatibility(subject, Screen())
    assert asked == []


# --- A6: the two pairs with a language model answer and record the language system --------------------------------

def _language_pair(identifier, monkeypatch, answered):
    """The pair with stand-in towers and answering parts; ``answered`` logs each answer's row columns."""
    import brainscore
    from brainscore.model_helpers import device
    from brainscore.models import _shared
    log = []

    def answer(stimulus_row, instruction, label_set):
        answered.append(stimulus_row['stimulus_id'])
        return label_set[0]
    parts = {'answer': answer, 'reply': lambda prompt: 'x', 'likelihood': lambda prompt, candidates: {}}
    vision_layers = ([f'blocks.{i}{part}' for i in range(32) for part in ('', '.mlp.hidden')] if 'qwen' in identifier
                     else [f'encoder.layers.{i}{part}' for i in range(40) for part in ('', '.mlp.activation_fn')])
    if 'qwen' in identifier:
        from brainscore.models.qwen25_vl_3b import model as family
        monkeypatch.setattr(family, 'load_qwen', lambda identifier, size: (MagicMock(), MagicMock(), {}))
    else:
        from brainscore.models.blip2_opt_2_7b import model as family
        monkeypatch.setattr(family, 'load_blip2', lambda identifier: (MagicMock(), MagicMock()))
        monkeypatch.setattr(device, 'select_device', lambda *a, **k: 'cpu')
    monkeypatch.setattr(family, 'picture_extractor', lambda *a, **k: Tower('vision', vision_layers, log))
    monkeypatch.setattr(family, 'text_extractor', lambda *a, **k: Tower('text', [f'layers.{i}' for i in range(36)], log))
    monkeypatch.setattr(family, 'answering_parts', lambda *a, **k: dict(parts))
    audio = lambda *a, **k: (Tower('audio', [f'encoder.layers.{i}' for i in range(12)], log), None)
    monkeypatch.setattr(_shared, 'build_audio_wrapper', audio)
    if 'blip2' in identifier:
        from brainscore.models.multimodal_av_blip2_wav2vec2 import model as registration
        monkeypatch.setattr(registration, 'build_audio_wrapper', audio)
    return brainscore.model_registry[identifier](), log


@pytest.mark.parametrize('identifier', ['blip2-wav2vec2', 'qwen2.5-vl-wav2vec2'])
def test_a_language_pair_answers_from_the_picture_and_records_the_language_system(identifier, monkeypatch, tmp_path):
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice
    from brainscore_core.streaming_helpers import behavioral_response
    answered = []
    subject, log = _language_pair(identifier, monkeypatch, answered)
    assert {'text', 'instruction'} <= subject.in_channels
    assert {'behavior:choice', 'behavior:text', 'neural:language_system'} <= subject.out_channels
    neural_response(subject, sentences(), ['neural:language_system'])
    assert log == [('text', ('layers.28',))]
    log.clear()
    neural_response(subject, pictures(tmp_path), ['neural:IT'])        # a picture region still sees only the picture
    assert [tower for tower, _ in log] == ['vision']
    choices = behavioral_response(subject, pictures(tmp_path), TaskContext(
        instruction='Is it a word?', response=Choice(['yes', 'no'])))
    assert np.asarray(choices.values).ravel().tolist() == [1.0, 0.0, 1.0, 0.0]     # 'yes' (the first label) twice
    assert answered == ['p0', 'p1']


@pytest.mark.parametrize('identifier', ['blip2-wav2vec2', 'qwen2.5-vl-wav2vec2'])
def test_a_language_pair_refuses_an_answer_from_sound_alone_before_any_part(identifier, monkeypatch):
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    answered = []
    subject, log = _language_pair(identifier, monkeypatch, answered)

    class Sounds:
        identifier, trial_memory = 'made-up-sound-choice', 'none'
        required_input_channels = frozenset({'audio', 'instruction'})
        requested_output_channels = frozenset({'behavior:choice'})
    with pytest.raises(CompatibilityError):     # the instruction is not a stimulus the answer reads
        check_compatibility(subject, Sounds())
    assert answered == [] and log == []


# --- The answering pass gets only the columns its part reads (output_inputs) ---------------------------------------

def buttons_shape(tmp_path, identifier='made-up-buttons'):
    """The task shape of Paugam2025-behavior-mario-buttons: a clip, a picture and a sound in each row."""
    for name in ('c0.mp4', 'c1.mp4', 'a0.wav', 'a1.wav'):
        (tmp_path / name).write_bytes(b'not read')
    from PIL import Image
    for i in range(2):
        Image.new('RGB', (4, 4), (i, 0, 0)).save(tmp_path / f'p{i}.png')
    table = StimulusSet({'stimulus_id': ['b0', 'b1'],
                         'video_path': [str(tmp_path / f'c{i}.mp4') for i in range(2)],
                         'image_path': [str(tmp_path / f'p{i}.png') for i in range(2)],
                         'audio_path': [str(tmp_path / f'a{i}.wav') for i in range(2)]})
    table.identifier = identifier
    table.stimulus_paths = dict(zip(table['stimulus_id'], table['image_path']))
    return table


class Buttons:
    identifier, trial_memory = 'made-up-buttons', 'none'
    required_input_channels = frozenset({'vision:video', 'vision:image', 'audio'})
    requested_output_channels = frozenset({'behavior:choice'})


def _buttons_session(tmp_path):
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice
    from brainscore_core.streaming_helpers import stimulus_session
    stimuli = buttons_shape(tmp_path)
    return stimulus_session(stimuli, ['behavior:choice'], TaskContext(
        fitting_stimuli=buttons_shape(tmp_path, 'made-up-buttons-fit'), instruction='Which buttons?',
        response=Choice(['left', 'right'])))


@pytest.mark.parametrize('identifier', ['blip2-wav2vec2', 'qwen2.5-vl-wav2vec2'])
def test_a_language_pair_answers_the_buttons_shape_from_the_picture(identifier, monkeypatch, tmp_path):
    from brainscore_core.compatibility import check_compatibility
    answered = []
    subject, log = _language_pair(identifier, monkeypatch, answered)
    rows = []
    answer = subject._answer
    subject._answer = lambda stimulus_row, **kw: rows.append(set(stimulus_row.index)) or answer(stimulus_row, **kw)
    match = check_compatibility(subject, Buttons())
    assert match.consumed_inputs == {'vision:image', 'audio'}
    session = _buttons_session(tmp_path)
    subject.participate(session)
    assert answered == ['b0', 'b1'] and log == []
    assert all('image_path' in row and 'audio_path' not in row for row in rows)    # the sound never reaches it
    assert np.asarray(session.collect('behavior:choice').values).ravel().tolist() == [1.0, 0.0, 1.0, 0.0]


def _gpt_4o(monkeypatch, tmp_path, calls):
    from brainscore.model_helpers import api_behavioral
    from brainscore.models.api_closed import model as api_closed
    monkeypatch.setitem(api_behavioral.PROVIDERS, 'openai',
                        lambda model, system, messages, settings: calls.append(messages) or 'left')
    monkeypatch.setattr(api_closed, '_CACHE_ROOT', str(tmp_path / 'cache'))
    return api_closed.get_model('gpt-4o-behavioral')


def test_gpt_4o_answers_the_buttons_shape_from_the_picture_offline(monkeypatch, tmp_path):
    from brainscore_core.compatibility import check_compatibility
    calls = []
    subject = _gpt_4o(monkeypatch, tmp_path, calls)
    # The model takes pictures, not clips (it states no adaptation of a clip to pictures).
    assert check_compatibility(subject, Buttons()).consumed_inputs == {'vision:image'}
    session = _buttons_session(tmp_path)
    subject.participate(session)
    assert len(calls) == 2
    # each request shows the picture and no other medium
    assert all([part['type'] for part in m[-1]['content']] == ['text', 'image'] for m in calls)
    assert session.collect('behavior:choice').sizes['presentation'] == 2


@pytest.mark.parametrize('present', [None, ('image',)])
def test_gpt_4o_answers_a_picture_and_clip_table_from_the_picture(monkeypatch, tmp_path, present):
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Text
    from brainscore_core.streaming_helpers import stimulus_session
    calls = []
    subject = _gpt_4o(monkeypatch, tmp_path, calls)
    stimuli = buttons_shape(tmp_path).drop(columns=['audio_path'])
    stimuli = StimulusSet(stimuli)
    stimuli.identifier = 'made-up-picture-clip'
    session = stimulus_session(stimuli, ['behavior:text'], TaskContext(
        instruction='Say what you see.', response=Text(max_tokens=8), present=present))
    subject.participate(session)
    assert len(calls) == 2


def test_gpt_4o_takes_no_clips_so_a_clip_task_is_na_before_any_request(monkeypatch, tmp_path):
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    calls = []
    subject = _gpt_4o(monkeypatch, tmp_path, calls)

    class Clips:
        identifier, trial_memory = 'made-up-clips', 'none'
        required_input_channels = frozenset({'vision:video'})
        requested_output_channels = frozenset({'behavior:text'})
    with pytest.raises(CompatibilityError):
        check_compatibility(subject, Clips())
    assert calls == []


def test_an_answer_part_that_reads_pictures_refuses_trials_with_only_a_clip_before_any_request(tmp_path):
    """A table whose trials show only what the answer part does not read is refused, never answered from the
    instruction alone (pre-flight makes such a pair N/A when the benchmark states its inputs)."""
    from brainscore import BrainScoreModel
    from brainscore_core.compatibility import ExecutionNotFeasibleError
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Text
    from brainscore_core.streaming_helpers import stimulus_session
    calls = []
    subject = BrainScoreModel('pictures-answer', in_channels={'vision:image', 'vision:video', 'text'},
                              reply=lambda prompt: calls.append(prompt) or 'left',
                              output_inputs={'behavior:text': {'vision:image', 'text'}})
    stimuli = StimulusSet(buttons_shape(tmp_path)[['stimulus_id', 'video_path']])
    stimuli.identifier = 'made-up-clips'
    session = stimulus_session(stimuli, ['behavior:text'], TaskContext(
        instruction='Say what you see.', response=Text(max_tokens=8)))
    with pytest.raises(ExecutionNotFeasibleError, match='show only'):
        subject.participate(session)
    assert calls == []


def test_a_pair_with_no_stated_answer_inputs_sees_the_whole_row(tmp_path):
    from brainscore import BrainScoreModel
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice
    from brainscore._model.behavioral import answered_columns
    subject = BrainScoreModel('any-input', in_channels={'vision:image', 'audio'},
                              answer=lambda stimulus_row, instruction, label_set: label_set[0])
    stimuli = buttons_shape(tmp_path)
    task = TaskContext(instruction='?', response=Choice(['a', 'b']))
    assert answered_columns(subject, task, stimuli, ['behavior:choice']) is stimuli

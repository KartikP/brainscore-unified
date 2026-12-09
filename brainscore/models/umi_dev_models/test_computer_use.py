"""Qwen3-VL's computer-use format: the reader and its translation to motor acts (offline)."""
import json

import pytest

from brainscore.models.umi_dev_models.computer_use import MAX_ACTS, SYSTEM, read

pytestmark = pytest.mark.unit
SIZE = (1024, 768)


def call(**arguments):
    return '<tool_call>\n' + json.dumps({'name': 'computer_use', 'arguments': arguments}) + '\n</tool_call>'


class _Rows:
    """An environment that sends ``rows``, one a step, then ends."""

    def __init__(self, rows):
        self.rows = list(rows)

    def reset(self, **_):
        self._left = iter(self.rows)
        return next(self._left)

    def step(self, outputs):
        row = next(self._left, None)
        return ({}, 'terminal') if row is None else (row, None)


def _in_session(policy, rows, form='motor:key'):
    """Each answer of ``policy`` to ``rows``, sent through ``participate`` in an environment session that requests
    ``form``."""
    from brainscore import BrainScoreModel
    from brainscore_core.streaming_helpers import environment_session
    answers = []
    subject = BrainScoreModel('rows', policy=lambda row: answers.append(policy(row)) or answers[-1],
                              policy_in_channels=('vision:image', 'vision:video', 'instruction', 'observation'),
                              policy_out_channels=(form,))
    subject.participate(environment_session(_Rows(rows), [form], action_channel=form))
    return answers


def test_a_click_on_the_grid_lands_on_the_face_in_pixels():
    acts, problems = read(call(action='left_click', coordinate=[680, 170]), 'motor:pointer', (0, 0), SIZE)
    assert problems == [] and acts == [{'act': 'move', 'x': 696.32, 'y': 130.56}, {'act': 'down'}, {'act': 'up'}]


def test_a_drag_starts_where_the_pointer_is_and_calls_run_in_order():
    reply = call(action='mouse_move', coordinate=[789, 633]) + '\n' + call(action='left_click_drag', coordinate=[500, 500])
    acts, _ = read(reply, 'motor:pointer', (0, 0), SIZE)
    assert [a['act'] for a in acts] == ['move', 'down', 'stroke', 'up'] and acts[2]['points'] == [[512.0, 384.0]]


def test_double_and_triple_clicks_are_clicks_in_place():
    acts, _ = read(call(action='double_click', coordinate=[500, 500]), 'motor:pointer', (0, 0), SIZE)
    assert [a['act'] for a in acts] == ['move', 'down', 'up', 'down', 'up']


def test_keys_map_to_w3c_codes_and_release_in_reverse():
    acts, _ = read(call(action='key', keys=['Return']), 'motor:key', (0, 0), SIZE)
    assert acts == [{'act': 'press', 'key': 'Enter'}, {'act': 'release', 'key': 'Enter'}]
    acts, _ = read(call(action='key', keys=['left']), 'motor:key', (0, 0), SIZE)
    assert acts[0] == {'act': 'press', 'key': 'ArrowLeft'}


@pytest.mark.parametrize('reply, named', [
    (call(action='right_click', coordinate=[1, 1]), 'right_click'),
    (call(action='key', keys=['F13']), 'F13'),
    (call(action='left_click', coordinate=[1, 1]), 'left_click'),          # a pointer action on the key form
    ('I will click the face.', 'tool_call'),
    (call(action='wait', time=0.01) * (MAX_ACTS + 1), 'at most'),
])
def test_what_the_task_cannot_take_is_an_invalid_answer_with_its_name(reply, named):
    acts, problems = read(reply, 'motor:key', (0, 0), SIZE)
    assert acts is None and named in problems[0]


def test_the_system_turn_is_the_authors_tool_specification():
    assert SYSTEM.startswith('You are a helpful assistant.\n\n# Tools') and "The screen's resolution is 1000x1000." in SYSTEM


def test_a_subject_takes_part_in_its_own_format_through_participate():
    import numpy as np
    from brainscore.models.umi_dev_models.computer_use import computer_use_policy
    prompts = []
    policy = computer_use_policy(lambda prompt: prompts.append(prompt) or call(action='key', keys=['left']))
    row = {'vision:image': np.zeros((48, 64, 3), np.uint8), 'instruction': 'This task takes keyboard actions only.',
           'observation': {}}
    ((event,),) = [answer.values() for answer in _in_session(policy, [row])]
    assert event.payload == [{'act': 'press', 'key': 'ArrowLeft'}, {'act': 'release', 'key': 'ArrowLeft'}]
    assert any('keyboard actions only' in value for kind, value in prompts[0].parts if kind == 'text')


def test_frames_as_video_gives_every_frame_of_the_turn_as_one_lossless_clip_through_participate():
    import numpy as np
    from brainscore.model_helpers.vlm_video_wrapper import read_clip
    from brainscore.models.umi_dev_models.computer_use import computer_use_policy
    screen = np.zeros((48, 64, 3), np.uint8)
    times = [1000 * k / 60 for k in range(1, 15)]
    rows = [{'vision:image': screen, 'observation': {}},
            {'vision:image': screen, 'vision:video': np.full((14, 384, 512, 3), 64, np.uint8),
             'observation': {'frame_t_ms': times}}]
    shown, seen = [], []

    def reply(prompt):
        kinds = [kind for kind, _ in prompt.parts]
        if 'video' in kinds:      # read while the turn's clip exists
            shown.append(read_clip(prompt.parts[kinds.index('video')][1]))
        seen.append(kinds)
        return call(action='wait', time=0.25)
    policy = computer_use_policy(reply, frames_as='video')
    _in_session(policy, rows)
    (frames, rate), = shown
    assert 'video' in seen[1] and seen[1].count('image') == 1
    assert abs(rate - 60.0) < 0.01 and frames.shape == (14, 384, 512, 3) and len(policy.trace[1]['frames_shown']) == 14


def test_frames_as_video_keeps_the_frames_exactly_and_states_the_form():
    import numpy as np
    from brainscore.model_helpers.vlm_video_wrapper import read_clip
    from brainscore.models.umi_dev_models.computer_use import computer_use_policy
    video = (np.random.default_rng(0).random((15, 384, 512, 3)) * 255).astype(np.uint8)
    row = {'vision:image': np.zeros((768, 1024, 3), np.uint8), 'vision:video': video,
           'observation': {'task': 'Answer.', 'frame_t_ms': [16.667 * k for k in range(1, 16)]}}
    clips = []

    def reply(prompt):
        clips.extend(read_clip(value) for kind, value in prompt.parts if kind == 'video')
        return call(action='key', keys=['left'])
    policy = computer_use_policy(reply, frames_as='video')
    _in_session(policy, [row])
    (frames, rate), = clips
    assert np.array_equal(frames, video) and abs(rate - 60.0) < 0.01
    stills = []
    _in_session(computer_use_policy(lambda prompt: stills.append([k for k, _ in prompt.parts])
                                   or call(action='key', keys=['left'])), [row])
    assert 'video' not in stills[0] and stills[0].count('image') == 1 + 4      # default: the changed frames as pictures
    with pytest.raises(ValueError, match='frames_as'):
        computer_use_policy(reply, frames_as='film')


def test_the_native_path_states_itself_on_the_score():
    import numpy as np
    from brainscore.models.umi_dev_models.computer_use import computer_use_policy
    from brainscore_core.score_metadata import record_measures
    row = {'vision:image': np.zeros((48, 64, 3), np.uint8), 'instruction': 'Answer.', 'observation': {}}
    with record_measures() as record:
        _in_session(computer_use_policy(lambda prompt: call(action='key', keys=['left'])), [row])
    (entry,) = record.provenance
    assert '"act_path": "native"' in str(entry['parts'])


@pytest.mark.parametrize('native', [False, True])
def test_a_study_model_plays_a_grid_row_by_process_outside_a_session(native):
    """The study's policy parts as its builder composes them (no weights): outside a session a grid row goes to the
    grid policy, on the converted path and on the native one."""
    import numpy as np
    from brainscore import BrainScoreModel
    from brainscore.model_helpers.api_behavioral import build_api_policy, reply_client
    from brainscore.model_helpers.screen import screen_and_grid_parts
    from brainscore.models.umi_dev_models.computer_use import computer_use_policy

    def reply(prompt):
        return 'Action: 1'
    subject = BrainScoreModel('study-parts', **screen_and_grid_parts(
        reply, build_api_policy(reply_client(reply), 'qwen3-vl-8b_UMI-dev'), pictures=('vision:image', 'vision:video'),
        native=computer_use_policy(reply) if native else None))
    row = {'vision:image': np.zeros((8, 8, 3), np.uint8), 'instruction': 'reach the goal',
           'observation': {'legal_actions': {0: 'left', 1: 'right'}}}
    assert int(subject.process(row)['motor'].payload) == 1

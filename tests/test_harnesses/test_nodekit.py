"""The NodeKit harness with a stand-in at the child-process boundary (``tests.nodekit_stand_in``): no clone, no
nkl, no browser. The worker's own act translation runs on a stand-in of the nkl names it reads."""
import json
import subprocess

import numpy as np
import pytest

import brainscore.harnesses.nodekit as nodekit
from brainscore import BrainScoreModel
from tests.act_stand_ins import api_subject, in_session
from tests.nodekit_stand_in import program as _program, stand_in  # noqa: F401  (the NodeKit stand-in fixture)

pytestmark = pytest.mark.unit

def _keys(answer):
    """A policy that waits on the first screen and then presses ``answer``; it records what it saw."""
    seen = []

    def policy(row):
        seen.append(row)
        if len(seen) == 1:
            return {'motor:key': [{'act': 'wait', 'ms': 250}]}
        return {'motor:key': [{'act': 'press', 'key': answer}, {'act': 'release', 'key': answer}]}
    return policy, seen


def _subject(identifier, policy, form='motor:key'):
    return BrainScoreModel(identifier, policy=policy, policy_in_channels=('vision:image', 'vision:video', 'instruction', 'observation'),
                           policy_out_channels=(form,))


def test_a_subject_takes_part_through_participate_and_the_program_result_comes_back(stand_in):
    program = _program(stand_in / 'keys')
    policy, seen = _keys('ArrowLeft')
    result, environment, session = nodekit.play(_subject('keys', policy), program, form='motor:key',
                                                instructions='Answer with an arrow key.')
    assert result == [{'response': 'ArrowLeft', 'program': str(program)}]
    assert session.source.end_reason == 'terminal'
    picture = seen[0]['vision:image']
    assert picture.shape == (768, 1024, 3) and picture.dtype == np.uint8
    assert 'Answer with an arrow key.' in seen[0]['instruction']       # the harness's task rules end with the benchmark's
    assert seen[1]['observation']['t_ms'] == 250.0 and 'act_form' not in seen[1]['observation']
    # The frames since the last turn: one at each frame time the clock passed, at half size, with their times.
    assert seen[1]['vision:video'].shape == (14, 384, 512, 3) and len(seen[1]['observation']['frame_t_ms']) == 14
    assert 'vision:video' not in seen[0]
    assert seen[0]['observation']['turns_left'] == 20000 and seen[1]['observation']['turns_left'] == 19999


def test_the_pacing_is_frozen_by_default_and_a_setting(stand_in):
    program = _program(stand_in / 'keys')
    policy, seen = _keys('ArrowLeft')
    nodekit.play(_subject('keys', policy), program, form='motor:key')
    assert "The task's clock stops while you answer" in seen[0]['instruction']
    policy, seen = _keys('ArrowLeft')
    nodekit.play(_subject('keys', policy), program, form='motor:key', pacing='realtime')
    assert 'less 500 ms for the network' in seen[0]['instruction'] and seen[1]['observation']['t_ms'] > 250.0
    with pytest.raises(ValueError, match='pacing'):
        nodekit.play(_subject('keys', policy), program, form='motor:key', pacing='fast')


def test_dense_pacing_keeps_the_normal_action_limit(stand_in):
    policy, seen = _keys('ArrowLeft')
    result, environment, _ = nodekit.play(_subject('keys', policy), _program(stand_in / 'keys'), form='motor:key',
                                          pacing='dense', dense_step_ms=250)
    assert result is not None and environment.acts_per_step == 20       # a press and its release in one turn
    assert seen[0]['observation']['acts_per_step'] == 20


def test_an_act_of_the_other_form_is_refused_before_the_program_gets_it(stand_in):
    program = _program(stand_in / 'keys-only')
    with pytest.raises(ValueError, match='down'):
        nodekit.play(_subject('pointer', lambda row: {'motor:key': [{'act': 'down'}]}), program, form='motor:key')


def test_a_run_that_does_not_end_is_truncated_and_has_no_result(stand_in):
    program = _program(stand_in / 'waits')
    subject = _subject('waits', lambda row: {'motor:key': [{'act': 'wait', 'ms': 10}]})
    result, environment, session = nodekit.play(subject, program, form='motor:key', max_steps=3,
                                                record=stand_in / 'record', name='waits-run')
    assert result is None and session.source.end_reason == 'truncated' and environment.steps == 3
    assert environment.trace == stand_in / 'record' / 'waits' / 'submissions' / 'waits-run.json'
    assert json.loads(environment.trace.read_text())[0][2] == 'TraceStart'


def test_an_empty_answer_is_a_valid_no_act_and_none_is_invalid(stand_in):
    program = _program(stand_in / 'idle')
    answers = iter([[], None, [], None])
    subject = _subject('idle', lambda row: {'motor:key': next(answers)})
    result, environment, session = nodekit.play(subject, program, form='motor:key', max_steps=4)
    assert session.source.end_reason == 'truncated' and environment.invalid_steps == 2
    assert environment.steps == 4 and environment.t_ms == 0.0         # frozen: no act, no time


def test_a_subject_that_takes_only_pictures_gets_the_last_screen_only(stand_in):
    policy, seen = _keys('ArrowRight')
    subject = BrainScoreModel('pictures', policy=policy, policy_in_channels=('vision:image',),
                              policy_out_channels=('motor:key',))
    nodekit.play(subject, _program(stand_in / 'keys'), form='motor:key')
    assert all(set(row) == {'vision:image'} and row['vision:image'].shape == (768, 1024, 3) for row in seen)


def test_changed_frames_keeps_frames_that_differ_up_to_the_cap():
    from brainscore.model_helpers.screen import changed_frames
    video = np.zeros((10, 2, 2, 3), np.uint8)
    video[3:] = 1
    video[7:] = 2
    assert [at for at, _ in changed_frames(video, list(range(10)), None, 4)] == [0, 3, 7]
    video = np.arange(10, dtype=np.uint8)[:, None, None, None] * np.ones((10, 2, 2, 3), np.uint8)
    assert [at for at, _ in changed_frames(video, list(range(10)), video[0], 4)] == [1, 4, 6, 9]


def test_the_outputs_hold_the_act_form(stand_in):
    policy, _ = _keys('ArrowLeft')
    with pytest.raises(ValueError, match='act form'):
        nodekit.play(_subject('keys', policy), _program(stand_in / 'keys'), form='motor:key', outputs=['neural:IT'])


def test_chrome_on_linux_is_wrapped_once_with_the_gpu_flags(tmp_path):
    chrome = tmp_path / 'chrome'
    chrome.write_text('the program')
    nodekit.gpu_chrome(chrome)
    nodekit.gpu_chrome(chrome)
    assert (tmp_path / 'chrome.real').read_text() == 'the program'
    assert '--use-angle=vulkan' in chrome.read_text() and 'chrome.real' in chrome.read_text()


def test_a_run_stops_after_answers_in_a_row_that_give_no_act(stand_in):
    subject = _subject('mute', lambda row: {'motor:key': None})
    result, environment, session = nodekit.play(subject, _program(stand_in / 'mute'), form='motor:key')
    assert session.source.end_reason == 'truncated' and environment.stop_cause == 'invalid answers in a row'
    assert environment.steps == nodekit.MAX_INVALID_IN_A_ROW
    environment.reset()                 # a reused environment starts its next run with no count and no cause
    try:
        assert environment.stop_cause is None and environment.invalid_in_a_row == environment.same_in_a_row == 0
    finally:
        environment.close()


def test_the_agent_view_names_its_pictures_and_a_look_is_refused_in_the_participant_view(stand_in):
    seen = []

    def policy(row):
        seen.append(row)
        return {'motor:key': [{'act': 'look', 'id': 'patch'}, {'act': 'press', 'key': 'ArrowLeft'}]}
    subject = BrainScoreModel('looks', policy=policy, policy_in_channels=('vision:image', 'vision:video', 'observation'),
                              policy_out_channels=('motor:key',))
    nodekit.play(subject, _program(stand_in / 'keys'), form='motor:key', view='agent')
    assert set(seen[0]['vision:image']) == {'screen'} and 'vision:video' not in seen[0]
    assert seen[0]['observation']['view'] == 'agent'
    # The participant view does not serve a look: the step is refused (no act done, an invalid step, the reason
    # with the next row), and the run goes on.
    seen.clear()
    result, environment, _ = nodekit.play(subject, _program(stand_in / 'keys2'), form='motor:key', max_steps=2)
    assert result is None and environment.invalid_steps == 2
    assert 'look is not offered' in seen[1]['observation']['not_done']


def test_each_run_has_nkl_data_of_its_own_and_a_shared_home(stand_in):
    one = nodekit.NodeKitEnvironment(_program(stand_in / 'a'), form='motor:key').child_environment()
    two = nodekit.NodeKitEnvironment(_program(stand_in / 'b'), form='motor:key').child_environment()
    assert one['HOME'] == two['HOME'] and one['NKL_HOME'] != two['NKL_HOME']


def test_a_run_stops_after_the_same_acts_in_a_row(stand_in):
    subject = _subject('stuck', lambda row: {'motor:key': [{'act': 'press', 'key': 'Space'}]})
    result, environment, session = nodekit.play(subject, _program(stand_in / 'stuck'), form='motor:key')
    # The same acts on the same screen are a cycle of one step: the cycle rule stops it first (the 40-in-a-row
    # rule stops the same acts on screens that change).
    assert session.source.end_reason == 'truncated' and environment.stop_cause == 'a cycle of the same acts and screens'
    assert environment.steps == nodekit.CYCLE_REPEATS


def test_a_run_stops_after_a_cycle_of_the_same_acts_and_screens(stand_in):
    cycle = [[{'act': 'press', 'key': 'KeyA'}], [{'act': 'press', 'key': 'KeyB'}], [{'act': 'press', 'key': 'KeyC'}]]
    count = [0]

    def policy(row):
        count[0] += 1
        return {'motor:key': cycle[(count[0] - 1) % 3]}
    result, environment, session = nodekit.play(_subject('loop', policy), _program(stand_in / 'loop'), form='motor:key')
    assert session.source.end_reason == 'truncated' and environment.stop_cause == 'a cycle of the same acts and screens'
    assert environment.steps == 3 * nodekit.CYCLE_REPEATS


def test_a_cycle_needs_the_same_screens_too():
    same = [('a', 's1'), ('b', 's2')] * 5
    assert nodekit.repeats_a_cycle(same)
    assert not nodekit.repeats_a_cycle([('a', f's{i}') for i in range(10)])      # the same acts, new screens
    assert not nodekit.repeats_a_cycle([('null', 's')] * 10)                     # no act: the invalid-answer rule


def test_the_looks_nkl_keeps_are_a_stated_setting(stand_in):
    environment = nodekit.NodeKitEnvironment(_program(stand_in / 'a'), form='motor:key', view='agent', looks_kept=2)
    assert environment.looks_kept == 2
    with pytest.raises(ValueError, match='looks_kept'):
        nodekit.NodeKitEnvironment(_program(stand_in / 'b'), form='motor:key', looks_kept=-1)


# The screen policies: each takes every row the harness sends, in both views, and never raises on a reply.

WAIT = {'act': '{"act": "wait", "ms": 100}',
        'computer_use': '<tool_call>{"name": "computer_use", "arguments": {"action": "wait", "time": 0.1}}</tool_call>'}


def _screen_policy(kind, said, **settings):
    """The general act part (pixels: the stand-in screens are small) or Qwen3-VL's computer-use policy,
    answering ``said``."""
    from brainscore.model_helpers.screen import build_act_policy
    from brainscore.models.umi_dev_models.computer_use import computer_use_policy
    if kind == 'act':
        return build_act_policy(lambda prompt: said, position_grid=None, **settings)
    return computer_use_policy(lambda prompt: said, **settings)


def _screen_row(view, form='motor:key', size=(48, 64)):
    """A row as the harness sends it: the participant view's screen and frames, or the agent view's named pictures."""
    from brainscore_core.streaming import NamedStreams
    screen = np.zeros((*size, 3), np.uint8)
    seen = {'t_ms': 0.0, 'view': view}
    row = {'vision:image': screen, 'instruction': 'brief', 'observation': seen}
    if view == 'agent':
        row['vision:image'] = NamedStreams({'screen': screen, 'look:t1': screen + 1})
        seen['looks'] = {'t1': 0.0}
    else:
        row['vision:video'] = np.stack([screen, screen + 1])
        seen['frame_t_ms'] = [0.0, 16.7]
    return row


@pytest.mark.parametrize('view', ['participant', 'agent'])
@pytest.mark.parametrize('kind', ['act', 'computer_use'])
def test_a_screen_policy_takes_every_row_the_harness_sends_and_leaves_no_file(kind, view, stand_in, monkeypatch,
                                                                             tmp_path):
    import tempfile
    (tmp_path / 'temp').mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'temp'))
    policy = _screen_policy(kind, WAIT[kind])
    ((event,),) = [answer.values() for answer in in_session(policy, [_screen_row(view)])]
    assert event.payload == [{'act': 'wait', 'ms': 100}] and event.meta['valid']
    policy.reset()
    in_session(policy, [_screen_row(view)])
    policy.close()
    assert not list((tmp_path / 'temp').iterdir())          # the pictures of the episode are gone


@pytest.mark.parametrize('form, arguments', [
    ('motor:key', {'action': 'wait', 'time': 'soon'}), ('motor:key', {'action': 'wait', 'time': -1}),
    ('motor:key', {'action': 'wait', 'time': float('inf')}), ('motor:key', {'action': 'type', 'text': ''}),
    ('motor:key', {'action': 'key', 'keys': 5}), ('motor:pointer', {'action': 'left_click', 'coordinate': [float('nan'), 1]}),
    ('motor:pointer', {'action': 'mouse_move', 'coordinate': [1, 2, 3]})])
def test_a_reply_that_core_would_refuse_is_an_invalid_turn_of_the_computer_use_policy(form, arguments, stand_in,
                                                                                     monkeypatch):
    said = '<tool_call>' + json.dumps({'name': 'computer_use', 'arguments': arguments}) + '</tool_call>'
    policy = _screen_policy('computer_use', said)
    ((event,),) = [answer.values() for answer in in_session(policy, [_screen_row('agent')], form)]
    assert event.payload is None and event.meta['parse_error']
    policy.close()


def test_an_api_model_with_pictures_takes_the_participant_view_with_the_last_screen_only(stand_in, monkeypatch):
    import brainscore.models.api_closed.model as api_closed
    from brainscore.benchmarks.nodekit.benchmark import NodeKitBenchmark
    from brainscore_core.compatibility import check_compatibility
    prompts, replies = [], iter(['{"act": "wait", "ms": 250}',
                                 '{"act": "press", "key": "ArrowLeft"}\n{"act": "release", "key": "ArrowLeft"}'])
    monkeypatch.setattr(api_closed, 'build_api_reply',
                        lambda *a, **k: lambda prompt: prompts.append(prompt) or next(replies))
    subject = api_closed.get_model('claude-sonnet-5-5-bedrock')
    assert 'vision:video' not in subject.in_channels          # it takes pictures, not clips (no adaptation stated)
    check_compatibility(subject, NodeKitBenchmark('NodeKit.DriftingGabor', 'drifting-gabor', view='participant'))
    result, environment, _ = nodekit.play(subject, _program(stand_in / 'keys'), form='motor:key')
    assert result[0]['response'] == 'ArrowLeft' and environment.frames is False
    assert all(name != 'frame' for prompt in prompts for name in prompt.names)


# --- the general act part on NodeKit (the stand-in worker) ----------------------------------------------------------

def _text(prompt) -> str:
    """All the text of a prompt."""
    return '\n'.join(value for kind, value in prompt.parts if kind == 'text')


def test_the_general_act_part_takes_part_in_nodekit_with_the_harness_s_own_task_rules(stand_in, monkeypatch):
    subject, prompts = api_subject(monkeypatch, ['I look first.', '{"act": "wait", "ms": 250}',
                                                  '{"act": "press", "key": "ArrowLeft"}\n'
                                                  '{"act": "release", "key": "ArrowLeft"}'])
    result, environment, _ = nodekit.play(subject, _program(stand_in / 'keys'), form='motor:key',
                                          instructions='Answer with an arrow key.')
    assert result[0]['response'] == 'ArrowLeft' and environment.invalid_steps == 1
    # The part's grammar (the catalog's acts), then the harness's own words: no command syntax of nkl.
    assert '"press"' in _text(prompts[0]) and '"do"' not in _text(prompts[0])
    assert environment.system in _text(prompts[0]) and 'Answer with an arrow key.' in environment.system
    assert 'ArrowLeft' in environment.system and str(environment.acts_per_step) in environment.system
    assert 'turns_left' in environment.system                          # what the facts' turns_left means
    assert 'holds no act' in _text(prompts[1])                         # the reason, at the next turn
    assert [said for _, said in prompts[2].history] == ['I look first.', '{"act": "wait", "ms": 250}']


def test_the_general_act_part_keeps_eight_turns_in_the_agent_view(stand_in, monkeypatch):
    subject, prompts = api_subject(monkeypatch, [f'{{"act": "wait", "ms": {ms}}}' for ms in range(1, 11)])
    nodekit.play(subject, _program(stand_in / 'waits'), form='motor:key', view='agent', max_steps=10)
    assert [len(prompt.history) for prompt in prompts] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 8]
    assert all(kind == 'text' for earlier, _ in prompts[-1].history for kind, _ in earlier.parts)
    # The kept turns hold the facts and the reasons, no caption of a picture that is not sent again.
    assert all(name == 'turn' for earlier, _ in prompts[-1].history for name in earlier.names)


def test_a_step_the_task_cannot_take_is_refused_whole_and_counted_at_the_last_step_too(stand_in):
    many = [{'act': 'press', 'key': 'KeyA'}, {'act': 'release', 'key': 'KeyA'}] * 11       # 22 acts; a reply holds 20
    answers, reasons = iter([[{'act': 'press', 'key': 'F13'}], many, many]), []

    def policy(row):
        reasons.append(row['observation'].get('not_done'))
        return {'motor:key': next(answers)}
    _, environment, _ = nodekit.play(_subject('refused', policy), _program(stand_in / 'keys'), form='motor:key',
                                     max_steps=3, record=stand_in / 'r', name='run')
    # The environment keeps the counts: the refusal of the last step, which no row follows, is counted too.
    assert environment.refused_steps == environment.invalid_steps == 3
    assert reasons[0] is None and 'F13' in reasons[1] and '22' in reasons[2] and '20' in reasons[2]
    steps = [line[3]['acts'] for line in json.loads(environment.trace.read_text()) if line[2] == 'Step']
    assert steps[1:] == [[], []]                                        # no act of a refused reply is done


def test_a_reply_the_provider_stopped_is_an_invalid_step_counted_apart(stand_in, monkeypatch):
    from brainscore_core.streaming import StreamEvent
    filtered = StreamEvent('behavior:text', '', None, {'stop_reason': 'content_filtered'})
    cut = StreamEvent('behavior:text', 'I', None, {'stop_reason': 'max_tokens'})     # the token limit is not one
    wait = '{"act": "wait", "ms": 1}'
    runs, program = {}, _program(stand_in / 'waits')
    for name, replies in (('filtered', [wait, filtered, cut, wait]), ('none', [wait, 'no act', cut, wait])):
        subject, _ = api_subject(monkeypatch, replies)
        _, environment, _ = nodekit.play(subject, program, form='motor:key', max_steps=4)
        runs[name] = (environment.provider_stopped_steps, environment.invalid_steps, environment.steps)
    assert runs == {'filtered': (1, 2, 4), 'none': (0, 2, 4)}


def test_the_reason_of_a_refused_step_reaches_the_general_part_at_the_next_turn(stand_in, monkeypatch):
    subject, prompts = api_subject(monkeypatch, ['{"act": "press", "key": "F13"}', '{"act": "wait", "ms": 1}'])
    nodekit.play(subject, _program(stand_in / 'keys'), form='motor:key', max_steps=2)
    assert 'F13' in _text(prompts[1]) and 'nkl' not in _text(prompts[1])


def test_the_pointer_task_rules_name_no_position_frame(stand_in, monkeypatch):
    subject, _ = api_subject(monkeypatch, ['{"act": "wait", "ms": 1}'])
    _, environment, _ = nodekit.play(subject, _program(stand_in / 'points'), form='motor:pointer', max_steps=1)
    assert 'stroke' in environment.system and 'pixel' not in environment.system


# The worker's own act translation (it runs in nkl's environment), on a stand-in of the nkl names it reads.

def _worker(monkeypatch, fault=None):
    """The worker module with a stand-in of nkl: each nkl action is a tuple; the key table is nkl's, cut down.
    ``fault``: an error that nkl's key press raises (a fault of the library, not a refusal)."""
    import importlib
    import sys
    import types
    from types import SimpleNamespace

    def made(kind):
        def action(*fields):
            if fault is not None and kind == 'press':
                raise fault
            return (kind, *fields)
        return action
    fsim = types.ModuleType('nkl.fsim')
    fsim.Keyboard = SimpleNamespace(Press=made('press'), Release=made('release'))
    fsim.Pointer = SimpleNamespace(Move=made('move'), Down=made('down'), Up=made('up'))
    agents = types.ModuleType('nkl.agents')
    agents.keys, agents.Wait = lambda: ('KeyA', 'ShiftLeft', 'Enter', 'ArrowLeft'), made('wait')
    host = types.ModuleType('nkl._core.host.agents')
    host.MODIFIERS = ('ShiftLeft', 'ShiftRight')
    host.TYPED = {'a': ('KeyA', False), 'A': ('KeyA', True), 'c': ('KeyC', False), 'f': ('KeyF', False)}
    host.Stroke, host.TakeLook, host.to_scene = made('stroke'), made('look'), lambda x, y, frame, extent: (x, y)
    nkl = types.ModuleType('nkl')
    nkl.fsim, nkl.agents = fsim, agents
    for name, module in {'nkl': nkl, 'nkl.fsim': fsim, 'nkl.agents': agents, 'nkl._core': types.ModuleType('nkl._core'),
                         'nkl._core.host': types.ModuleType('nkl._core.host'), 'nkl._core.host.agents': host}.items():
        monkeypatch.setitem(sys.modules, name, module)
    return importlib.import_module('brainscore.harnesses.nodekit._worker')


def _context(held=()):
    from types import SimpleNamespace
    return SimpleNamespace(screen=SimpleNamespace(width=640, height=480), extent=(1024, 768),
                           body=SimpleNamespace(keyboard=SimpleNamespace(down=tuple(held))))


# What nkl's own reader said in these cases (the pinned wheel, nkl/_core/host/agents.py): "... (a W3C KeyboardEvent
# code nkl names)"; 'command 1 ({"do": "type", "text": "café"}): "é" can't be typed: ...'; "release ShiftLeft before
# typing" (not seen when the press came in the same reply); "(x, y) is off the screen, ...".
NKL_FORMS = ('nkl', '"do"', 'command 1', "can't be typed")


@pytest.mark.parametrize('acts, named', [
    ([{'act': 'press', 'key': 'F13'}], 'F13'),
    ([{'act': 'type', 'text': 'café'}], 'é'),
    ([{'act': 'press', 'key': 'ShiftLeft'}, {'act': 'type', 'text': 'a'}], 'ShiftLeft'),   # held by an act before it
    ([{'act': 'move', 'x': 700, 'y': 10}], '700'),                                        # off the 640-pixel picture
    ([{'act': 'stroke', 'points': [[10, 10], [10, 500]]}], '500'),
])
def test_the_worker_refuses_what_the_task_cannot_take_in_the_harness_s_words(monkeypatch, acts, named):
    worker = _worker(monkeypatch)
    with pytest.raises(worker.Refused) as refused:
        worker.actions(acts, _context())
    reason = str(refused.value)
    assert named in reason and acts[-1]['act'] in reason                # the catalog's act name
    assert not any(form in reason for form in NKL_FORMS)


def test_the_keys_held_follow_the_acts_of_the_step_in_order(monkeypatch):
    worker = _worker(monkeypatch)
    made = worker.actions([{'act': 'release', 'key': 'ShiftLeft'}, {'act': 'type', 'text': 'A'}],
                          _context(held=('ShiftLeft',)))
    assert ('press', 'KeyA') in made and made[0] == ('release', 'ShiftLeft')


def test_an_error_of_the_library_is_not_a_refusal(monkeypatch):
    worker = _worker(monkeypatch, fault=ValueError('a fault inside the library'))
    with pytest.raises(ValueError) as error:
        worker.actions([{'act': 'press', 'key': 'KeyA'}], _context())
    assert not isinstance(error.value, worker.Refused)


def test_a_text_model_is_na_on_a_pointer_task_before_any_compute(monkeypatch):
    import brainscore
    from brainscore.benchmarks.nodekit.benchmark import NodeKitBenchmark
    subject, prompts = api_subject(monkeypatch, [], identifier='deepseek-chat-behavioral')
    assert 'motor:key' in subject.out_channels and 'motor:pointer' not in subject.out_channels
    monkeypatch.setattr(nodekit, 'source', lambda: pytest.fail('N/A must clone and run nothing'))
    assert np.isnan(float(brainscore.score(subject, NodeKitBenchmark('NodeKit.TripletSimilarity',
                                                                    'triplet-similarity'))))
    assert prompts == []


def test_a_clone_that_fails_gives_the_exit_code_and_not_the_output_of_git(tmp_path, monkeypatch):
    """A git setting can put a token into the address that git prints."""
    says = "fatal: unable to access 'https://someone:hunter2@host.example/x?X-Amz-Signature=0123abcd'"

    def run(command, **_):
        raise subprocess.CalledProcessError(128, command, stderr=says)
    monkeypatch.setattr(nodekit.subprocess, 'run', run)
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path))
    with pytest.raises(RuntimeError, match='git failed with exit code 128') as failed:
        nodekit.source()
    assert not any(secret in str(failed.value) for secret in ('someone', 'hunter2', 'host.example', '0123abcd', 'fatal'))
    assert 'ask its owners for read access' in str(failed.value) and failed.value.__cause__.stderr == says

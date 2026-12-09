"""The screen and grid policy parts: the policy reads the act form from the session's requested outputs
(Contract Rules 5.15), never from a field of the row."""
import numpy as np
import pytest

from brainscore import BrainScoreModel
from brainscore.model_helpers.screen import build_act_policy, requested_act_form, screen_and_grid_parts
from brainscore_core.streaming_helpers import environment_session
from tests.act_stand_ins import Rows, api_subject, in_session
from tests.nodekit_stand_in import program, stand_in  # noqa: F401  (the NodeKit stand-in fixture)

pytestmark = pytest.mark.unit

WAIT = '{"act": "wait", "ms": 1}'


def _parts():
    """The parts with a stand-in reply that notes the act form it was asked for, and a grid policy that notes
    each call."""
    called = []

    def reply(prompt):
        called.append(('act part', requested_act_form()))
        return WAIT if requested_act_form() == 'motor:key' else '{"act": "up"}'

    def grid(row):
        called.append(('grid', None))
        return {'motor': 0}
    grid.reset = lambda: None
    return screen_and_grid_parts(reply, grid), called


def _row():
    return {'vision:image': np.zeros((4, 4, 3), np.uint8), 'observation': {'t_ms': 0.0}}


@pytest.mark.parametrize('requested, answered', [('motor', ('grid', None)), ('motor:key', ('act part', 'motor:key')),
                                                 ('motor:pointer', ('act part', 'motor:pointer'))])
def test_the_requested_output_chooses_the_policy_and_the_act_form(requested, answered):
    parts, called = _parts()
    subject = BrainScoreModel('screen-and-grid', **parts)
    # A picture with no legal acts and no act form in the row: only the session's request decides.
    environment = Rows([_row()])
    subject.participate(environment_session(environment, [requested], action_channel=requested))
    assert called == [answered]
    assert environment.outputs[0][requested] is not None      # the answer was read in the requested form


def test_outside_a_session_a_grid_row_goes_to_the_grid_and_a_screen_row_is_refused_with_the_reason():
    parts, called = _parts()
    subject = BrainScoreModel('screen-and-grid', **parts)
    grid_row = {**_row(), 'observation': {'legal_actions': {0: 'left', 1: 'right'}}}
    assert subject.process(grid_row)['motor'] is not None and called == [('grid', None)]
    with pytest.raises(ValueError, match='session'):
        subject.process(_row())
    assert called == [('grid', None)]


@pytest.mark.parametrize('identifier', ['deepseek-chat-behavioral', 'deepseek-r1-behavioral',
                                        'llama-3.3-70b-behavioral'])
def test_a_text_api_model_plays_a_grid_row_by_process_outside_a_session(identifier, monkeypatch):
    import brainscore.models.api_closed.model as api_closed
    from brainscore.model_helpers.api_behavioral import build_api_policy
    monkeypatch.setattr(api_closed, 'build_api_policy',
                        lambda *a, **k: build_api_policy(lambda model, system, messages, settings: 'Action: 1', 'mock'))
    subject, _ = api_subject(monkeypatch, [], identifier=identifier)
    row = {'text': '#.G', 'instruction': 'reach the goal', 'observation': {'legal_actions': {0: 'left', 1: 'right'}}}
    assert int(subject.process(row)['motor'].payload) == 1


def test_a_call_that_serves_both_act_forms_says_so(monkeypatch):
    monkeypatch.setattr('brainscore._model.parts.serving_now', lambda: ('motor:key', 'motor:pointer'))
    with pytest.raises(ValueError, match='both act forms'):
        requested_act_form()


# --- the general act part on a small screen task with no NodeKit field --------------------------------------------

class ClickTask:
    """A 200 x 100 picture with a dark square and one instruction; no observation, nothing of NodeKit. The run ends
    when a down lands on the square, or after ``steps`` steps. The task does not serve ``look``: a step with one
    is refused (none of its acts is done) and counted."""

    def __init__(self, steps=3):
        self.steps, self.refused, self.applied = steps, 0, []

    def _row(self):
        picture = np.full((100, 200, 3), 255, np.uint8)
        picture[40:60, 140:160] = 0
        return {'vision:image': picture, 'instruction': 'Click the dark square.'}

    def reset(self, **_):
        self.at, self.left = (0.0, 0.0), self.steps
        return self._row()

    def step(self, outputs):
        acts, self.left = outputs['motor:pointer'] or [], self.left - 1
        if any(act['act'] == 'look' for act in acts):
            self.refused += 1
            acts = []
        for act in acts:
            self.applied.append(act)
            if act['act'] == 'move':
                self.at = (act['x'], act['y'])
            if act['act'] == 'down' and 140 <= self.at[0] < 160 and 40 <= self.at[1] < 60:
                return {}, 'terminal'
        return (self._row(), None) if self.left else ({}, 'truncated')


CLICK = '{"act": "move", "x": 750, "y": 500}\n{"act": "down"}\n{"act": "up"}'


def _stated(record):
    """The settings the policy part stated in the session's provenance (one text, or a list of them)."""
    return [setting for entry in record.provenance for item in entry.get('parts', ()) if item['part'] == 'policy'
            for setting in ([item['settings']] if isinstance(item['settings'], str) else item['settings'])]


def test_one_model_acts_on_nodekit_and_on_a_task_with_no_nodekit_field_through_one_part(monkeypatch, stand_in):
    import json
    import brainscore.harnesses.nodekit as nodekit
    from brainscore_core.score_metadata import record_measures
    subject, prompts = api_subject(monkeypatch, ['Thinking.\n' + CLICK, CLICK])
    task = ClickTask()
    with record_measures() as record:
        subject.participate(environment_session(task, ['motor:pointer'], action_channel='motor:pointer'))
    # 750, 500 on the 0 to 1000 grid is pixel (150, 50) of the 200 x 100 picture: on the square.
    assert task.applied == [{'act': 'move', 'x': 150.0, 'y': 50.0}, {'act': 'down'}]
    (stated,) = [json.loads(setting) for setting in _stated(record) if 'act_path' in setting]
    assert stated['act_path'] == 'converted' and stated['position_grid'] == 1000
    assert {'conversion', 'temperature', 'seed', 'turns_kept', 'max_tokens'} <= set(stated)     # Contract Rules 6.3
    assert any('Click the dark square.' in value for kind, value in prompts[0].parts if kind == 'text')
    # The same reply on NodeKit (the stand-in worker): the same acts, in the pixels of its 1024 x 768 picture.
    nodekit.play(subject, program(stand_in / 'points'), form='motor:pointer', max_steps=1, record=stand_in / 'r',
                 name='run')
    (step,) = [line[3] for line in json.loads((stand_in / 'r' / 'points' / 'submissions' / 'run.json').read_text())
               if line[2] == 'Step']
    assert step['acts'] == [{'act': 'move', 'x': 768.0, 'y': 384.0}, {'act': 'down'}, {'act': 'up'}]


def test_a_task_that_does_not_serve_look_refuses_it(monkeypatch):
    subject, _ = api_subject(monkeypatch, ['{"act": "look", "id": "after"}', CLICK])
    task = ClickTask()
    session = environment_session(task, ['motor:pointer'], action_channel='motor:pointer')
    subject.participate(session)
    assert task.refused == 1 and session.source.end_reason == 'terminal'


MOVE = '{"act": "move", "x": 500, "y": 500}'


@pytest.mark.parametrize('said, named', [
    ('I click the square.', None),                                    # no act
    ('{"act": "move", "x": "left", "y": 1}', 'x'),                   # a value core refuses
    ('{"act": "press", "key": "Space"}', 'press'),                   # an act of the other form
    ('{"act": "move", "x": 1', 'line 1'),                             # a broken JSON line
    (f'{MOVE}\n[{{"act": "down"}}, {{"act": "up"}}]', 'line 2'),      # acts that are not one JSON object a line
    (f'{MOVE}\n- {{"act": "down"}}', 'line 2'),
    (f'{MOVE}\n`{{"act": "down"}}`', 'line 2'),
    ('{"act": "move", "x": 1200, "y": 500}', '1200'),                 # off the 0 to 1000 grid
    ('{"act": "move", "x": -20, "y": 500}', '-20'),
    ('{"act": "stroke", "points": [[0, 0], [500, 1001]]}', '1001'),
])
def test_a_reply_that_cannot_be_read_is_an_invalid_answer_kept_with_its_reason_and_nothing_of_it_is_done(said, named):
    ((event,),) = [answer.values() for answer in in_session(build_act_policy(lambda prompt: said),
                                                            [ClickTask()._row()], 'motor:pointer')]
    assert event.payload is None and not event.meta['valid'] and event.meta['answer'] == said
    assert event.meta['parse_error'] and (named is None or named in event.meta['parse_error'])


def test_prose_lines_with_no_bracket_are_not_read_and_the_edges_of_the_grid_are_kept():
    said = f'I move to the square.\n{MOVE}\nThen a click.\n{{"act": "move", "x": 1000, "y": 0}}'
    ((event,),) = [answer.values() for answer in in_session(build_act_policy(lambda prompt: said),
                                                            [ClickTask()._row()], 'motor:pointer')]
    assert event.meta['valid'] and [act['x'] for act in event.payload] == [100.0, 200.0]


def test_the_pointer_of_the_facts_is_on_the_grid_the_model_writes():
    prompts = []
    row = {**ClickTask()._row(), 'observation': {'pointer': [100, 25]}}        # pixels of the 200 x 100 picture
    in_session(build_act_policy(lambda prompt: prompts.append(prompt) or MOVE), [row], 'motor:pointer')
    text = ' '.join(value for kind, value in prompts[0].parts if kind == 'text')
    assert '[500.0, 250.0]' in text and '[100, 25]' not in text
    prompts.clear()
    in_session(build_act_policy(lambda prompt: prompts.append(prompt) or MOVE, position_grid=None), [row],
               'motor:pointer')
    assert '[100, 25]' in ' '.join(value for kind, value in prompts[0].parts if kind == 'text')


def test_a_reply_cut_at_the_token_limit_says_so_in_the_meta_and_the_reason():
    from brainscore_core.streaming import StreamEvent
    cut = StreamEvent('behavior:text', '{"act": "move", "x": 1', None, {'stop_reason': 'max_tokens'})
    ((event,),) = [answer.values() for answer in in_session(build_act_policy(lambda prompt: cut),
                                                            [ClickTask()._row()], 'motor:pointer')]
    assert event.payload is None and event.meta['stop_reason'] == 'max_tokens'
    assert 'token limit' in event.meta['parse_error']


def test_a_pointer_turn_with_no_picture_is_refused_by_the_part():
    from brainscore_core.streaming_helpers import environment_session as session
    subject = BrainScoreModel('pointer', policy=build_act_policy(lambda prompt: MOVE),
                              policy_in_channels=('instruction',), policy_out_channels=('motor:pointer',))
    with pytest.raises(ValueError, match='picture'):
        subject.participate(session(Rows([{'instruction': 'Click.'}]), ['motor:pointer'],
                                    action_channel='motor:pointer'))


def test_the_pointer_is_answered_only_from_a_picture(monkeypatch):
    from types import SimpleNamespace
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    pointer = SimpleNamespace(identifier='pointer-task', required_input_channels=frozenset({'text', 'instruction'}),
                              requested_output_channels=frozenset({'motor:pointer'}))
    keys = SimpleNamespace(identifier='key-task', required_input_channels=frozenset({'text', 'instruction'}),
                           requested_output_channels=frozenset({'motor:key'}))
    with_pictures, _ = api_subject(monkeypatch, [])
    text_only, _ = api_subject(monkeypatch, [], identifier='deepseek-chat-behavioral')
    clips = SimpleNamespace(identifier='clip-pointer-task', required_input_channels=frozenset({'vision:video'}),
                            requested_output_channels=frozenset({'motor:pointer'}))
    for subject in (with_pictures, text_only):     # a pointer task that shows no picture: N/A before compute
        with pytest.raises(CompatibilityError):
            check_compatibility(subject, pointer)
        check_compatibility(subject, keys)          # keys from text: both
    parts = screen_and_grid_parts(lambda prompt: '', lambda row: {'motor': 0},
                                  pictures=('vision:image', 'vision:video'))
    clip_model = BrainScoreModel('clips', **parts)
    with pytest.raises(CompatibilityError):         # clips and no picture: N/A before compute
        check_compatibility(clip_model, clips)

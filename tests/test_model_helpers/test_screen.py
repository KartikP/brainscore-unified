"""The screen and grid policy parts: the policy reads the act form from the session's requested outputs
(Contract Rules 5.15), never from a field of the row."""
import numpy as np
import pytest

from brainscore import BrainScoreModel
from brainscore.model_helpers.screen import requested_act_form, screen_and_grid_parts
from brainscore_core.streaming_helpers import environment_session
from tests.test_harnesses.test_nodekit import Rows, stand_in  # noqa: F401  (the NodeKit stand-in fixture)

pytestmark = pytest.mark.unit


def _parts():
    """Screen and grid policies that note who answered and the form the screen one read."""
    called = []

    def screen(row):
        form = requested_act_form()
        called.append(('screen', form))
        return {form: []}

    def grid(row):
        called.append(('grid', None))
        return {'motor': 0}
    screen.reset = grid.reset = screen.close = lambda: None
    return screen_and_grid_parts(screen, grid), called


def _row():
    return {'vision:image': np.zeros((4, 4, 3), np.uint8), 'observation': {'t_ms': 0.0}}


@pytest.mark.parametrize('requested, answered', [('motor', ('grid', None)), ('motor:key', ('screen', 'motor:key')),
                                                 ('motor:pointer', ('screen', 'motor:pointer'))])
def test_the_requested_output_chooses_the_policy_and_the_act_form(requested, answered):
    parts, called = _parts()
    subject = BrainScoreModel('screen-and-grid', **parts)
    # A picture with no legal acts and no act form in the row: only the session's request decides.
    subject.participate(environment_session(Rows([_row()]), [requested], action_channel=requested))
    assert called == [answered]


def test_outside_a_session_the_screen_policy_refuses_with_the_reason():
    parts, called = _parts()
    subject = BrainScoreModel('screen-and-grid', **parts)
    with pytest.raises(ValueError, match='environment session'):
        subject.process(_row())
    assert called == []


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
    from tests.test_harnesses.test_nodekit import _program, api_subject
    subject, prompts = api_subject(monkeypatch, ['Thinking.\n' + CLICK, CLICK])
    task = ClickTask()
    with record_measures() as record:
        subject.participate(environment_session(task, ['motor:pointer'], action_channel='motor:pointer'))
    # 750, 500 on the 0 to 1000 grid is pixel (150, 50) of the 200 x 100 picture: on the square.
    assert task.applied == [{'act': 'move', 'x': 150.0, 'y': 50.0}, {'act': 'down'}]
    (stated,) = [json.loads(setting) for setting in _stated(record) if 'act_path' in setting]
    assert stated == {'act_path': 'converted', 'conversion': 'reply to motor acts, version 1', 'position_grid': 1000,
                      'turns_kept': 8, 'frames_shown': 4, 'max_tokens': 8000}
    assert prompts[0].parts[0][1].endswith('The task:\nClick the dark square.')
    # The same reply on NodeKit (the stand-in worker): the same acts, in the pixels of its 1024 x 768 picture.
    nodekit.play(subject, _program(stand_in / 'points'), form='motor:pointer', max_steps=1, record=stand_in / 'r',
                 name='run')
    (step,) = [line[3] for line in json.loads((stand_in / 'r' / 'points' / 'submissions' / 'run.json').read_text())
               if line[2] == 'Step']
    assert step['acts'] == [{'act': 'move', 'x': 768.0, 'y': 384.0}, {'act': 'down'}, {'act': 'up'}]


def test_a_task_that_does_not_serve_look_refuses_it(monkeypatch):
    from tests.test_harnesses.test_nodekit import api_subject
    subject, _ = api_subject(monkeypatch, ['{"act": "look", "id": "after"}', CLICK])
    task = ClickTask()
    session = environment_session(task, ['motor:pointer'], action_channel='motor:pointer')
    subject.participate(session)
    assert task.refused == 1 and session.source.end_reason == 'terminal'


@pytest.mark.parametrize('said, reason', [('I click the square.', 'holds no act'),
                                          ('{"act": "move", "x": "left", "y": 1}', 'x is a finite number'),
                                          ('{"act": "press", "key": "Space"}', 'not an act'),
                                          ('{"act": "move", "x": 1', 'not one JSON object')])
def test_a_reply_that_cannot_be_read_is_an_invalid_answer_kept_with_its_reason(said, reason):
    from brainscore.model_helpers.screen import build_act_policy
    from tests.test_harnesses.test_nodekit import in_session
    ((event,),) = [answer.values() for answer in in_session(build_act_policy(lambda prompt: said),
                                                            [ClickTask()._row()], 'motor:pointer')]
    assert event.payload is None and not event.meta['valid'] and event.meta['answer'] == said
    assert reason in event.meta['parse_error']


def test_the_pointer_is_answered_only_from_a_picture(monkeypatch):
    from types import SimpleNamespace
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    from tests.test_harnesses.test_nodekit import api_subject
    pointer = SimpleNamespace(identifier='pointer-task', required_input_channels=frozenset({'text', 'instruction'}),
                              requested_output_channels=frozenset({'motor:pointer'}))
    keys = SimpleNamespace(identifier='key-task', required_input_channels=frozenset({'text', 'instruction'}),
                           requested_output_channels=frozenset({'motor:key'}))
    with_pictures, _ = api_subject(monkeypatch, [])
    text_only, _ = api_subject(monkeypatch, [], identifier='deepseek-chat-behavioral')
    for subject in (with_pictures, text_only):     # a pointer task that shows no picture: N/A before compute
        with pytest.raises(CompatibilityError):
            check_compatibility(subject, pointer)
        check_compatibility(subject, keys)          # keys from text: both

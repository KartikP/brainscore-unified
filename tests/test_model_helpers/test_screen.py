"""The screen and grid policy parts: the policy reads the act form from the session's requested outputs
(Contract Rules 5.15), never from a field of the row."""
import numpy as np
import pytest

from brainscore import BrainScoreModel
from brainscore.model_helpers.screen import requested_act_form, screen_and_grid_parts
from brainscore_core.streaming_helpers import environment_session
from tests.test_harnesses.test_nodekit import Rows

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

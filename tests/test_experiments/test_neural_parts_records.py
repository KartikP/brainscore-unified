"""A neural answer in parts in an experiment record: read back joined; replayed with its setting checked."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from brainscore.experiments import Experiment, SessionProtocol, replay_sessions
from brainscore.experiments.task import RecordNeural
from brainscore.selection import CompositeSelector
from brainscore_core.streaming_helpers import neural_response, stimulus_session
from tests.brainscore_model.test_neural_parts import STIMULI, _model


def test_a_recorded_answer_in_parts_reads_back_as_the_whole_answer(tmp_path):
    selector = CompositeSelector((('a', None), ('b', None), ('c', None)))

    @contextmanager
    def factory(_):
        yield stimulus_session(STIMULI, ['neural:cortex'], layers_per_pass=1)
    protocol = SessionProtocol('parts', factory, required_input_channels=['vision:image'],
                               requested_output_channels=['neural:cortex'])
    result = Experiment(subject=_model(selector, []), protocol=protocol, tools=[RecordNeural(['cortex'])],
                        output_dir=tmp_path / 'run').run()
    whole = neural_response(_model(selector, []), STIMULI, ['neural:cortex'])
    assert np.array_equal(result.neural('cortex').values, whole.values)


def test_a_replayed_setting_is_checked(monkeypatch):
    from brainscore.experiments import replay
    monkeypatch.setattr(replay, 'read_events', lambda directory: [
        {'kind': 'repetition_start', 'repetition_id': 0},
        {'kind': 'session_context', 'repetition_id': 0, 'payload': {'layers_per_pass': 0}}])
    monkeypatch.setattr(replay, '_source', lambda directory: {})
    protocol = replay_sessions('unused')
    with pytest.raises(ValueError, match='layers_per_pass'):
        with protocol.session_factory(SimpleNamespace(condition='default', identifier=0)):
            pass

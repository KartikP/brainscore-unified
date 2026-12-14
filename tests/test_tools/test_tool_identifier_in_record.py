"""A run record states each tool's identifier beside its label (name)."""
import json

import pytest
import torch

from brainscore.experiments import Experiment, TorchInstrumentation
from brainscore.experiments.runner import Tool
from brainscore.run_record import RunRecord
from brainscore.tools import attach_tools, list_tools, load_tool
from brainscore.tools.percept_window import PerceptWindow
from tests.test_tools.test_ablation_tool_loader import FixtureSubject, protocol
from tests.test_tools.test_patch_tool_loader import reference

pytestmark = pytest.mark.unit


def fitted(identifier):
    if identifier == 'linear-probe':
        from tests.test_tools.test_linear_probe_tool import fitted as probe
        return probe(), 3
    if identifier == 'contrastive-steering':
        from tests.test_tools.test_contrastive_steering_tool import fitted as steering
        return steering(), 3
    pytest.importorskip('concept_erasure', reason='concept-erasure is not installed')
    from tests.test_tools.test_leace_tool import fitted as leace
    return leace(), 4


def built(identifier, subject):
    """One instance of the shipped tool ``identifier`` and the width of the input it takes."""
    if identifier in ('linear-probe', 'contrastive-steering', 'leace'):
        return fitted(identifier)
    configuration = {
        'ablate': {'targets': ['population']},
        'scale-activity': {'targets': ['population'], 'factor': 0.5},
        'patch-activity': {'targets': ['population'], 'reference': reference(subject)[1]},
        'record-activity': {'targets': ['population']},
    }.get(identifier, {})
    return load_tool(identifier, **configuration), 3


SHIPPED = list_tools()    # the tool identifiers of the registry


@pytest.mark.parametrize('identifier', [key for key in SHIPPED if key != 'record-percept'])
def test_a_run_record_states_the_tool_identifier_of_each_shipped_tool(tmp_path, identifier):
    subject = FixtureSubject()
    tool, width = built(identifier, subject)
    assert tool.identifier == identifier
    tools = [tool] if identifier == 'record-io' else [load_tool('record-io'), tool]
    with attach_tools(subject, tools=tools, output_dir=tmp_path / 'run',
                      instrumentation=TorchInstrumentation({'population': subject.layer})):
        subject.layer(torch.ones(1, width))
    plan = json.loads((tmp_path / 'run' / 'experiment.json').read_text())['plan']
    assert {entry['name']: entry['tool_identifier'] for entry in plan['tools']}[tool.name] == identifier
    events = [event for event in RunRecord(tmp_path / 'run').events() if event['source'] == tool.name]
    assert all(event['tool_identifier'] == identifier for event in events)
    if identifier in ('record-io', 'record-reasoning'):     # its own record folder states it
        assert RunRecord(tmp_path / 'run' / tool.name).metadata['tool_identifier'] == identifier
    else:
        assert events


def test_the_saved_percept_manifest_states_the_tool_identifier(tmp_path):
    module = torch.nn.Identity()
    with PerceptWindow(module, label='retina') as window:
        module(torch.ones(1, 6))
    saved = json.loads(open(window.save(str(tmp_path))['manifest']).read())['summary']
    assert (saved['tool_identifier'], saved['label']) == ('record-percept', 'retina')


def test_two_labels_of_one_tool_give_two_labels_and_one_tool_identifier(tmp_path):
    subject = FixtureSubject()
    tools = [load_tool('record-io'),
             load_tool('scale-activity', targets=['population'], factor=0.5, name='halve'),
             load_tool('scale-activity', targets=['population'], factor=2., name='double')]
    Experiment(subject=subject, protocol=protocol(), tools=tools,
               instrumentation=TorchInstrumentation({'population': subject.layer}),
               output_dir=tmp_path / 'run').run()
    plan = json.loads((tmp_path / 'run' / 'experiment.json').read_text())['plan']
    assert [(t['name'], t['tool_identifier']) for t in plan['tools'][1:]] == [
        ('halve', 'scale-activity'), ('double', 'scale-activity')]
    events = [e for e in RunRecord(tmp_path / 'run').events() if e['kind'] == 'intervention_start']
    assert {e['source'] for e in events} == {'halve', 'double'}
    assert {e['tool_identifier'] for e in events} == {'scale-activity'}
    protocol_events = [e for e in RunRecord(tmp_path / 'run').events() if e['source'] == 'protocol']
    assert protocol_events and {e['tool_identifier'] for e in protocol_events} == {None}


def test_a_tool_class_without_an_identifier_is_refused_with_the_line_to_write(tmp_path):
    class CountEvents(Tool):
        name = 'event_counts'

    with pytest.raises(TypeError, match=r"CountEvents states no tool identifier.*'event_counts'.*"
                                        r"identifier = '<tool identifier>' on the class"):
        Experiment(subject=FixtureSubject(), protocol=protocol(), tools=[CountEvents()],
                   output_dir=tmp_path / 'run').run()
    assert not (tmp_path / 'run').exists()

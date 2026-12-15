"""Lifecycle, compatibility and domain-neutral payload tests; no model downloads."""
from contextlib import contextmanager, nullcontext
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from brainscore.experiments import (Experiment, SessionProtocol, CallableProtocol,
    RecordInputsOutputs, RecordActivity, Ablate, TorchInstrumentation, Tool)
from brainscore.run_record import RunRecord
from brainscore_core.contract import Subject
from brainscore_core.streaming import Session, StreamEvent
from brainscore_core.events import Selection
pytestmark = pytest.mark.unit


class FixtureSubject(Subject):
    identifier = 'fixture'
    in_channels = {'observation'}
    out_channels = {'behavior'}
    def __init__(self):
        self.layer = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.layer.weight.copy_(torch.eye(2))
        self.state = self.resets = 0
    def reset(self):
        self.state = 0
        self.resets += 1
    def participate(self, session):
        while (event := session.next_input()) is not None:
            value = self.layer(torch.tensor(event.payload, dtype=torch.float32))
            self.state += 1
            session.respond(StreamEvent('behavior', value.detach().numpy(), event.t_ms,
                                     {'state': self.state}))


def protocol():
    @contextmanager
    def factory(repetition):
        yield Session([StreamEvent('observation', [1., 2.], 12)])
    return SessionProtocol('fixture', factory, repetitions=('baseline', 'ablation'),
                          required_input_channels=('observation',), requested_output_channels=('behavior',))


def rows(path):
    return [e['payload'] for e in RunRecord(path / 'inputs_outputs').events()]


def test_session_intervention_order_reset_and_cleanup(tmp_path):
    subject = FixtureSubject()
    result = Experiment(subject=subject, protocol=protocol(), tools=[
        RecordInputsOutputs(), RecordActivity(['population'], when='before', name='before'),
        Ablate(['population'], repetitions=['ablation']), RecordActivity(['population'])],
        instrumentation=TorchInstrumentation({'population': subject.layer}),
        output_dir=tmp_path/'run').run()
    events = rows(result.directory)
    outputs = [e for e in events if e['kind'] == 'output']
    np.testing.assert_equal(outputs[0]['payload'].payload, [1, 2])
    np.testing.assert_equal(outputs[1]['payload'].payload, [0, 0])
    assert [e['payload'].meta['state'] for e in outputs] == [1, 1]
    assert [e['repetition_id'] for e in outputs] == ['baseline', 'ablation']
    assert not {'error', 'error_chain'} & set(result.manifest)
    activity = [e for e in events if e['kind'] == 'activity' and e['repetition_id'] == 'ablation']
    np.testing.assert_equal(activity[0]['payload']['value']['array'], [1, 2])
    np.testing.assert_equal(activity[1]['payload']['value']['array'], [0, 0])
    assert subject.resets == 4 and subject.state == 0
    assert len(subject.layer._forward_hooks) == 0
    assert result.manifest['status'] == 'complete'
    np.testing.assert_equal(subject.layer(torch.ones(2)).detach().numpy(), [1, 1])


@pytest.mark.parametrize('domain,payload', [
    ('vision', np.zeros((4, 4, 3), dtype=np.uint8)),
    ('language', {'text': 'hello'}),
    ('vlm', {'image': np.zeros((4, 4, 3)), 'question': 'what?'}),
    ('robotics', {'cameras': np.zeros((2, 4, 4, 3)), 'state': np.zeros(8)}),
    ('brain_behavior', {'stimulus': np.ones(2), 'time_ms': 30}),
])
def test_identical_api_for_domain_payloads(tmp_path, domain, payload):
    class Echo(Subject):
        identifier = domain
        in_channels = {'observation'}
        out_channels = {'motor'}
        def participate(self, session):
            while (event := session.next_input()) is not None:
                session.respond(StreamEvent('motor', event.payload, event.t_ms))
    @contextmanager
    def factory(repetition):
        yield Session([StreamEvent('observation', payload, 5)])
    result = Experiment(subject=Echo(), protocol=SessionProtocol(domain, factory,
        required_input_channels=['observation'], requested_output_channels=['motor']),
        tools=[RecordInputsOutputs()], output_dir=tmp_path/domain).run()
    output = next(e for e in rows(result.directory) if e['kind'] == 'output')
    assert output['payload'].t_ms == 5
    np.testing.assert_equal(output['payload'].payload, payload)


def test_legacy_return_and_instance_method_preserved(tmp_path):
    subject = SimpleNamespace(identifier='legacy', look_at=lambda x: np.asarray(x) * 2)
    original = subject.look_at
    result = Experiment(subject=subject, protocol=CallableProtocol('legacy-score',
        lambda model, context: float(model.look_at([2, 3]).mean()), methods=['look_at']),
        tools=[RecordInputsOutputs()], output_dir=tmp_path/'run').run()
    assert result.value == 5 and subject.look_at is original
    assert [e['kind'] for e in rows(result.directory)] == ['repetition_start', 'input', 'output', 'repetition_end']


def test_external_artifact_producer_and_hash(tmp_path):
    video = tmp_path/'upstream.mp4'
    video.write_bytes(b'fixture, not a video')
    def evaluate(subject, context):
        context.import_artifact(video, name='repetition.mp4', producer='external-evaluator',
                                description='Fixture testing provenance')
        return subject.process(1)
    result = Experiment(subject=SimpleNamespace(process=lambda x: x),
        protocol=CallableProtocol('external', evaluate), output_dir=tmp_path/'run').run()
    assert result.manifest['artifacts'][0]['producer'] == 'external-evaluator'
    assert result.manifest['artifacts'][0]['bytes'] == len(video.read_bytes())


def test_caught_error_fails_record_and_experiment(tmp_path):
    def fail(x):
        raise RuntimeError('model failed')
    def evaluate(subject, context):
        try:
            subject.infer(1)
        except RuntimeError:
            pass
    with pytest.raises(RuntimeError, match='caught subject'):
        Experiment(subject=SimpleNamespace(infer=fail),
            protocol=CallableProtocol('caught', evaluate, methods=['infer']), tools=[RecordInputsOutputs()],
            output_dir=tmp_path/'run').run()
    assert json.loads((tmp_path/'run/experiment.json').read_text())['status'] == 'failed'
    assert RunRecord(tmp_path/'run/inputs_outputs').manifest['status'] == 'failed'


def test_hook_cleanup_on_model_failure_and_original_hooks_retained(tmp_path):
    subject = FixtureSubject()
    handle = subject.layer.register_forward_hook(lambda *args: None)
    def fail(session):
        subject.layer(torch.ones(2))
        raise RuntimeError('repetition failure')
    subject.participate = fail
    with pytest.raises(RuntimeError, match='repetition failure'):
        Experiment(subject=subject, protocol=protocol(), tools=[RecordInputsOutputs(),
            Ablate(['x'])], instrumentation=TorchInstrumentation({'x': subject.layer}),
            output_dir=tmp_path/'run').run()
    assert len(subject.layer._forward_hooks) == 1
    assert subject.state == 0
    assert RunRecord(tmp_path/'run/inputs_outputs').manifest['status'] == 'failed'
    handle.remove()


@pytest.mark.parametrize('failure', ['no_provider', 'missing_target', 'order', 'channel', 'missing_method'])
def test_preflight_has_no_output_or_inference(tmp_path, failure):
    subject = FixtureSubject()
    p = protocol()
    tools = [Ablate(['unknown'])]
    provider = None
    if failure == 'missing_target':
        provider = TorchInstrumentation({'known': subject.layer})
    elif failure == 'order':
        tools = [Ablate(['known']), RecordInputsOutputs()]
        provider = TorchInstrumentation({'known': subject.layer})
    elif failure == 'channel':
        tools = []
        from tests.unregistered import unregistered_family
        p.required_input_channels = {unregistered_family()}
    elif failure == 'missing_method':
        tools = []
        p = CallableProtocol('bad', lambda s, c: None, methods=['absent'])
    # A channel mistake is a malformed declaration, refused as score() refuses it.
    with pytest.raises(ValueError):
        Experiment(subject=subject, protocol=p, tools=tools, instrumentation=provider,
                   output_dir=tmp_path/'run').run()
    assert not (tmp_path/'run').exists()
    assert subject.resets == 0


def test_external_tool_and_cleanup_failure(tmp_path):
    class ExternalTool(Tool):
        identifier, name = 'external-tool', 'external'
        @contextmanager
        def attach(self, context):
            try:
                yield
            finally:
                raise RuntimeError('cleanup failed')
    with pytest.raises(RuntimeError, match='cleanup failed'):
        Experiment(subject=FixtureSubject(), protocol=protocol(),
            tools=[RecordInputsOutputs(), ExternalTool()], output_dir=tmp_path/'run').run()
    assert json.loads((tmp_path/'run/experiment.json').read_text())['status'] == 'failed'
    assert RunRecord(tmp_path/'run/inputs_outputs').manifest['status'] == 'failed'


def test_replay_and_comparison_detect_intervention(tmp_path):
    from brainscore.experiments import replay_sessions, compare_outputs
    subject = FixtureSubject()
    baseline = Experiment(subject=subject, protocol=protocol(), tools=[RecordInputsOutputs()],
                          output_dir=tmp_path/'baseline').run()
    candidate = Experiment(subject=subject, protocol=replay_sessions(baseline.directory),
        tools=[RecordInputsOutputs()], output_dir=tmp_path/'replay').run()
    assert compare_outputs(baseline.directory, candidate.directory)['equal']
    changed = Experiment(subject=subject, protocol=replay_sessions(baseline.directory),
        tools=[RecordInputsOutputs(), Ablate(['x'])],
        instrumentation=TorchInstrumentation({'x': subject.layer}), output_dir=tmp_path/'changed').run()
    assert compare_outputs(baseline.directory, changed.directory)['different_indices'] == [0, 1]


def test_saved_calls_explicit_allowlist_and_reset(tmp_path):
    from brainscore.experiments import replay_calls, compare_outputs
    subject = SimpleNamespace(infer=lambda x: x * 2)
    baseline = Experiment(subject=subject, protocol=CallableProtocol('original',
        lambda s, c: [s.infer(1), s.infer(2)], methods=['infer']), tools=[RecordInputsOutputs()],
        output_dir=tmp_path/'baseline').run()
    with pytest.raises(ValueError, match='allowed'):
        replay_calls(baseline.directory, methods=['other'], reset=lambda s: None)
    resets = []
    replay = Experiment(subject=subject, protocol=replay_calls(baseline.directory,
        methods=['infer'], reset=lambda s: resets.append(True)), tools=[RecordInputsOutputs()],
        output_dir=tmp_path/'replay').run()
    assert compare_outputs(baseline.directory, replay.directory)['equal']
    assert resets == [True, True]


def test_cross_domain_demonstrations(tmp_path):
    # The example is its own distribution; it records its installed version. The GitHub
    # jobs install it (and also run its installed module on its own).
    pytest.importorskip('umi_partner_tool', reason='the example package is not installed: '
                        'python -m pip install ./examples/partner_tool')
    from umi_partner_tool.toolbox import run

    summary = run(directory=tmp_path / 'installed-examples')
    assert set(summary) == {'vision', 'language', 'vlm', 'robotics', 'brain_behavior'}
    assert all(
        result['equal'] and result['intervention_changed_output'] and result['recovery_exact']
        for result in summary.values()
    )


@pytest.mark.parametrize('exception', [RuntimeError('failure'), KeyboardInterrupt()])
def test_cancellation_and_resource_cleanup(tmp_path, exception):
    subject = FixtureSubject()
    closed = []
    @contextmanager
    def factory(repetition):
        try:
            yield Session([])
        finally:
            closed.append(True)
    subject.participate = lambda session: (_ for _ in ()).throw(exception)
    with pytest.raises(type(exception)):
        Experiment(subject=subject, protocol=SessionProtocol('fail', factory, required_input_channels=['observation']),
            tools=[RecordInputsOutputs(), Ablate(['x'])],
            instrumentation=TorchInstrumentation({'x': subject.layer}),
            output_dir=tmp_path/'run').run()
    assert closed == [True] and subject.resets == 2
    assert not subject.layer._forward_hooks
    saved = json.loads((tmp_path/'run/experiment.json').read_text())
    assert saved['error_chain'][0]['type'] == type(exception).__name__
    assert RunRecord(tmp_path/'run/inputs_outputs').manifest['status'] == 'failed'


def test_no_overwrite_or_silent_activity_loss(tmp_path):
    subject = FixtureSubject()
    with pytest.raises(FileExistsError):
        Experiment(subject=subject, protocol=protocol(), output_dir=tmp_path).run()
    with pytest.raises(ValueError, match='persist'):
        Experiment(subject=subject, protocol=protocol(), tools=[RecordActivity(['x'])],
            instrumentation=TorchInstrumentation({'x': subject.layer}),
            output_dir=tmp_path/'run').validate()


def test_non_tensor_output_rejected_and_hooks_removed(tmp_path):
    class UnsupportedLayer(torch.nn.Module):
        def forward(self, value):
            return {"values": value}
    subject = SimpleNamespace(infer=UnsupportedLayer())
    with pytest.raises(TypeError, match='tensor'):
        Experiment(subject=subject, protocol=CallableProtocol('tuple',
            lambda s, c: s.infer(torch.ones(2)), methods=['infer']),
            tools=[Ablate(['x'])], instrumentation=TorchInstrumentation({'x': subject.infer}),
            output_dir=tmp_path/'run').run()
    assert not subject.infer._forward_hooks


def test_corrupt_or_incomplete_records_cannot_replay(tmp_path):
    from brainscore.experiments import replay_sessions
    result = Experiment(subject=FixtureSubject(), protocol=protocol(),
        tools=[RecordInputsOutputs()], output_dir=tmp_path/'run').run()
    log = result.directory/'inputs_outputs/events.jsonl'
    log.write_text(log.read_text()+'{}\n')
    with pytest.raises(ValueError, match='checksum'):
        replay_sessions(result.directory)
    manifest = result.manifest
    manifest['status'] = 'failed'
    (result.directory/'experiment.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='completed experiment'):
        replay_sessions(result.directory)


def test_external_tool_uses_only_public_api(tmp_path):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).parents[2]/'examples/experiment_toolbox/partner_tool.py'
    spec = importlib.util.spec_from_file_location('partner_tool', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = Experiment(subject=FixtureSubject(), protocol=protocol(),
        tools=[module.CountEvents()], output_dir=tmp_path/'run').run()
    assert json.loads((result.directory/'event_counts.json').read_text())['output'] == 2
    assert any(a['producer'] == 'partner_tool.CountEvents' for a in result.manifest['artifacts'])


def test_snapshot_before_mutation_and_multiple_outputs(tmp_path):
    class Mutating(FixtureSubject):
        def participate(self, session):
            event = session.next_input()
            event.payload[:] = [9, 9]
            session.respond(StreamEvent('behavior', str(list(event.payload)), 12))
            event.payload[:] = [8, 8]
    result = Experiment(subject=Mutating(), protocol=protocol(),
        tools=[RecordInputsOutputs()], output_dir=tmp_path/'run').run()
    events = rows(result.directory)
    assert next(e['payload'].payload for e in events if e['kind'] == 'input') == [1, 2]
    assert next(e['payload'].payload for e in events if e['kind'] == 'output') == '[9, 9]'


def test_partial_provider_attachment_cleanup(tmp_path):
    subject = FixtureSubject()
    second = torch.nn.Linear(2, 2)
    def fail(*args, **kwargs):
        raise RuntimeError('attachment failed')
    second.register_forward_hook = fail
    with pytest.raises(RuntimeError, match='attachment failed'):
        Experiment(subject=subject, protocol=protocol(), tools=[RecordInputsOutputs(),
            Ablate(['first', 'second'])],
            instrumentation=TorchInstrumentation({'first': subject.layer, 'second': second}),
            output_dir=tmp_path/'run').run()
    assert not subject.layer._forward_hooks
    assert RunRecord(tmp_path/'run/inputs_outputs').manifest['status'] == 'failed'


def test_failed_run_still_lists_record_artifacts(tmp_path):
    def fail(subject, context):
        raise RuntimeError('failed evaluator')
    with pytest.raises(RuntimeError):
        Experiment(subject=SimpleNamespace(process=lambda x: x),
            protocol=CallableProtocol('failed', fail), tools=[RecordInputsOutputs()],
            output_dir=tmp_path/'run').run()
    manifest = json.loads((tmp_path/'run/experiment.json').read_text())
    assert {a['path'] for a in manifest['artifacts']} == {
        'inputs_outputs/manifest.json', 'inputs_outputs/events.jsonl'}


def test_replay_records_source_checksum(tmp_path):
    from brainscore.experiments import replay_sessions
    run = Experiment(subject=FixtureSubject(), protocol=protocol(),
        tools=[RecordInputsOutputs()], output_dir=tmp_path/'run').run()
    source = RunRecord(run.directory/'inputs_outputs').manifest
    assert replay_sessions(run.directory).metadata['source_events_sha256'] == source['events_sha256']


@pytest.mark.parametrize('domain', ['vision', 'language'])
def test_existing_adapters_and_scientific_score_passthrough(tmp_path, domain):
    from brainscore_core.metrics import Score
    from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
    from brainscore.run_record import PayloadCodec
    assembly = NeuroidAssembly(np.array([[1., 2.], [3., 4.]]),
        dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', ['a', 'b']),
            'neuroid_id': ('neuroid', [0, 1])})
    score = Score(.75)
    score.attrs['raw'] = Score(.5)
    if domain == 'vision':
        from brainscore_vision.compat.unified_adapter import VisionModelAdapter
        legacy = SimpleNamespace(identifier='legacy-vision', look_at=lambda x, n=1: assembly)
        subject, method = VisionModelAdapter(legacy), 'look_at'
    else:
        from brainscore_language.compat.unified_adapter import LanguageModelAdapter
        legacy = SimpleNamespace(identifier=lambda: 'legacy-language',
                                 digest_text=lambda text: {'neural': assembly})
        subject, method = LanguageModelAdapter(legacy), 'digest_text'
    original = getattr(subject, method)
    def benchmark(subject, context):
        response = getattr(subject, method)(['a', 'b'])
        actual = response['neural'] if domain == 'language' else response
        assert actual is assembly
        return score
    result = Experiment(subject=subject, protocol=CallableProtocol('legacy-scoring',
        benchmark, methods=[method]), tools=[RecordInputsOutputs()],
        output_dir=tmp_path/domain).run()
    assert result.value is score and getattr(subject, method) == original
    decoded = PayloadCodec(result.directory).decode(json.loads((result.directory/'result.json').read_text()))
    assert decoded.equals(score) and decoded.attrs['raw'].equals(score.attrs['raw'])


def test_conditions_repetitions_shared_record_and_replay(tmp_path):
    from brainscore.experiments import replay_sessions, compare_outputs
    from brainscore_core.events import Selection
    subject = FixtureSubject()
    requests = []

    @contextmanager
    def factory(repetition):
        requests.append((repetition.condition, repetition.identifier))
        yield Session([StreamEvent('observation', [repetition.identifier + 1., 2.], 12)])

    schedule = SessionProtocol('conditions', factory,
        conditions=['normal', 'silenced', 'restored'], repetitions=[0, 1],
        required_input_channels=['observation'], requested_output_channels=['behavior'])
    provider = TorchInstrumentation(torch.nn.ModuleDict({'layer': subject.layer}))
    def tools():
        return [RecordInputsOutputs(),
                Ablate([Selection('layer', [0])], conditions=['silenced']),
                RecordActivity([Selection('layer', [0])])]
    result = Experiment(subject=subject, protocol=schedule, tools=tools(),
        instrumentation=provider, output_dir=tmp_path/'run').run()
    assert requests == [(c, t) for c in schedule.conditions for t in schedule.repetitions]
    assert subject.resets == 12 and subject.state == 0
    events = list(result.record.events())
    outputs = list(result.record.outputs())
    assert len(outputs) == 6  # Excludes activity and lifecycle events.
    for i, output in enumerate(outputs):
        expected = [0 if i in (2, 3) else i % 2 + 1, 2]
        np.testing.assert_array_equal(output.payload, expected)
    measured = [e for e in events if e['kind'] == 'activity']
    assert all(e['payload']['value']['array'].shape == (1,) for e in measured)
    assert [e['condition'] for e in measured] == [c for c, _ in requests]
    assert result.record.evaluate(lambda event, target: event.payload.sum(), None) == 3
    replay = Experiment(subject=subject, protocol=replay_sessions(result.directory),
        tools=tools(), instrumentation=provider, output_dir=tmp_path/'replay').run()
    assert compare_outputs(result.directory, replay.directory)['equal']
    assert not subject.layer._forward_hooks


def test_toolbox_and_state_change_share_selection_semantics():
    from brainscore_core.events import Selection, StateChange, Perturbation
    from brainscore.model_helpers.intervention import build_pytorch_intervention
    network = torch.nn.Sequential(torch.nn.Identity())
    selection = Selection('0', [1])
    value = torch.tensor([[1., 2., 3.]])
    _, cleanup = build_pytorch_intervention(network)(
        StateChange('ablation', selection, Perturbation('zero')))
    try:
        expected = network(value)
    finally:
        cleanup()
    with TorchInstrumentation(network).ablate([selection]):
        torch.testing.assert_close(network(value), expected, rtol=0, atol=0)
    torch.testing.assert_close(network(value), value)
    assert not network[0]._forward_hooks


def test_tuple_ablation_preserves_other_outputs():
    class TupleLayer(torch.nn.Module):
        def forward(self, value):
            return value, value + 1
    layer = TupleLayer()
    provider = TorchInstrumentation(layer)
    captures = []
    with provider.ablate(['']), provider.record([''], lambda name, value: captures.append(value)):
        first, second = layer(torch.ones(2))
    torch.testing.assert_close(first, torch.zeros(2))
    torch.testing.assert_close(second, torch.full((2,), 2.))
    np.testing.assert_array_equal(captures[0]['array'], [0, 0])
    assert not layer._forward_hooks


def test_simple_event_tool_sees_the_named_calls_of_an_external_system(tmp_path):
    class Events(Tool):
        identifier = 'events'

        def __init__(self):
            self.kinds = []
        def on_event(self, event):
            self.kinds.append(event['kind'])
    system = SimpleNamespace(infer=lambda x: x + 1)
    original = system.infer
    events = Events()
    result = Experiment(subject=system,
        protocol=CallableProtocol('existing', lambda s, c: s.infer(2), methods=['infer']),
        tools=[events], output_dir=tmp_path/'run').run()
    assert result.value == 3
    assert events.kinds == ['repetition_start', 'input', 'output', 'repetition_end']
    assert system.infer is original


def test_callable_protocol_names_no_method_by_default():
    """A subject is watched at its sessions; no method of it is wrapped by default."""
    assert CallableProtocol('external', lambda s, c: None).methods == ()
    with pytest.raises(TypeError, match='list of method names'):
        CallableProtocol('external', lambda s, c: None, methods='infer')


def test_activity_callback_snapshot_survives_inplace_operations():
    layer = torch.nn.Identity()
    captures = []
    with TorchInstrumentation(layer).record([''], lambda name, value: captures.append(value)):
        output = layer(torch.ones(2))
        output.add_(10)
    np.testing.assert_array_equal(captures[0]['array'], [1, 1])


def test_respond_records_each_response_and_keeps_state_within_trial(tmp_path):
    """One Repetition contains multiple inputs; resets separate independent sessions."""
    from brainscore_core.streaming import Session

    class StatefulSubject(Subject):
        identifier = 'stateful'
        in_channels = {'text'}
        out_channels = {'behavior'}

        def __init__(self):
            self.state = 0
            self.resets = 0

        def reset(self):
            self.state = 0
            self.resets += 1

        def participate(self, session):
            while (event := session.next_input()) is not None:
                self.state += 1
                session.respond(StreamEvent(channel='behavior', payload=str(self.state), t_ms=event.t_ms))

    sessions = []
    @contextmanager
    def factory(repetition):
        session = Session([
            StreamEvent(channel='text', payload='first', t_ms=0),
            StreamEvent(channel='text', payload='second', t_ms=1),
        ])
        sessions.append(session)
        yield session

    subject = StatefulSubject()
    result = Experiment(
        subject=subject,
        protocol=SessionProtocol(identifier='two-repetitions', session_factory=factory,
                                 repetitions=(0, 1), required_input_channels=('text',),
                                 requested_output_channels=('behavior',)),
        tools=[RecordInputsOutputs()],
        output_dir=tmp_path / 'respond',
    ).run()
    assert len(sessions) == 2 and sessions[0] is not sessions[1]
    assert [[event.payload for event in session.collect()] for session in sessions] == [['1', '2'], ['1', '2']]
    outputs = [event for event in rows(result.directory) if event['kind'] == 'output']
    assert [event['payload'].payload for event in outputs] == ['1', '2', '1', '2']
    assert [event['repetition_id'] for event in outputs] == [0, 0, 1, 1]
    assert subject.resets == 4 and subject.state == 0


def _saved_chain(path):
    manifest = json.loads((path/'experiment.json').read_text())
    return manifest['error'], [(e['type'], e['message'], e['parent'], e['relation'])
                               for e in manifest['error_chain']]


@pytest.mark.parametrize('cleanup', ['reset', 'trial_end_listener', 'tool_exit'])
def test_cleanup_failure_keeps_original_failure_on_disk(tmp_path, cleanup):
    class Subject(FixtureSubject):
        def participate(self, session):
            raise ValueError('repetition failed')
        def reset(self):
            super().reset()
            if cleanup == 'reset' and self.resets == 2:
                raise RuntimeError('cleanup failed')
    class Failing(Tool):
        identifier, name = 'failing', 'failing'
        phase = 'observe' if cleanup == 'trial_end_listener' else 'after_intervention'
        def on_event(self, event):
            if event['kind'] == 'repetition_end':
                raise RuntimeError('cleanup failed')
        @contextmanager
        def attach(self, context):
            if cleanup == 'trial_end_listener':
                with context.subscribe(self.on_event):
                    yield
                return
            try:
                yield
            finally:
                raise RuntimeError('cleanup failed')
    subject = Subject()
    tools = [RecordInputsOutputs()] + ([] if cleanup == 'reset' else [Failing()])
    p = protocol()
    p.repetitions = ('only',)
    if cleanup == 'reset':                    # the body error stays; the reset failure is a note
        with pytest.raises(ValueError, match='repetition failed') as raised:
            Experiment(subject=subject, protocol=p, tools=tools, output_dir=tmp_path/'run').run()
        assert any('cleanup failed' in note for note in raised.value.__notes__)
        assert subject.resets == 2
        assert RunRecord(tmp_path/'run/inputs_outputs').manifest['status'] == 'failed'
        error, _ = _saved_chain(tmp_path/'run')
        assert error == {'type': 'ValueError', 'message': 'repetition failed'}
        return
    with pytest.raises(RuntimeError, match='cleanup failed') as raised:
        Experiment(subject=subject, protocol=p, tools=tools, output_dir=tmp_path/'run').run()
    assert isinstance(raised.value.__context__, ValueError)  # Python's own chain is unchanged.
    assert subject.resets == 2
    assert RunRecord(tmp_path/'run/inputs_outputs').manifest['status'] == 'failed'
    error, chain = _saved_chain(tmp_path/'run')
    assert error == {'type': 'RuntimeError', 'message': 'cleanup failed'}
    assert chain == [('RuntimeError', 'cleanup failed', None, None),
                     ('ValueError', 'repetition failed', 0, 'context')]


def _cause():
    try:
        raise KeyError('handled')
    except KeyError:
        raise RuntimeError('outer') from ValueError('root')


def _suppressed():
    try:
        raise KeyError('hidden')
    except KeyError:
        raise RuntimeError('outer') from None


def _cycle():
    first, second = RuntimeError('outer'), KeyError('inner')
    first.__context__, second.__context__ = second, first
    raise first


def _group():
    try:
        raise OSError('disk')
    except OSError as nested:
        shared = ValueError('shared')
        raise ExceptionGroup('outer', [shared, TypeError('t'), shared]) from nested


@pytest.mark.parametrize('raise_error, expected', [
    (_cause, [('RuntimeError', 'outer', None, None), ('ValueError', 'root', 0, 'cause')]),
    (_suppressed, [('RuntimeError', 'outer', None, None)]),
    (_cycle, [('RuntimeError', 'outer', None, None), ('KeyError', "'inner'", 0, 'context'),
              ('RuntimeError', 'outer', 1, 'context')]),
    (_group, [('ExceptionGroup', 'outer (3 sub-exceptions)', None, None),
              ('OSError', 'disk', 0, 'cause'), ('ValueError', 'shared', 0, 'group'),
              ('TypeError', 't', 0, 'group'), ('ValueError', 'shared', 0, 'group')]),
])
def test_error_chain_shapes(tmp_path, raise_error, expected):
    def evaluate(subject, context):
        raise_error()
    with pytest.raises(BaseException):
        Experiment(subject=SimpleNamespace(process=lambda x: x),
                   protocol=CallableProtocol('fails', evaluate), output_dir=tmp_path/'run').run()
    manifest = json.loads((tmp_path/'run/experiment.json').read_text())
    assert _saved_chain(tmp_path/'run')[1] == expected
    repeats = {i: e['same_as'] for i, e in enumerate(manifest['error_chain']) if 'same_as' in e}
    assert repeats == {'_cycle': {2: 0}, '_group': {4: 2}}.get(raise_error.__name__, {})


def _run_failing(tmp_path, error, name='run'):
    def evaluate(subject, context):
        raise error
    with pytest.raises(BaseException) as raised:
        Experiment(subject=SimpleNamespace(process=lambda x: x),
                   protocol=CallableProtocol('fails', evaluate), output_dir=tmp_path/name).run()
    assert raised.value is error
    return json.loads((tmp_path/name/'experiment.json').read_text())


def test_error_chain_is_bounded(tmp_path):
    from brainscore.experiments import runner
    deep = KeyError('innermost')
    for index in range(10_000):  # Deeper than the recursion limit.
        outer = KeyError(index)
        outer.__context__, deep = deep, outer
    wide = ExceptionGroup('wide', [ValueError(i) for i in range(1000)])
    for error, name in ((deep, 'deep'), (wide, 'wide')):
        chain = _run_failing(tmp_path, error, name)['error_chain']
        assert len(chain) == runner._ERROR_CHAIN_LIMIT
        assert any(e.get('truncated') for e in chain)


@pytest.mark.parametrize('diagnostic', ['formatter', 'chain_helper'])
@pytest.mark.parametrize('raised', [RuntimeError, KeyboardInterrupt, SystemExit])
def test_failing_diagnostics_never_replace_the_original(tmp_path, monkeypatch, diagnostic, raised):
    from brainscore.experiments import runner
    if diagnostic == 'formatter':
        class Original(Exception):
            def __str__(self):
                raise raised('broken __str__')
        manifest = _run_failing(tmp_path, Original())
        assert manifest['error'] == {'type': 'Original', 'message': '<unprintable Original>'}
        assert manifest['error_chain'][0]['message'] == '<unprintable Original>'
    else:
        def broken(error):
            raise raised('diagnostics failed')
        monkeypatch.setattr(runner, '_error_chain', broken)
        manifest = _run_failing(tmp_path, ValueError('original'))
        assert manifest['error'] == {'type': 'ValueError', 'message': 'original'}
        assert 'error_chain' not in manifest
    assert manifest['status'] == 'failed'


def test_final_manifest_write_failure_keeps_original_in_python_chain(tmp_path, monkeypatch):
    from brainscore.experiments import runner
    write = runner._write
    def full_disk(path, value):
        if value.get('status') == 'failed':
            raise OSError('no space left')
        write(path, value)
    monkeypatch.setattr(runner, '_write', full_disk)
    def evaluate(subject, context):
        raise ValueError('original')
    with pytest.raises(OSError) as raised:
        Experiment(subject=SimpleNamespace(process=lambda x: x),
                   protocol=CallableProtocol('fails', evaluate), output_dir=tmp_path/'run').run()
    assert str(raised.value.__context__) == 'original'


def test_record_budget_covers_activity_and_fails_experiment_with_cleanup(tmp_path):
    from brainscore.run_record import RecordingBudgetExceeded

    def tools(max_bytes):
        return [RecordInputsOutputs(max_bytes=max_bytes), RecordActivity(['population'])]

    subject = FixtureSubject()
    result = Experiment(subject=subject, protocol=protocol(), tools=tools(10 ** 6),
        instrumentation=TorchInstrumentation({'population': subject.layer}),
        output_dir=tmp_path/'fits').run()
    record = json.loads((result.directory/'inputs_outputs'/'manifest.json').read_text())
    assert result.manifest['status'] == record['status'] == 'complete'
    assert result.manifest['plan']['tools'][0]['config'] == {'max_bytes': 10 ** 6}
    assert any(e['kind'] == 'activity' for e in rows(result.directory))
    # Envelopes carry elapsed times, so the size varies slightly between runs.
    cap = record['budget']['reserved_bytes'] // 2

    subject = FixtureSubject()
    with pytest.raises(RecordingBudgetExceeded):
        Experiment(subject=subject, protocol=protocol(), tools=tools(cap),
            instrumentation=TorchInstrumentation({'population': subject.layer}),
            output_dir=tmp_path/'short').run()
    experiment = json.loads((tmp_path/'short'/'experiment.json').read_text())
    record = json.loads((tmp_path/'short'/'inputs_outputs'/'manifest.json').read_text())
    assert experiment['status'] == record['status'] == 'failed'
    assert experiment['error']['type'] == 'RecordingBudgetExceeded'
    assert record['budget']['reserved_bytes'] <= cap and record['budget']['exceeded']
    assert {a['path'] for a in experiment['artifacts']} == {
        'inputs_outputs/manifest.json', 'inputs_outputs/events.jsonl'}
    assert len(subject.layer._forward_hooks) == 0 and subject.state == 0


def test_default_record_tool_config_is_unchanged():
    assert RecordInputsOutputs().describe() == {}


@pytest.mark.parametrize('caught', [False, True])
def test_record_failure_keeps_original_error_and_fails_run(tmp_path, caught):
    def evaluate(subject, context):
        try:
            context.record('output', object())
        except TypeError:
            if not caught:
                raise
        context.record('output', 'after the loss')
    with pytest.raises(RuntimeError if caught else TypeError):
        Experiment(subject=SimpleNamespace(infer=lambda x: x),
                   protocol=CallableProtocol('lossy', evaluate, methods=['infer']),
                   tools=[RecordInputsOutputs()], output_dir=tmp_path/'run').run()
    experiment = json.loads((tmp_path/'run'/'experiment.json').read_text())
    record = json.loads((tmp_path/'run'/'inputs_outputs'/'manifest.json').read_text())
    assert experiment['status'] == record['status'] == 'failed'
    if caught:
        assert 'caught subject or tool error' in experiment['error']['message']
    else:
        assert experiment['error']['type'] == 'TypeError'
    assert [e['kind'] for e in rows(tmp_path/'run')] == ['repetition_start']  # nothing after the loss


def test_output_preflight_fails_before_subject_or_session(tmp_path, monkeypatch):
    subject = FixtureSubject()
    calls = []
    def denied(*args, **kwargs):
        calls.append(kwargs['dir'])
        raise PermissionError('Output is not writable')
    monkeypatch.setattr('brainscore.experiments._storage.tempfile.TemporaryFile', denied)
    experiment = Experiment(
        subject=subject, protocol=protocol(), output_dir=tmp_path / 'new' / 'run',
    )
    with pytest.raises(PermissionError, match='Cannot write experiment output') as raised:
        experiment.validate()
    assert 'not writable' in str(raised.value.__cause__)
    assert raised.value.filename == str(experiment.output_dir)
    assert calls == [tmp_path]
    assert subject.resets == subject.state == 0
    assert not (tmp_path / 'new').exists()


def test_output_preflight_leaves_no_files(tmp_path):
    experiment = Experiment(
        subject=FixtureSubject(), protocol=protocol(),
        output_dir=tmp_path / 'new' / 'run',
    )
    experiment.validate()
    assert list(tmp_path.iterdir()) == []


def test_output_preflight_rejects_file_parent(tmp_path):
    parent = tmp_path / 'file'
    parent.write_text('occupied')
    subject = FixtureSubject()
    experiment = Experiment(
        subject=subject, protocol=protocol(), output_dir=parent / 'run',
    )
    with pytest.raises(NotADirectoryError):
        experiment.validate()
    assert subject.resets == 0


def test_tool_bridge_checks_storage_before_connecting(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path
    source = Path(__file__).parents[2] / 'examples/libero/serve_tool_bridge.py'
    spec = importlib.util.spec_from_file_location('preflight_bridge', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, 'openpi_client', SimpleNamespace(msgpack_numpy=object()))
    connections, closes = [], []
    monkeypatch.setattr(module, 'OpenPIPolicyClient', lambda *a: connections.append(a))
    monkeypatch.setattr(module.socket_deadline, 'close', lambda *a, **k: closes.append(a))
    def denied(*args, **kwargs):
        raise PermissionError('No recording storage')
    monkeypatch.setattr('brainscore.experiments._storage.tempfile.TemporaryFile', denied)
    bridge = module.Bridge(
        'ws://unused', tmp_path / 'new', 'baseline',
        suite='libero_spatial', trials_per_task=1, horizon=5,
    )
    with pytest.raises(PermissionError, match='Cannot write experiment output') as raised:
        bridge.handler(object())
    assert 'No recording storage' in str(raised.value.__cause__)
    assert raised.value.filename == str(tmp_path / 'new' / 'connection-1')
    assert connections == []
    assert len(closes) == 1 and not bridge.lock.locked()


def test_tool_bridge_rejects_reused_directory_before_connecting(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path
    source = Path(__file__).parents[2] / 'examples/libero/serve_tool_bridge.py'
    spec = importlib.util.spec_from_file_location('collision_bridge', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, 'openpi_client', SimpleNamespace(msgpack_numpy=object()))
    connections = []
    monkeypatch.setattr(module, 'OpenPIPolicyClient', lambda *a: connections.append(a))
    monkeypatch.setattr(module.socket_deadline, 'close', lambda *a, **k: None)
    (tmp_path / 'connection-1').mkdir()
    bridge = module.Bridge(
        'ws://unused', tmp_path, 'baseline', suite='libero_spatial',
        trials_per_task=1, horizon=5,
    )
    with pytest.raises(FileExistsError):
        bridge.handler(object())
    assert connections == [] and bridge.connection == 0 and not bridge.lock.locked()


def test_session_protocol_relies_on_the_declared_contract(tmp_path):
    duck = SimpleNamespace(identifier='duck', in_channels={'observation'}, out_channels={'behavior'},
                           participate=lambda session: None, reset=lambda: None)
    with pytest.raises(TypeError, match='requires a Subject'):
        protocol().validate(duck)

    @contextmanager
    def factory(repetition):
        yield SimpleNamespace(next_input=lambda: None)
    undeclared = SessionProtocol('fixture', factory, required_input_channels=('observation',),
                                 requested_output_channels=('behavior',))
    with pytest.raises(TypeError, match='must return a Session'):
        Experiment(subject=FixtureSubject(), protocol=undeclared, output_dir=tmp_path / 'run').run()


@pytest.mark.parametrize('axis,expected_count', [(None, 1), (-1, 6), (1, 12)])
def test_record_and_ablate_share_tensor_coordinates(axis, expected_count):
    module = torch.nn.Identity()
    provider = TorchInstrumentation({'layer': module})
    selection = Selection(layer='layer', indices=[1], axis=axis)
    inputs = torch.arange(1., 25.).reshape(1, 2, 3, 4)
    captured = []
    with provider.record([selection], lambda name, value: captured.append(value['array'])):
        with provider.ablate([selection]):
            output = module(inputs)
    assert (output == 0).sum().item() == expected_count
    # The recorder was attached before the intervention and saw the original values.
    assert captured[0].size == expected_count
    assert not module._forward_hooks
    torch.testing.assert_close(module(inputs), inputs)


@pytest.mark.parametrize('operation', ['record', 'ablate', 'scale'])
def test_noncontiguous_flat_selection_preserves_layout_and_source(operation):
    module = torch.nn.Identity()
    provider = TorchInstrumentation({'layer': module})
    inputs = torch.arange(1., 25.).reshape(1, 2, 3, 4).transpose(1, 3)
    original = inputs.clone()
    target = Selection(layer='layer', indices=[1], axis=None, expected_shape=tuple(inputs.shape[1:]))
    seen = []
    scope = (provider.record([target], lambda name, value: seen.append(value['array']))
             if operation == 'record' else provider.ablate([target]) if operation == 'ablate'
             else provider.scale([target], factor=0.5))
    with scope:
        output = module(inputs)
    torch.testing.assert_close(inputs, original)
    if operation == 'record':
        np.testing.assert_equal(seen[0], original.reshape(1, -1)[:, [1]].numpy())
    else:
        expected = original.reshape(1, -1).clone()
        expected[:, 1] *= 0 if operation == 'ablate' else 0.5
        torch.testing.assert_close(output, expected.reshape(inputs.shape))
    assert not module._forward_hooks


def test_unsupported_coordinate_system_is_rejected_before_attaching_tools():
    target = Selection(layer='layer', indices=[1], axis=None)
    provider = TorchInstrumentation({'layer': torch.nn.Identity()})
    with pytest.raises(ValueError, match='last-axis'):
        provider.validate('attribute', [target])
    from brainscore.experiments.backends.openpi_remote import RemoteOpenPIInstrumentation
    with pytest.raises(ValueError, match='last-axis'):
        RemoteOpenPIInstrumentation._scope('record', [target])


def test_resnet_notebook_subject_works_in_experiments_and_scoring(tmp_path):
    """Execute the notebook's actual adapter with a tiny network, without weights."""
    import ast
    import json
    from pathlib import Path
    from brainscore import score
    from brainscore_core import Benchmark, Score, Subject
    from brainscore_core.streaming import StreamEvent
    from brainscore.experiments import Experiment
    notebook = json.loads((Path(__file__).parents[2] / 'notebooks/experiments/09_recording_and_silencing_resnet18.ipynb').read_text())
    source = next(''.join(cell['source']) for cell in notebook['cells']
                  if 'class ImageSubject(Subject):' in ''.join(cell.get('source', [])))
    tree = ast.parse(source)
    adapter = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
    from PIL import Image
    # The notebook prepares each photo for the network; a tiny stand-in keeps the test free of weights.
    namespace = dict(Subject=Subject, torch=torch, np=np, StreamEvent=StreamEvent,
                     BehavioralAssembly=BehavioralAssembly, Image=Image,
                     preprocess=lambda image: torch.from_numpy(np.asarray(image)).permute(2, 0, 1))
    exec(compile(ast.Module(body=[adapter], type_ignores=[]), '<notebook-adapter>', 'exec'), namespace)
    class ToFloat(torch.nn.Module):
        def forward(self, pixels):
            return torch.nn.functional.linear(pixels.flatten(1).float(), torch.ones(2, 3))
    subject = namespace['ImageSubject'](ToFloat().eval())
    inputs = np.ones((1, 1, 1, 3), dtype=np.uint8)  # one 1x1 uint8 photo with 3 colour channels
    def session():
        return Session([StreamEvent(channel='vision:image', payload=inputs.copy(), t_ms=0)], ['behavior'])
    class SessionBenchmark(Benchmark):
        identifier = 'notebook-channel-transfer'
        parent = 'behavior'
        required_input_channels = {'vision:image'}
        requested_output_channels = {'behavior'}
        def __call__(self, subject):
            run = session()
            subject.participate(run)
            return Score(float(run.collect(channel='behavior').sum()))
    result = score(subject, SessionBenchmark(), check_mem=False)
    assert float(result) == pytest.approx(1)
    experiment = Experiment(
        subject=subject,
        protocol=SessionProtocol(
            identifier='notebook-channels', session_factory=lambda repetition: nullcontext(session()),
            required_input_channels=['vision:image'], requested_output_channels=['behavior'],
        ),
        output_dir=tmp_path / 'experiment',
    )
    assert experiment.run().manifest['status'] == 'complete'

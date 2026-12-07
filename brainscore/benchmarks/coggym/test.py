"""Registration delegates evaluation and preserves failures and raw scores."""
import json
import math
from types import SimpleNamespace

import pytest

import brainscore
from brainscore.benchmarks.coggym import EXPERIMENTS
from brainscore.benchmarks.coggym.benchmark import CogGymBenchmark
from brainscore.experiments import Experiment, RecordInputsOutputs
from brainscore.harnesses import coggym
from brainscore_core.compatibility import CompatibilityError
from brainscore_core.contract import Subject

from brainscore import LoadError

from tests.coggym_stand_in import ANALYZE_ROW, default_place, write_ready_folder
from tests.test_harnesses.test_coggym import image_part, reference, make_subject, reply_with_trial

pytestmark = pytest.mark.unit


@pytest.fixture
def scored_reference(reference, tmp_path, monkeypatch):
    root, stand_in = reference
    monkeypatch.setenv('RESULTCACHING_HOME', str(tmp_path / 'cache'))
    stand_in.analyze(ANALYZE_ROW)
    return root, stand_in


_SLIDER = "SimpleNamespace(tag='rating', type='single-slider', slider_config={'min': 0, 'max': 100}, option=[])"
_CHOICE = "SimpleNamespace(tag='pick', type='multi-choice', slider_config=None, option=['A', 'B'])"
_TEXTBOX = "SimpleNamespace(tag='know', type='textbox', slider_config=None, option=[])"


# Replies that CogGym's parser reads although they are not a plain JSON rating, with its value.
_READ = {'placeholder': ('{"answer": <number between 0 and 100>}', 0),
         'prose': ('Maybe 20, but perhaps 40.', 20),
         'clamped': ('{"answer": 150}', 100)}      # CogGym clamps a value outside the scale


def _native(i, state, query=_SLIDER):
    """CogGym's result entry for trial ``i`` with an answer ``valid``, ``missing`` or a form of ``_READ``."""
    if query == _CHOICE:
        index = -1 if state == 'missing' else 0
        return {'trial_id': f'trial-{i}', 'response': 'A' if index == 0 else 'neither',
                'parsed': {'pick': {'selected_index': index}},
                'scores': {'pick': {'scorable': index == 0}}}
    if query == _TEXTBOX:      # CogGym's parser keeps the text; its scorer fits only a number
        text = 'I cannot say.' if state == 'missing' else 'About 5.'
        score = ({'scorable': False, 'type': 'textbox', 'text': text} if state == 'missing'
                 else {'scorable': True, 'model_value': 5.0, 'human_mean': 5.0})
        return {'trial_id': f'trial-{i}', 'response': text, 'parsed': {'know': {'text': text}},
                'scores': {'know': score}}
    response, value = {**_READ, 'missing': ('I cannot say.', None)}.get(state, ('{"answer": 42}', 42))
    return {'trial_id': f'trial-{i}', 'response': response, 'parsed': {'rating': {'value': value}},
            'scores': {'rating': {'scorable': value is not None}}}


def _runs(stand_in, *runs, query=_SLIDER, trials=10):
    """CogGym gives one result list for each repetition: ``runs`` are sets of (index, state)."""
    native = [[_native(i, dict(run).get(i, 'valid'), query) for i in range(trials)] for run in runs]
    stand_in.cli(f'''
TRIALS = [f'trial-{{i}}' for i in range({trials})]


def _selected_trials(*args, **kwargs):
    return [SimpleNamespace(id=trial, queries=[{query}]) for trial in TRIALS]


def _run_experiment(experiment, selected, provider, *args):
    for trial in selected:      # every trial reaches the subject; CogGym's parse is scripted
        provider.complete_with_metadata(*build_messages(trial, experiment), *args)
    RUNS.append(1)
    return {native!r}[len(RUNS) - 1]
''')
    return native


def _slider_run(stand_in, read=(), missing=(), trials=10, form='placeholder'):
    """One repetition of ``trials`` slider trials: answers by index read from ``form``, missing or valid."""
    run = {(i, form) for i in read} | {(i, 'missing') for i in missing}
    return _runs(stand_in, run, trials=trials)[0]


def _registered(root, tmp_path, repetitions=1):
    return brainscore.load_benchmark('CogGym.Hu2023Fine.exp1', folder=root, repetitions=repetitions,
                                     reset=lambda repetition: None, output_dir=tmp_path / 'registered')


def _score(subject, root, tmp_path, repetitions=1):
    return brainscore.score(subject, _registered(root, tmp_path, repetitions), check_mem=False)


def test_answer_states_leave_native_results_unchanged(scored_reference, tmp_path):
    root, stand_in = scored_reference
    native = _slider_run(stand_in, read={0}, missing={1})
    direct = coggym.CogGymRunner(root, model='fixture', repetitions=1).run(
        SimpleNamespace(complete_with_metadata=lambda *args: None),
        output_dir=tmp_path / 'direct', reset=lambda repetition: None,
    )
    assert direct['experiments'][0]['r2'] == 0.375
    saved = json.loads((tmp_path / 'direct/run-001.json').read_text())
    assert saved['trials'] == native
    assert saved['umi']['response_validation'] == direct['response_validation']['repetitions'][0]


@pytest.mark.parametrize('form', sorted(_READ))
def test_an_answer_that_coggyms_parser_reads_is_valid(scored_reference, tmp_path, form):
    root, stand_in = scored_reference
    _slider_run(stand_in, read={0, 1}, form=form)
    subject = _ParticipateOnlySubject()
    score = _score(subject, root, tmp_path)
    assert len(subject.requests) >= 10
    assert score.attrs['compatibility']['match'] == 'full'
    assert float(score) == 0.375                          # CogGym's own number
    assert (score.attrs['n_valid'], score.attrs['n_invalid'], score.attrs['n_missing']) == (10, 0, 0)
    assert score.attrs['result_validity'] == 'valid'
    assert "CogGym's own parser" in score.attrs['answer_policy']


def test_two_questions_with_one_tag_are_a_fault_of_the_run(reference, tmp_path, monkeypatch):
    """One parsed value would stand for both answers: refused before any call."""
    monkeypatch.setenv('BRAINSCORE_ENVIRONMENTS_HOME', str(tmp_path / 'folders'))
    monkeypatch.setenv('RESULTCACHING_HOME', str(tmp_path / 'cache'))
    write_ready_folder(default_place(tmp_path / 'folders'), analyze=ANALYZE_ROW, cli=f"""
def _selected_trials(*args, **kwargs):
    return [SimpleNamespace(id=trial, queries=[{_SLIDER}, {_SLIDER}]) for trial in TRIALS]
""")
    subject = _ParticipateOnlySubject()
    with pytest.raises(RuntimeError, match='one tag'):
        brainscore.score(subject, 'CogGym.Hu2023Fine.exp1', check_mem=False)
    assert subject.requests == []


def test_each_question_is_one_answer_and_an_instruction_is_none(scored_reference, tmp_path):
    """Three queries a trial: an instruction, a choice CogGym read, and a multi-slider with
    one rating it did not read."""
    root, stand_in = scored_reference
    stand_in.cli("""
def _selected_trials(*args, **kwargs):
    queries = [SimpleNamespace(tag='note', type='text-instruction'),
               SimpleNamespace(tag='pick', type='multi-choice', option=['A', 'B']),
               SimpleNamespace(tag='ratings', type='multi-slider', option=['A', 'B'])]
    return [SimpleNamespace(id=trial, queries=queries) for trial in TRIALS]


def _run_experiment(experiment, selected, provider, *args):
    parsed = {'pick': {'selected_index': 0}, 'ratings': {'values': {'A': 10, 'B': None}}}
    return [{'trial_id': trial.id, 'parsed': parsed, 'scores': {'pick': {'scorable': True}},
             'response': provider.complete_with_metadata(*build_messages(trial, experiment), *args)['text']}
            for trial in selected]
""")
    score = _score(_ParticipateOnlySubject(), root, tmp_path)
    assert (score.attrs['n_trials'], score.attrs['n_valid'], score.attrs['n_missing']) == (6, 3, 3)


def test_a_missing_answer_is_counted_missing(scored_reference, tmp_path):
    root, stand_in = scored_reference
    _slider_run(stand_in, missing={3})
    score = _score(make_subject(reply_with_trial), root, tmp_path)
    assert (score.attrs['n_invalid'], score.attrs['n_missing']) == (0, 1)
    assert score.attrs['result_validity'] == 'valid'


@pytest.mark.parametrize('r2', ['0.375', 'None'])
def test_a_share_above_the_limit_is_returned_marked_invalid(scored_reference, tmp_path, r2):
    root, stand_in = scored_reference
    _slider_run(stand_in, missing={0, 1}, trials=5)
    stand_in.analyze(f'''
def analyze(*args, **kwargs):
    return [{{'model': 'fixture', 'experiment': 'Hu2023Fine/exp1', 'r2': {r2}}}], [], []
''')
    score = _score(make_subject(reply_with_trial), root, tmp_path)   # raises nothing
    assert score.attrs['result_validity'] == 'invalid'
    assert score.attrs['result_validity_reason']
    assert (score.attrs['n_invalid'], score.attrs['n_missing']) == (0, 2)
    if r2 == 'None':      # no fit: the result is still returned, marked invalid
        assert math.isnan(float(score))
    else:
        assert float(score) == 0.375
    assert json.loads((tmp_path / 'registered/experiment.json').read_text())['status'] != 'failed'


def test_a_result_for_another_experiment_is_a_fault_of_the_run(scored_reference, tmp_path):
    root, stand_in = scored_reference
    stand_in.analyze('''
def analyze(*args, **kwargs):
    return [{'model': 'fixture', 'experiment': 'Hu2023Fine/exp2', 'r2': 0.5}], [], []
''')
    with pytest.raises(RuntimeError, match='requested model and experiment'):
        _score(make_subject(reply_with_trial), root, tmp_path)


def test_public_experiments_are_registered_lazily():
    # Representative registrations: a text slider experiment and a video choice experiment.
    assert {'CogGym.Hu2023Fine.exp1', 'CogGym.Fu2025Hierarchical.exp1'} <= set(brainscore.benchmark_registry)
    # In the manifest, but not registered: CogGym's scorer matches none of its trials.
    assert 'CogGym.Fu2025Hierarchical.exp2' not in brainscore.benchmark_registry
    assert EXPERIMENTS['Hu2023Fine/exp1'] == 'text'
    assert EXPERIMENTS['Fu2025Hierarchical/exp2'] == 'video'


def test_with_installs_off_a_missing_folder_stops_the_load_before_model_use(monkeypatch, tmp_path):
    # No folder at the place of CogGym's folders, and installs are off: one clear error.
    monkeypatch.setenv('BRAINSCORE_ENVIRONMENTS_HOME', str(tmp_path / 'none'))
    monkeypatch.setenv('BS_INSTALL_DEPENDENCIES', 'no')
    with pytest.raises(LoadError, match='BS_INSTALL_DEPENDENCIES'):
        brainscore.load_benchmark('CogGym.Hu2023Fine.exp1')
    with pytest.raises(LoadError, match='BS_INSTALL_DEPENDENCIES'):     # the named score path too
        brainscore.score(make_subject(reply_with_trial), 'CogGym.Hu2023Fine.exp1', check_mem=False)
    assert not (tmp_path / 'none').exists()


def test_the_default_folder_needs_no_folder_argument(reference, tmp_path, monkeypatch):
    # A ready folder at the default place under BRAINSCORE_ENVIRONMENTS_HOME: no folder= needed.
    monkeypatch.setenv('BRAINSCORE_ENVIRONMENTS_HOME', str(tmp_path / 'folders'))
    write_ready_folder(default_place(tmp_path / 'folders'), analyze=ANALYZE_ROW)
    assert math.isnan(float(brainscore.load_benchmark('CogGym.Hu2023Fine.exp1').ceiling))


def test_registered_scoring_preserves_raw_score_and_repetitions(scored_reference, tmp_path, monkeypatch):
    root, _ = scored_reference
    resets, calls = [], []
    def capture(prompt):
        calls.append(prompt)
        return reply_with_trial(prompt)
    benchmark = brainscore.load_benchmark(
        'CogGym.Hu2023Fine.exp1', folder=root, reset=resets.append,
        repetitions=2, max_tokens=1234, output_dir=tmp_path / 'scored',
    )
    monkeypatch.setenv('RESULTCACHING_HOME', str(tmp_path / 'cache'))
    score = brainscore.score(make_subject(capture), benchmark, check_mem=False)
    assert float(score) == float(score.attrs['raw']) == 0.375
    assert score.attrs['normalized'] is False
    assert score.attrs['ceiling'].attrs['status'] == 'not_estimated'
    assert score.attrs['metric'] == 'pearson_r_squared'
    assert score.attrs['benchmark_version'] == 1
    assert score.attrs['compatibility']['match'] == 'full'
    assert score.attrs['configuration']['repetitions'] == 2
    assert resets == [1, 2]
    assert len(calls) == 6
    # The stated policy and its limit. The stand-in's fit reports no checked question, so no
    # answer was checked against the limit: the result is not valid, the value stays.
    assert score.attrs['result_validity'] == 'invalid'
    assert 'no trial' in score.attrs['result_validity_reason']
    assert "CogGym's own fit" in score.attrs['answer_policy']
    # The benchmark's settings reach the reply on the task's Text response.
    assert all(call.response.max_tokens == 1234 for call in calls)
    assert all(call.response.temperature == 1.0 for call in calls)
    assert score.attrs['input_adaptation']['kind'] == 'subject_prompt'
    assert 'system text' in score.attrs['input_adaptation']['reason']
    assert score.attrs['benchmark_identifier'] == benchmark.identifier
    assert '.repeats-2.tokens-1234.temperature-1.0' in benchmark.identifier
    assert (tmp_path / 'scored/coggym/analysis.json').is_file()


def test_protocol_and_plain_runner_produce_identical_reference_artifacts(scored_reference, tmp_path):
    root, _ = scored_reference
    benchmark = brainscore.load_benchmark('CogGym.Hu2023Fine.exp1', folder=root)
    direct = coggym.CogGymRunner(root, experiment='Hu2023Fine/exp1', model='fixture', max_tokens=512, repetitions=5)
    from types import SimpleNamespace
    def complete(system, messages, model, temperature, max_tokens):
        return {'text': messages[0]['content'], 'reasoning': None, 'token_usage': None}
    direct.run(SimpleNamespace(complete_with_metadata=complete),
               output_dir=tmp_path / 'direct', reset=lambda repetition: None)
    result = Experiment(
        subject=make_subject(reply_with_trial),
        protocol=benchmark.protocol(model='fixture', reset=lambda repetition: None),
        tools=[RecordInputsOutputs()], output_dir=tmp_path / 'registered',
    ).run()
    plain = json.loads((tmp_path / 'direct/run-001.json').read_text())
    wrapped = json.loads((result.directory / 'coggym/run-001.json').read_text())
    assert wrapped == plain
    assert float(result.value) == 0.375
    assert sum(event['kind'] == 'input' and event['payload'].channel == 'text'
               for event in result.record.events()) == 15


@pytest.mark.parametrize('value', [float('nan'), float('inf')])
def test_a_nonfinite_fit_fails_and_preserves_results(scored_reference, tmp_path, value):
    root, stand_in = scored_reference
    # CogGym writes no fit as None; a nonfinite value must never become a score.
    stand_in.analyze(f'''
def analyze(*args, **kwargs):
    return [{{'model': 'fixture', 'experiment': 'Hu2023Fine/exp1', 'r2': {value if value is None else f"float('{value}')"}}}], [], []
''')
    benchmark = brainscore.load_benchmark('CogGym.Hu2023Fine.exp1', folder=root,
        reset=lambda repetition: None, output_dir=tmp_path / 'run')
    with pytest.raises(ValueError):
        benchmark(make_subject(reply_with_trial))
    assert (tmp_path / 'run/coggym/run-001.json').is_file()
    assert json.loads((tmp_path / 'run/experiment.json').read_text())['status'] == 'failed'


def test_feature_only_model_rejected_before_requests(scored_reference):
    root, _ = scored_reference
    benchmark = brainscore.load_benchmark('CogGym.Hu2023Fine.exp1', folder=root,
        reset=lambda repetition: None)
    # score() runs the one pre-flight; the benchmark checks nothing itself.
    result = brainscore.score(brainscore.load_model('chance-baseline'), benchmark, check_mem=False)
    assert result.attrs['status'] == 'N/A'


def test_configuration_is_not_discarded_on_domain_fallback():
    with pytest.raises(TypeError, match='unified registry'):
        brainscore.load_benchmark('some-domain-benchmark', repetitions=2)


def test_video_registration_preserves_still_image_instructions(reference):
    root, stand_in = reference
    (root / 'checkout/evaluation/public_manifest.json').write_text(json.dumps({
        'experiments': [{'path': 'Fu2025Hierarchical/exp1'}],
    }))
    content = [{'type': 'text', 'text': 'instructions'}, image_part(), {'type': 'video', 'path': '/clip.mp4'}]
    stand_in.cli(f'''
def build_messages(trial, experiment):
    return 'system', [{{'role': 'user', 'content': {content!r}}}]
''')
    benchmark = brainscore.load_benchmark('CogGym.Fu2025Hierarchical.exp1', folder=root)
    protocol = benchmark.protocol(model='fixture', reset=lambda repetition: None)
    assert set(protocol.metadata['modalities']) == {'text', 'image', 'video'}
    # The still images and the clips are both required inputs.
    assert benchmark.required_input_channels == {'instruction', 'text', 'vision:image', 'vision:video'}


def test_a_video_experiment_is_na_for_a_subject_that_takes_no_video(reference):
    root, stand_in = reference
    (root / 'checkout/evaluation/public_manifest.json').write_text(json.dumps({
        'experiments': [{'path': 'Fu2025Hierarchical/exp1'}],
    }))
    content = [{'type': 'text', 'text': 'instructions'}, image_part(), {'type': 'video', 'path': '/clip.mp4'}]
    stand_in.cli(f'''
def build_messages(trial, experiment):
    return 'system', [{{'role': 'user', 'content': {content!r}}}]
''')
    benchmark = brainscore.load_benchmark('CogGym.Fu2025Hierarchical.exp1', folder=root,
        reset=lambda repetition: None)
    subject = _ParticipateOnlySubject()
    subject.in_channels = frozenset({'instruction', 'text', 'vision:image'})
    # Without the clips the subject never sees the stimulus: N/A before any request.
    result = brainscore.score(subject, benchmark, check_mem=False)
    assert result.attrs['status'] == 'N/A'
    assert result.attrs['missing_channels'] == ['vision:video']
    assert subject.requests == []


def test_the_plain_runner_names_the_same_essential_input(reference):
    """The plain runner and the benchmark read one source: a subject without the clips
    is not compatible with either."""
    from brainscore_core.compatibility import check_compatibility
    root, stand_in = reference
    (root / 'checkout/evaluation/public_manifest.json').write_text(json.dumps({
        'experiments': [{'path': 'Fu2025Hierarchical/exp1'}],
    }))
    content = [{'type': 'text', 'text': 'instructions'}, image_part(), {'type': 'video', 'path': '/clip.mp4'}]
    stand_in.cli(f'''
def build_messages(trial, experiment):
    return 'system', [{{'role': 'user', 'content': {content!r}}}]
''')
    runner = coggym.CogGymRunner(root, model='fixture', experiment='Fu2025Hierarchical/exp1',
                                 modalities=('text', 'image', 'video'))
    subject = _ParticipateOnlySubject()
    subject.in_channels = frozenset({'instruction', 'text', 'vision:image'})
    with pytest.raises(CompatibilityError):
        check_compatibility(subject, runner)


class _ParticipateOnlySubject(Subject):
    """A contract subject: declarations, participate and reset; no process()."""

    identifier = "participate-only"
    in_channels = frozenset({"instruction", "text"})
    out_channels = frozenset({"behavior:text"})

    def __init__(self):
        self.requests, self.resets = [], []

    def participate(self, session):
        from brainscore_core.streaming import StreamEvent
        while (event := session.next_input()) is not None:
            self.requests.append(event.payload)
            session.respond(StreamEvent('behavior:text', event.payload, event.t_ms, dict(event.meta)))

    def reset(self):
        self.resets.append(len(self.requests))


def test_participate_only_subject_is_scored(scored_reference, tmp_path):
    root, _ = scored_reference
    subject = _ParticipateOnlySubject()
    benchmark = brainscore.load_benchmark(
        'CogGym.Hu2023Fine.exp1', folder=root, reset=lambda repetition: None,
        output_dir=tmp_path / 'run')
    score = benchmark(subject)
    assert float(score) == 0.375
    assert len(subject.requests) == 15
    events = _record_events(tmp_path / "run")
    inputs = [event['payload'] for event in events
              if event['kind'] == 'input' and event['payload'].channel == 'text']
    outputs = [event['payload'] for event in events if event['kind'] == 'output']
    assert len(inputs) == len(outputs) == 15
    assert all(output.channel == 'behavior:text' for output in outputs)


def test_the_plain_call_runs_and_keeps_an_active_intervention(reference, tmp_path, monkeypatch):
    """``score(subject, 'CogGym...')`` with no reset given: the subject is not reset, so an
    intervention applied around the run stays active (Contract Rules 5.12, 8.3, 8.5), and
    every trial reaches the subject (each trial is its own session with no trial memory)."""
    monkeypatch.setenv('BRAINSCORE_ENVIRONMENTS_HOME', str(tmp_path / 'folders'))
    write_ready_folder(default_place(tmp_path / 'folders'), analyze=ANALYZE_ROW)

    class Lesioned(_ParticipateOnlySubject):
        def __init__(self):
            super().__init__()
            self.lesion = 'active'         # applied by the caller around the run

        def reset(self):
            super().reset()
            self.lesion = None             # reset() removes interventions

    subject = Lesioned()
    score = brainscore.score(subject, 'CogGym.Hu2023Fine.exp1', check_mem=False)
    assert float(score.attrs['raw']) == 0.375
    assert subject.lesion == 'active' and subject.resets == []
    repetitions = score.attrs['configuration']['repetitions']
    trials = [request for request in subject.requests if str(request).startswith('trial-')]
    assert len(trials) == 3 * repetitions   # the stand-in's three trials in each repetition


@pytest.mark.parametrize('reset, stated', [(None, 'none'), (lambda repetition: None, 'caller')])
def test_the_record_states_whether_a_reset_was_given(scored_reference, tmp_path, reset, stated):
    """The score and the saved run file say truly whether a reset was given (rule 6.3)."""
    import json
    root, _ = scored_reference
    benchmark = brainscore.load_benchmark('CogGym.Hu2023Fine.exp1', folder=root, reset=reset,
                                          output_dir=tmp_path / 'run')
    score = benchmark(_ParticipateOnlySubject())
    saved = json.loads((tmp_path / 'run/coggym/run-001.json').read_text())
    assert score.attrs['configuration']['reset'].startswith(stated)
    assert saved['umi']['reset'].startswith(stated)


def _record_events(directory):
    from brainscore.experiments import read_events
    return read_events(directory)


def test_declares_the_instruction_and_text_in_and_a_written_answer_out(scored_reference):
    from tests.benchmark_declarations import assert_declares, assert_preflight
    root, _ = scored_reference
    benchmark = brainscore.load_benchmark('CogGym.Hu2023Fine.exp1', folder=root,
                                          reset=lambda repetition: None)
    assert_declares(benchmark, {'instruction', 'text'}, {'behavior:text'})
    assert_preflight(benchmark)


class _NoRawAnswer(Subject):
    """M9-01, the reviewer's case: written answer '42' with no raw answer. Core stores the
    trial as missing (a None raw answer is no answer), although answer_valid is True."""
    identifier = 'no-raw-answer'
    in_channels = {'text', 'instruction', 'vision:image'}
    out_channels = {'behavior:text'}
    required_channels = set()

    def participate(self, session):
        import numpy as np
        from brainscore_core.response_formats import response_record
        from brainscore_core.streaming import StreamEvent
        from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
        ids = []
        while (event := session.next_input()) is not None:
            if event.meta.get('stimulus_id') is not None and event.meta['stimulus_id'] not in ids:
                ids.append(event.meta['stimulus_id'])
        session.respond(StreamEvent('behavior:text', BehavioralAssembly(
            np.array(['42'] * len(ids), dtype=object), dims=['presentation'], coords={
                'stimulus_id': ('presentation', ids), 'raw_answer': ('presentation', [None] * len(ids)),
                'answer_valid': ('presentation', [True] * len(ids))},
            attrs={'response': response_record('behavior:text', 'test')}), None))

    def reset(self):
        pass


def test_a_text_answer_stored_as_missing_does_not_stop_the_run(scored_reference, tmp_path):
    """Contract Rule 6.2: a missing written answer reaches CogGym as a call with no reply.
    With no answer, CogGym has no scorable query and makes no row: its own outcome."""
    root, stand_in = scored_reference
    _trial_queries(stand_in)
    _no_row(stand_in)
    benchmark = brainscore.load_benchmark('CogGym.Hu2023Fine.exp1', folder=root,
                                          reset=lambda repetition: None, repetitions=2,
                                          output_dir=tmp_path / 'scored')
    score = brainscore.score(_NoRawAnswer(), benchmark, check_mem=False)
    assert math.isnan(float(score))
    assert score.attrs['n_missing'] == score.attrs['n_trials'] == 6
    assert score.attrs['result_validity'] == 'invalid'
    run = json.loads((tmp_path / 'scored' / 'coggym' / 'run-001.json').read_text())
    assert all('error' in trial and 'response' not in trial for trial in run['trials'])


def test_an_evaluator_that_cannot_import_a_module_is_one_clear_load_error(reference):
    root, _ = reference
    (root / 'checkout/evaluation/providers.py').write_text('import a_package_the_folder_lacks\n')
    with pytest.raises(LoadError) as refused:
        brainscore.load_benchmark('CogGym.Hu2023Fine.exp1', folder=root)
    message = str(refused.value)
    assert 'CogGym.Hu2023Fine.exp1' in message and 'a_package_the_folder_lacks' in message
    assert str(root) in message


@pytest.mark.parametrize('marker', ['[]', '{"revision": "a1cd9df1118fec80eba7463de237d1497d77e041"}', 'not json'])
def test_a_folder_with_an_incomplete_readiness_record_is_one_clear_load_error(reference, marker):
    root, _ = reference
    if marker.startswith('{'):           # the right commit and requirements, but no package list
        record = json.loads((root / 'ready.json').read_text())
        del record['freeze']
        marker = json.dumps(record)
    (root / 'ready.json').write_text(marker)
    with pytest.raises(LoadError, match='not a ready CogGym folder'):
        brainscore.load_benchmark('CogGym.Hu2023Fine.exp1', folder=root)


class _Answers(Subject):
    """Reads every input; answers every trial except those in ``omit`` (no answer event)."""

    identifier = 'some-answers'
    in_channels = frozenset({'instruction', 'text'})
    out_channels = frozenset({'behavior:text'})

    def __init__(self, omit=lambda trial: True):
        self.omit = omit

    def participate(self, session):
        from brainscore_core.streaming import StreamEvent
        while (event := session.next_input()) is not None:
            if event.channel == 'text' and not self.omit(event.payload):
                session.respond(StreamEvent('behavior:text', '{"answer": 42}', event.t_ms, dict(event.meta)))

    def reset(self):
        pass


def _no_row(stand_in):
    stand_in.analyze("def analyze(*args, **kwargs):\n    return [], [], []\n")


def _trial_queries(stand_in, scorable=True):
    """The stand-in's three trials ask one slider question; CogGym reads the JSON answer.
    ``scorable=False``: CogGym has no human data for the question, so no answer is scorable."""
    stand_in.cli(f"""
def _selected_trials(*args, **kwargs):
    return [SimpleNamespace(id=trial, queries=[{_SLIDER}]) for trial in TRIALS]


def _run_experiment(experiment, selected, provider, *args, **kwargs):
    import json
    results = []
    for trial in selected:
        try:
            raw = provider.complete_with_metadata(*build_messages(trial, experiment), *args)
        except Exception as error:      # CogGym's entry of a failed call
            results.append({{'trial_id': trial.id, 'error': str(error), 'model': args[0]}})
            continue
        value = json.loads(raw['text'])['answer']
        results.append({{'trial_id': trial.id, 'response': raw['text'],
                         'parsed': {{'rating': {{'value': value}}}}, 'scores': {{'rating': {{'scorable': {scorable}}}}}}})
    return results
""")


def _saved_score(tmp_path):
    from brainscore.experiments.runner import ExperimentResult
    return ExperimentResult.open(tmp_path / 'registered').value


def test_all_answers_missing_and_no_row_is_a_result_marked_invalid(scored_reference, tmp_path):
    root, stand_in = scored_reference
    _trial_queries(stand_in)
    _no_row(stand_in)          # CogGym makes no row when no answer is scorable
    score = _score(_Answers(), root, tmp_path)
    assert math.isnan(float(score))
    assert (score.attrs['n_trials'], score.attrs['n_missing']) == (3, 3)
    assert score.attrs['result_validity'] == 'invalid'
    assert 'no fit' in score.attrs['result_validity_reason']
    # Each answer keeps core's reason (not CogGym's own words for a call with no reply).
    run = json.loads((tmp_path / 'registered/coggym/run-001.json').read_text())
    issues = run['umi']['response_validation']['issues']
    assert {issue['trial_id'] for issue in issues} == {'trial-0', 'trial-1', 'trial-2'}
    assert all(issue['response_state'] == 'missing' for issue in issues)
    (reason, count), = score.attrs['response_validation']['reason_counts'].items()
    assert count == 3 and reason != 'no_answer'
    saved = _saved_score(tmp_path)
    assert (saved.attrs['n_trials'], saved.attrs['n_missing']) == (3, 3)
    assert saved.attrs['result_validity'] == 'invalid'
    assert saved.attrs['result_validity_reason'] == score.attrs['result_validity_reason']


def test_an_absent_row_that_the_counts_do_not_explain_is_a_fault_of_the_run(scored_reference, tmp_path):
    root, stand_in = scored_reference
    _trial_queries(stand_in)
    _no_row(stand_in)
    with pytest.raises(RuntimeError, match='scorable'):
        _score(_Answers(omit=lambda trial: False), root, tmp_path)


def test_scorable_queries_in_one_repetition_only_need_a_row(scored_reference, tmp_path):
    """CogGym's summary counts scorable queries in the second repetition only: no row is a
    fault of the analysis."""
    root, stand_in = scored_reference
    _trial_queries(stand_in, scorable=False)      # a recount of the trial scores would give zero
    _no_row(stand_in)
    stand_in.cli("SUMMARIES = []\n\n\ndef aggregate_experiment(rows, *args, **kwargs):\n"
                 "    SUMMARIES.append(rows)\n"
                 "    return {'n_scorable_queries': 2 if len(SUMMARIES) == 2 else 0}\n")
    with pytest.raises(RuntimeError, match='scorable'):
        _score(_Answers(omit=lambda trial: False), root, tmp_path, repetitions=2)


def test_valid_answers_with_no_human_data_and_no_row_are_a_result_marked_invalid(scored_reference, tmp_path):
    """Zero scorable queries: CogGym makes no row, and that is the experiment's result."""
    root, stand_in = scored_reference
    _trial_queries(stand_in, scorable=False)
    _no_row(stand_in)
    score = _score(_Answers(omit=lambda trial: False), root, tmp_path)
    assert math.isnan(float(score))
    assert (score.attrs['n_trials'], score.attrs['n_valid']) == (3, 3)
    assert score.attrs['result_validity'] == 'invalid'
    assert 'scorable' in score.attrs['result_validity_reason']


def test_sliders_read_from_prose_that_coggym_scores_need_a_row(scored_reference, tmp_path):
    """Every slider is read from prose, and CogGym scores the numbers: no row is then a fault
    of the analysis, not a result."""
    root, stand_in = scored_reference
    _slider_run(stand_in, read=range(10), form='prose')
    _no_row(stand_in)
    with pytest.raises(RuntimeError, match='scorable'):
        _score(make_subject(reply_with_trial), root, tmp_path)


def test_omitted_answer_events_are_counted_missing(scored_reference, tmp_path):
    root, stand_in = scored_reference
    _trial_queries(stand_in)
    score = _score(_Answers(omit=lambda trial: trial == 'trial-1'), root, tmp_path)
    assert float(score) == 0.375
    assert (score.attrs['n_trials'], score.attrs['n_valid'], score.attrs['n_missing']) == (3, 2, 1)
    assert score.attrs['result_validity'] == 'invalid'    # 1 of 3 is above 10 percent


def test_constant_answers_give_no_fit_marked_invalid(scored_reference, tmp_path):
    root, stand_in = scored_reference
    _slider_run(stand_in)
    stand_in.analyze("""
def analyze(*args, **kwargs):
    return [{'model': 'fixture', 'experiment': 'Hu2023Fine/exp1', 'r2': None, 'n_items': 10}], [], []
""")
    score = _score(make_subject(reply_with_trial), root, tmp_path)
    assert math.isnan(float(score))
    assert (score.attrs['n_valid'], score.attrs['n_invalid'], score.attrs['n_missing']) == (10, 0, 0)
    assert score.attrs['result_validity'] == 'invalid'
    assert 'variance' in score.attrs['result_validity_reason']
    saved = _saved_score(tmp_path)
    assert saved.attrs['result_validity'] == 'invalid'
    assert 'variance' in saved.attrs['result_validity_reason']


def test_a_choice_only_experiment_counts_every_answer(scored_reference, tmp_path):
    root, stand_in = scored_reference
    _runs(stand_in, {(0, 'missing'), (1, 'missing')}, query=_CHOICE)
    score = _score(make_subject(reply_with_trial), root, tmp_path)
    assert (score.attrs['n_trials'], score.attrs['n_valid'], score.attrs['n_missing']) == (10, 8, 2)
    assert score.attrs['result_validity'] == 'invalid'
    assert score.attrs['response_validation']['reason_counts'] == {'not_read_by_coggym': 2}


def test_a_textbox_answer_is_valid_only_when_coggyms_fit_uses_it(scored_reference, tmp_path):
    """Text with no number is in CogGym's parse but not in its fit: it is missing."""
    root, stand_in = scored_reference
    _runs(stand_in, {(0, 'missing'), (1, 'missing')}, query=_TEXTBOX)
    score = _score(make_subject(reply_with_trial), root, tmp_path)
    assert float(score) == 0.375                          # CogGym's own number
    assert (score.attrs['n_trials'], score.attrs['n_valid'], score.attrs['n_missing']) == (10, 8, 2)
    assert score.attrs['result_validity'] == 'invalid'
    assert score.attrs['response_validation']['reason_counts'] == {'not_read_by_coggym': 2}


@pytest.mark.parametrize('runs, validity', [
    (({(1, 'missing')}, {(1, 'missing'), (2, 'missing')}), 'invalid'),    # 3 of 20
    (({(1, 'missing'), (2, 'missing')}, set()), 'valid'),                 # 2 of 20, one repetition at 20 percent
])
def test_the_share_is_over_all_answers_of_all_repetitions(scored_reference, tmp_path, runs, validity):
    root, stand_in = scored_reference
    _runs(stand_in, *runs)
    score = _score(make_subject(reply_with_trial), root, tmp_path, repetitions=2)
    assert score.attrs['n_trials'] == 20
    assert score.attrs['result_validity'] == validity
    saved = _saved_score(tmp_path)
    assert (saved.attrs['n_invalid'], saved.attrs['n_missing']) == (score.attrs['n_invalid'], score.attrs['n_missing'])
    assert saved.attrs['result_validity'] == validity

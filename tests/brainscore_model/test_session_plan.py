"""The session plan: built once when a session starts, read by the capabilities.

``participate`` builds one plan (``_model/plan.py``) before any setup or compute;
a combination that cannot run is refused there. The calls a session makes to
the parts and the extractor are the calls of the code before the plan
(``tests/fixtures/session_call_log.json``, written at unified ``1808a13``): a
session that ran makes the same calls in the same order; a refused session is
refused again, after the same calls or fewer (a refusal may only move earlier).
"""
import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from brainscore import BrainScoreModel
from brainscore_core.compatibility import ExecutionNotFeasibleError
from brainscore_core.contract import TaskContext
from brainscore_core.responses import Choice, Scale, Segments, Text
from brainscore_core.streaming_helpers import stimulus_session
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from tests.brainscore_model.session_call_log import FIXTURE, capture
from tests.brainscore_model.test_behavior_paths import FITTING, STIMULI, _features

pytestmark = pytest.mark.unit


def test_every_session_makes_the_calls_of_the_code_before_the_plan():
    expected = json.loads(FIXTURE.read_text(encoding='utf-8'))
    found = capture()
    assert sorted(found) == sorted(expected)
    for name, before in expected.items():
        after = found[name]
        assert after['refused'] == before['refused'], name
        if before['refused']:
            assert after['calls'] == before['calls'][:len(after['calls'])], name
        else:
            assert after['calls'] == before['calls'], name


def _counting(calls):
    def extract(stimuli, layers, **kwargs):
        calls.append(('extract', tuple(layers)))
        return _features(stimuli, layers, **kwargs)
    return BrainScoreModel('planned', extractor={'text': extract}, in_channels={'text'},
                           region_layer_map={'IT': 'late'}, behavioral_readout_layer='late',
                           behavior_map={'behavior:choice': ('readout', 'argmax')})


def test_one_plan_per_session_and_none_after_it(monkeypatch):
    from brainscore._model import plan as plan_module
    built = []
    original = plan_module.plan_session
    monkeypatch.setattr(plan_module, 'plan_session',
                        lambda *a, **k: built.append(1) or original(*a, **k))
    model = _counting([])
    session = stimulus_session(STIMULI, ['neural:IT'], streaming=True)
    model.participate(session)
    assert built == [1] and model._session_plan is None


def test_trial_to_trial_variance_is_refused_on_a_stream_too_before_any_pass():
    calls = []
    for streaming in (False, True):
        session = stimulus_session(STIMULI, ['neural:IT'], streaming=streaming)
        session._settings = {'require_variance': True}       # as the legacy facade sets it
        with pytest.raises(ExecutionNotFeasibleError, match='trial-to-trial variance'):
            _counting(calls).participate(session)
    assert calls == []


@pytest.mark.parametrize('outputs, task, settings, match', [
    (['behavior:choice'], None, {}, 'needs a task'),
    (['neural:IT'], TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING),
     {'time_bins': [(0, 50), (50, 100)]}, 'one time bin'),
    (['behavior:probabilities'], TaskContext(task_type='probabilities', fitting_stimuli=FITTING), {},
     r'need TaskContext\(response=...\)'),
])
def test_a_task_session_that_cannot_run_is_refused_by_the_plan_before_any_call(outputs, task, settings, match):
    calls = []
    with pytest.raises(ExecutionNotFeasibleError, match=match):
        _counting(calls).participate(stimulus_session(STIMULI, outputs, task, **settings))
    assert calls == []


def _reply_model(calls, memory=None):
    def reply(prompt):
        calls.append(('reply', prompt.stimulus_id))
        return 'cat'

    def extract(stimuli, layers, **kwargs):
        calls.append(('extract', tuple(layers)))
        return _features(stimuli, layers, **kwargs)
    return BrainScoreModel('chooses-once', extractor={'text': extract}, in_channels={'text'},
                           behavioral_readout_layer='late', reply=reply, memory=memory,
                           behavior_map={
                               'behavior:rating': 'generation', 'behavior:probabilities': 'readout'})


@pytest.mark.parametrize('delivery', ['table', 'per trial', 'stream'])
def test_every_selection_is_made_once_per_session(delivery, monkeypatch):
    """The answering part and, within generation, the answer or the reply part: once each.

    Before the plan the answering part was chosen once in the driver, once per format
    of the Choice in the set-up (three), once in the fit and once per answered batch
    (6 for a table, 5 + n for n trials one at a time or streamed: 8 here), and the
    answer-or-reply test ran once per batch (1, or n).
    """
    from brainscore._model.behavioral import BehavioralReadout
    chosen, original = [], BehavioralReadout._choose_path
    monkeypatch.setattr(BehavioralReadout, '_choose_path',
                        lambda self, *a, **k: chosen.append(1) or original(self, *a, **k))
    tested, by_answer = [], BehavioralReadout.by_answer
    monkeypatch.setattr(BehavioralReadout, 'by_answer',
                        lambda self, *a, **k: tested.append(1) or by_answer(self, *a, **k))
    calls = []
    model = _reply_model(calls, memory='trial_history' if delivery == 'per trial' else None)
    task = TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING)
    session = stimulus_session(STIMULI, ['behavior:choice', 'behavior:probabilities'], task,
                               streaming=delivery == 'stream')
    model.participate(session)
    assert session.collect('behavior:choice').sizes['presentation'] == len(STIMULI)
    assert [c for c in calls if c[0] == 'reply'] == [('reply', s) for s in STIMULI['stimulus_id']]
    assert (len(chosen), len(tested)) == (1, 1)


@pytest.mark.parametrize('task, outputs, match', [
    (TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING,
                 present=('text:no_such_column',)), ['behavior:choice', 'behavior:probabilities'], 'no_such_column'),
    ('audio region', ['behavior:choice', 'neural:A1'], "reads 'audio' input, but the readout presents 'text'"),
])
def test_a_known_table_of_a_stream_is_checked_before_any_set_up(task, outputs, match):
    """Core keeps the table of a streamed delivery, so its prompts and regions are checked first too."""
    from brainscore.selection import LayerSelector
    calls = []
    if task == 'audio region':
        def extract(stimuli, layers, **kwargs):
            calls.append(('extract', tuple(layers)))
            return _features(stimuli, layers, **kwargs)
        model = BrainScoreModel('two-inputs', extractor={'text': extract, 'audio': extract},
                                region_layer_map={'A1': LayerSelector('late', modality='audio')},
                                behavioral_readout_layer='late', behavior_map={'behavior:choice': ('readout', 'argmax')})
        task = TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING)
    else:
        model = _reply_model(calls)
    with pytest.raises((ExecutionNotFeasibleError, ValueError), match=match):
        model.participate(stimulus_session(STIMULI, outputs, task, streaming=True))
    assert calls == []



def test_trial_history_without_a_part_that_sees_it_is_refused_before_the_readout_fit():
    calls = []

    def answer(stimulus_row, instruction, label_set):
        calls.append(('answer',))
        return label_set[0]

    def extract(stimuli, layers, **kwargs):
        calls.append(('extract', tuple(layers)))
        return _features(stimuli, layers, **kwargs)
    model = BrainScoreModel('answers', extractor={'text': extract}, in_channels={'text'},
                            behavioral_readout_layer='late', answer=answer, memory='trial_history',
                            behavior_map={
                                'behavior:probabilities': 'readout'})
    task = TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING)
    with pytest.raises(ExecutionNotFeasibleError, match="memory='trial_history' needs reply="):
        model.participate(stimulus_session(STIMULI, ['behavior:choice', 'behavior:probabilities'], task))
    assert calls == []          # before the plan: the readout was fitted first


def test_a_region_the_readout_cannot_record_is_refused_before_the_readout_fit():
    from brainscore.selection import LayerSelector
    calls = []

    def extract(stimuli, layers, **kwargs):
        calls.append(('extract', tuple(layers)))
        return _features(stimuli, layers, **kwargs)
    model = BrainScoreModel('two-inputs', extractor={'text': extract, 'audio': extract},
                            region_layer_map={'A1': LayerSelector('late', modality='audio')},
                            behavioral_readout_layer='late',
                            behavior_map={'behavior:choice': ('readout', 'argmax')})
    task = TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING)
    with pytest.raises(ExecutionNotFeasibleError, match="reads 'audio' input, but the readout presents 'text'"):
        model.participate(stimulus_session(STIMULI, ['behavior:choice', 'neural:A1'], task))
    assert calls == []          # before the plan: the readout was fitted first


def test_a_bad_prompt_layout_is_refused_before_the_readout_fit():
    calls = []
    model = _reply_model(calls)
    task = TaskContext(instruction='Which?', response=Choice(['cat', 'dog']), fitting_stimuli=FITTING,
                       present=('text:no_such_column',))
    with pytest.raises(ValueError, match='no_such_column'):
        model.participate(stimulus_session(STIMULI, ['behavior:choice', 'behavior:probabilities'], task))
    assert calls == []


# ── Which part answers each task form: a frozen table, and the plan as its one source ──
#
# A generator crosses part sets (with and without the ``behavior_map`` lines that the
# guides name, with and without ``memory='trial_history'``) with task forms and the
# outputs a session requests. Each cell is one session through ``participate`` with
# stand-in parts (no weights): the part that answers, the probability part, whether
# the answer part (not the reply part) answers, the method and conversion of each
# answer record, the parts the provenance names and the ``path`` of a recording; or
# the refusal class and its full text. ``fixtures/answering_parts.json`` holds one
# line per cell, written at unified ``500279cb``. To write it again, run this file with
# ``BRAINSCORE_WRITE_ANSWERING_PARTS=1`` and review the diff.
#
# The guard test runs every cell that runs again as a stream (the trial-history rows
# answer one trial at a time), a second session that recalls the first task with other
# outputs, and the three routes of the legacy facade (``label``, ``probabilities``,
# ``reading_times``): in each session the answering part is chosen one time, and the
# answering code finds the plan's decision each time it reads it.

TABLE = Path(__file__).parent / 'fixtures' / 'answering_parts.json'
CHOICE, PROBABILITIES, RT = 'behavior:choice', 'behavior:probabilities', 'behavior:rt'
LOGP, RATING, TEXT, REGION = 'behavior:log_probabilities', 'behavior:rating', 'behavior:text', 'neural:IT'

ANSWERED = StimulusSet({'stimulus_id': ['a', 'b'], 'sentence': ['real x', 'fake y']})
ANSWERED.identifier = 'answering-parts'
PER_ROW = StimulusSet({'stimulus_id': ['a', 'b'], 'sentence': ['real x', 'fake y'],
                       'options': [('cat', 'dog'), ('dog', 'cat')]})
PER_ROW.identifier = 'answering-parts-per-row'
RATED = StimulusSet({'stimulus_id': ['r0', 'r1', 'r2'], 'sentence': ['real 0', 'fake 1', 'real 2'],
                     'label': [5.0, 1.0, 4.0]})
RATED.identifier = 'answering-parts-rated'
PASSAGE = StimulusSet({'stimulus_id': ['p'], 'sentence': ['real x'], 'parts': [('real', 'x')]})
PASSAGE.identifier = 'answering-parts-passage'


def _answer(stimulus_row, instruction, label_set):
    return label_set[0]


def _reply(prompt):
    response = prompt.response
    if isinstance(response, Scale):
        return str(response.low)
    return 'written' if isinstance(response, Text) else response.labels[0]


def _likelihood(prompt, candidates):
    return {candidate: -1.0 - i for i, candidate in enumerate(candidates)}


def _segment(prompt):
    return [None] + [-1.0] * (len(prompt.response.segments) - 1), {
        'layout': 'segment', 'context': 'prefix', 'aggregation': 'sum', 'units': 'nats',
        'tokenization': {'join': ' ', 'special_tokens': 'none', 'template': 'none', 'truncation': 8}}


class _Extractor:
    """The readout features of ``_features``, and a recording during a part's call (``record``)."""

    def __call__(self, stimuli, layers, **kwargs):
        return _features(stimuli, layers, **kwargs)

    @contextmanager
    def record(self, layers, stimuli=None):
        class Take:
            @staticmethod
            def take(_row):
                return {layer: NeuroidAssembly([[1.0, 2.0]], dims=['presentation', 'neuroid'], coords={
                    'stimulus_id': ('presentation', ['?']), 'neuroid_id': ('neuroid', ['n0', 'n1']),
                    'neuroid_num': ('neuroid', [0, 1]), 'layer': ('neuroid', [layer] * 2)})
                        for layer in layers}
        yield Take()


_PARTS = {'answer': {'answer': _answer}, 'reply': {'reply': _reply},
          'likelihood': {'likelihood': _likelihood}, 'readout': {'behavioral_readout_layer': 'late'},
          'segment': {'likelihood': {'continuation': _likelihood, 'segment': _segment}}}

# Part sets and their behavior_map lines (the lines that the guides name, or none).
ROWS = [
    ('answer', ('answer',), {}),
    ('reply', ('reply',), {}),
    ('likelihood', ('likelihood',), {}),
    ('likelihood stated', ('likelihood',), {CHOICE: ('likelihood', 'softmax_argmax'),
                                            PROBABILITIES: ('likelihood', 'softmax')}),
    ('readout', ('readout',), {}),
    ('readout stated', ('readout',), {CHOICE: ('readout', 'argmax')}),
    ('answer+reply', ('answer', 'reply'), {}),
    ('reply+likelihood', ('reply', 'likelihood'), {}),
    ('reply+likelihood stated', ('reply', 'likelihood'), {PROBABILITIES: ('likelihood', 'softmax')}),
    ('answer+reply+likelihood stated', ('answer', 'reply', 'likelihood'),
     {PROBABILITIES: ('likelihood', 'softmax')}),
    ('reply+readout', ('reply', 'readout'), {RATING: 'generation'}),
    ('reply+readout stated', ('reply', 'readout'), {RATING: 'generation', CHOICE: ('readout', 'argmax')}),
    ('likelihood+readout', ('likelihood', 'readout'), {}),
    ('likelihood+readout stated', ('likelihood', 'readout'), {CHOICE: ('likelihood', 'softmax_argmax')}),
    ('answer similarity', ('answer',), {CHOICE: 'similarity'}),
    ('answer classifier', ('answer',), {CHOICE: 'classifier'}),
    ('segment likelihood', ('segment',), {}),
]
MEMORIES = {'': None, ' history': 'trial_history'}

# Task forms and, for each, the outputs a session requests (only formats the response names).
FORMS = {
    'Choice': (dict(instruction='Which?', response=Choice(['cat', 'dog'])),
               [[CHOICE], [PROBABILITIES], [LOGP], ['behavior'], [CHOICE, PROBABILITIES], [CHOICE, REGION]]),
    'Choice verbatim': (dict(response=Choice(['cat', 'dog'], verbatim=True)),
                        [[CHOICE], [LOGP], [CHOICE, LOGP, PROBABILITIES], [CHOICE, REGION]]),
    'Choice present': (dict(instruction='Which?', response=Choice(['cat', 'dog']), present=('text:sentence',)),
                       [[CHOICE], [CHOICE, PROBABILITIES]]),
    'Choice per row': (dict(instruction='Which?', response=Choice('options')),
                       [[CHOICE], [PROBABILITIES], [CHOICE, PROBABILITIES]]),
    'Choice rt': (dict(instruction='Which?', response=Choice(['cat', 'dog'], reaction_time='surprisal')),
                  [[RT], [CHOICE, RT]]),
    'Scale': (dict(instruction='How real?', response=Scale(1, 5, 1)), [[RATING], ['behavior'], [RATING, REGION]]),
    'Text': (dict(instruction='Say it.', response=Text()), [[TEXT], ['behavior'], [TEXT, REGION]]),
    'Segments': (dict(response=Segments('parts')), [[LOGP], [LOGP, REGION]]),
    'no response': (dict(task_type='odd_one_out'), [['behavior'], [REGION]]),
}
# A task with no response is refused before a part is chosen: a few part sets show it.
ONLY = {'no response': {'answer', 'reply', 'readout stated', 'segment likelihood'}}


def _model(row, memory):
    name, kinds, statement = row
    arguments = {key: value for kind in kinds for key, value in _PARTS[kind].items()}
    return BrainScoreModel(name.replace(' ', '-'), extractor={'text': _Extractor()}, in_channels={'text'},
                           region_layer_map={'IT': 'late'}, memory=memory,
                           behavior_map=statement, **arguments)


def _task(form):
    settings = dict(FORMS[form][0])
    if form not in ('Segments', 'Choice verbatim'):
        settings['fitting_stimuli'] = RATED if form == 'Scale' else FITTING
    return TaskContext(**settings)


def cells():
    """Every cell: ``(key, row, memory, form, outputs)``."""
    for row in ROWS:
        for suffix, memory in MEMORIES.items():
            for form, (_, requests) in FORMS.items():
                if row[0] not in ONLY.get(form, {row[0]}):
                    continue
                for outputs in requests:
                    yield f'{row[0]}{suffix} | {form} | {"+".join(outputs)}', row, memory, form, outputs


def _plan_fields(plan):
    """The plan's decision: the part that answers, the probability part, answer or reply."""
    return {'part': plan.pick[0], 'probability': plan.pick[1], 'by_answer': plan.by_answer}


def run(model, form, outputs, streaming=False, task=None):
    """One session; the cell it gives."""
    from brainscore._model import plan as plan_module
    from brainscore.model_helpers import provenance
    plans, entries = [], []
    original_plan, original_entry = plan_module.plan_session, provenance.session_entry
    plan_module.plan_session = lambda *a, **k: plans.append(original_plan(*a, **k)) or plans[-1]
    provenance.session_entry = lambda *a, **k: entries.append(original_entry(*a, **k)) or entries[-1]
    try:
        stimuli = {'Segments': PASSAGE, 'Choice per row': PER_ROW}.get(form, ANSWERED)
        session = stimulus_session(stimuli, outputs, task or _task(form), streaming=streaming)
        model.participate(session)
    except Exception as error:      # every refusal is a cell
        return {'refused': type(error).__name__, 'text': str(error)}
    finally:
        plan_module.plan_session, provenance.session_entry = original_plan, original_entry
    cell = _plan_fields(plans[0])
    cell['records'] = {}
    for channel in outputs:
        answer = session.collect(channel)
        if channel == REGION:
            cell['records'][channel] = answer.attrs['recording']['path']
        else:
            record = answer.attrs['response']
            cell['records'][channel] = [record['method'], record.get('conversion')]
    cell['provenance'] = sorted(f"{item['part']}:{','.join(item['serves'])}" for item in entries[0]['parts'])
    return cell


def _write(table):
    lines = [f'  {json.dumps(key)}: {json.dumps(value, sort_keys=True)}' for key, value in table.items()]
    TABLE.parent.mkdir(exist_ok=True)
    TABLE.write_text('{\n' + ',\n'.join(lines) + '\n}\n', encoding='utf-8')


def _kept(found):
    """The cells that say something: no refusal of an output the model does not declare (core's
    check, before any choice), and no trial-history cell equal to the cell without the trait."""
    def declared(cell):
        return cell.get('text', '').startswith('Session refused (')
    return {key: cell for key, cell in found.items() if not declared(cell) and not (
        ' history | ' in key and cell == found.get(key.replace(' history | ', ' | ', 1)))}


@pytest.fixture(scope='module')
def table():
    """The cell of each session, generated now."""
    found = _kept({key: run(_model(row, memory), form, outputs)
                   for key, row, memory, form, outputs in cells()})
    if os.environ.get('BRAINSCORE_WRITE_ANSWERING_PARTS'):
        _write(found)
    return found


def test_each_cell_gives_the_frozen_part_records_and_refusals(table):
    frozen = json.loads(TABLE.read_text(encoding='utf-8'))
    assert sorted(table) == sorted(frozen)
    changed = [key for key in frozen if table[key] != frozen[key]]
    assert not changed, '\n'.join(f'{key}\n  frozen {frozen[key]}\n  now    {table[key]}' for key in changed[:5])


@pytest.fixture
def guard(monkeypatch):
    """Counts each choice of the answering part and each read of the plan that misses it."""
    from brainscore._model.behavioral import BehavioralReadout
    from brainscore._model.plan import SessionPlan
    seen = {'chosen': 0, 'missed': 0, 'read': 0}
    choose, pick_for = BehavioralReadout._choose_path, SessionPlan.pick_for

    def counted_choose(self, *args, **kwargs):
        seen['chosen'] += 1
        return choose(self, *args, **kwargs)

    def counted_pick_for(self, *args, **kwargs):
        pick = pick_for(self, *args, **kwargs)
        seen['read'] += 1
        seen['missed'] += pick is None
        return pick
    monkeypatch.setattr(BehavioralReadout, '_choose_path', counted_choose)
    monkeypatch.setattr(SessionPlan, 'pick_for', counted_pick_for)
    return seen


def _guarded(guard, *sessions):
    """Run each ``(model, form, outputs, streaming, task)``; return ``(chosen, missed)`` of each that ran."""
    counts = []
    for model, form, outputs, streaming, task in sessions:
        guard.update(chosen=0, missed=0, read=0)
        cell = run(model, form, outputs, streaming, task)
        if 'refused' not in cell:
            assert guard['read'], 'the answering code read no plan'
            counts.append((guard['chosen'], guard['missed']))
    return counts


def test_each_session_that_runs_chooses_once_and_reads_the_plan_each_time(table, guard):
    failed = []
    for key, row, memory, form, outputs in cells():
        if 'refused' in table.get(key, table.get(key.replace(' history | ', ' | ', 1), {'refused': 1})):
            continue
        model = _model(row, memory)
        for streaming in (False, True):
            for chosen, missed in _guarded(guard, (model, form, outputs, streaming, None)):
                if chosen != 1 or missed:
                    failed.append(f'{key} (stream {streaming}): chosen {chosen} times, missed {missed}')
    assert not failed, '\n'.join(failed)


@pytest.mark.parametrize('row', ['readout stated', 'reply+readout', 'likelihood+readout stated'])
def test_a_recalled_task_with_other_outputs_reads_the_plan(guard, row):
    model = _model(next(r for r in ROWS if r[0] == row), None)
    task = _task('Choice')
    counts = _guarded(guard, *[(model, 'Choice', outputs, False, task)
                               for outputs in ([CHOICE], [PROBABILITIES], [CHOICE], [CHOICE, REGION])])
    assert counts and all(count == (1, 0) for count in counts), counts


def test_the_facade_routes_read_the_plan(guard):
    from brainscore_core.legacy_facade import LegacyBenchmarkFacade
    counts = []
    for row, route in (('answer+reply', 'label'), ('readout stated', 'probabilities'),
                       ('segment likelihood', 'reading_times')):
        facade = LegacyBenchmarkFacade(_model(next(r for r in ROWS if r[0] == row), None))
        if route == 'label':
            facade.start_task('label', ['cat', 'dog'])
        elif route == 'probabilities':
            facade.start_task('probabilities', FITTING)
        else:
            facade.start_behavioral_task('reading_times')
        for _ in range(2):          # the one task object is sent with each measurement
            guard.update(chosen=0, missed=0, read=0)
            if route == 'reading_times':
                facade.digest_text(['real', 'x'])
            else:
                facade.look_at(ANSWERED)
            counts.append((route, guard['chosen'], guard['missed'], bool(guard['read'])))
    assert all(count[1:] == (1, 0, True) for count in counts), counts


@pytest.mark.parametrize('row, form, outputs', [('reply+readout', 'Choice', [CHOICE, REGION]),
                                                ('readout stated', 'Choice', [CHOICE, PROBABILITIES])])
def test_a_subject_wrapped_for_provenance_reads_the_plan(guard, row, form, outputs):
    from brainscore.model_helpers.provenance import ProvenanceSubject
    model = _model(next(r for r in ROWS if r[0] == row), None)
    assert _guarded(guard, (ProvenanceSubject(model, {'source': 'wrapped'}), form, outputs, False, None)) == [(1, 0)]

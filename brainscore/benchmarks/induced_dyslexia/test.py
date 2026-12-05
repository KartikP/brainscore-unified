"""Unit tests for the induced-dyslexia perturbation benchmark.

No ROAR data or real models needed. Every subject here is a contract subject:
it implements only ``participate(session)``, ``reset()`` and its declarations,
with no ``process`` and no private attributes. Tests the benchmark's own logic
(localize, ablate, measure, reset), the specific-deficit computation, the
dyslexic flag, the composite per-layer localization, and pre-flight N/A.
"""
import numpy as np
import pytest

from brainscore_core import Subject
from brainscore_core.compatibility import CompatibilityError, check_compatibility
from brainscore_core.metrics import Score
from brainscore import RandomSelection
from brainscore_core.events import PerturbationApplied, Selection
from brainscore_core.streaming import StreamEvent
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore.benchmarks.induced_dyslexia.benchmark import InducedDyslexia


# -- stubs ------------------------------------------------------------------

class _Subject(Subject):
    """A participate-only subject. It answers lesion sessions with a record and
    undoes one lesion per handle, answers neural sessions with a canned
    assembly, and reports the newest active lesion so the fake reader can react."""
    identifier = 'participate-only-stub'
    in_channels = {'text', 'lesion'}
    out_channels = {'behavior:choice', 'neural:VWFA', 'perturbation'}
    traits = {'choice:any_labels', 'choice:imagenet_labels'}

    def __init__(self, recording=None, fail_on_lesion=None):
        self.recording = recording
        self.lesions = {}            # handle -> lesion kind, in the order applied
        self.sessions = 0
        self.applies = 0
        self.fail_on_lesion = fail_on_lesion
        self.fail_undo = set()

    @property
    def active(self):
        return list(self.lesions.values())[-1] if self.lesions else 'none'

    def participate(self, session):
        self.sessions += 1
        requested = set(session.outputs)
        if requested == {'perturbation'}:
            change = session.next_input().payload
            if change.kind == 'reset':
                if change.handle_id in self.fail_undo:
                    raise RuntimeError(f'undo of {change.handle_id} failed')
                del self.lesions[change.handle_id]
                session.respond(StreamEvent('perturbation', None, 0.0,
                                            {'handle_id': change.handle_id}))
                return
            self.applies += 1
            if self.applies == self.fail_on_lesion:
                raise RuntimeError('hook failed')
            handle = f'h{self.sessions}'
            self.lesions[handle] = change.target.metadata.get('selector', 'functional')
            session.respond(StreamEvent('perturbation', PerturbationApplied(
                handle_id=handle, target=change.target,
                perturbation=change.perturbation), 0.0, {}))
            return
        while session.next_input() is not None:
            pass
        session.respond(StreamEvent('neural:VWFA', self.recording, 0.0, {}))

    def reset(self):
        self.lesions.clear()


class _Reader:
    """Returns scripted reading accuracy by lesion kind on the subject."""
    def __init__(self, accs):
        self.accs = accs
        self.seen = []

    def __call__(self, subject):
        self.seen.append(subject.active)
        s = Score(0.0)
        s.attrs['raw'] = self.accs[subject.active]
        # A reading score carries the counts of its trial states and its policy.
        s.attrs.update(n_trials=4, n_valid=3, n_invalid=1, n_missing=0,
                       answer_policy='invalid: wrong, counted; missing: wrong, counted')
        return s


def _make(accs, monkeypatch, canned):
    cand = _Subject()
    reader = _Reader(accs)
    bench = InducedDyslexia(identifier='Yeatman2021-induced_dyslexia_answer-text', n_units=3, channels=('text',),
                            reading_benchmark=reader, localizer_stimuli=None)
    monkeypatch.setattr(bench, '_localize', lambda c: canned)
    return bench, cand, reader


# -- orchestration + scoring ------------------------------------------------

class TestScoring:
    CANNED = [Selection(layer='L', indices=[0, 1, 2],
                        metadata={'selector': 'functional', 'n_recorded': 10})]

    TWO_LAYERS = [Selection(layer='L', indices=[0], metadata={'selector': 'functional',
                                                              'n_recorded': 10}),
                  Selection(layer='M', indices=[0], metadata={'selector': 'functional',
                                                              'n_recorded': 10})]

    @pytest.mark.parametrize('failed_call', [1, 2, 3])
    def test_reading_failure_removes_lesions(self, monkeypatch, failed_call):
        bench, cand, reader = _make(
            {'none': 0.95, 'functional': 0.55, 'random': 0.90},
            monkeypatch, self.CANNED)
        read = bench._reading_score
        def failing_read(subject):
            if len(reader.seen) + 1 == failed_call:
                raise RuntimeError('synthetic reading failure')
            return read(subject)
        monkeypatch.setattr(bench, '_reading_score', failing_read)
        with pytest.raises(RuntimeError, match='synthetic reading failure'):
            bench(cand)
        assert cand.lesions == {}

    @pytest.mark.parametrize('fail_on_lesion', [2, 4])   # second word-form / second control
    def test_partial_installation_failure_removes_prior_lesion(self, monkeypatch, fail_on_lesion):
        bench, _, _ = _make({'none': 0.95, 'functional': 0.55, 'random': 0.90},
                            monkeypatch, self.TWO_LAYERS)
        cand = _Subject(fail_on_lesion=fail_on_lesion)
        with pytest.raises(RuntimeError, match='hook failed'):
            bench(cand)
        assert cand.applies == fail_on_lesion
        assert cand.lesions == {}

    def test_failed_undo_still_undoes_the_other_lesions(self, monkeypatch):
        bench, cand, _ = _make({'none': 0.95, 'functional': 0.55, 'random': 0.90},
                               monkeypatch, self.TWO_LAYERS)
        # Lesions are sessions 1 and 2; the newest (h2) is undone first and fails.
        cand.fail_undo = {'h2'}
        with pytest.raises(RuntimeError, match='undo of h2 failed'):
            bench(cand)
        assert cand.lesions == {'h2': 'functional'}   # only the failed one remains

    def test_caller_changes_survive_the_run(self, monkeypatch):
        """Rule 8.3: only the benchmark's own lesions are undone, on success and on
        failure, and every condition is measured on the subject as given."""
        accs = {'caller': 0.80, 'functional': 0.55, 'random': 0.75}
        bench, cand, reader = _make(accs, monkeypatch, self.CANNED)
        cand.lesions['caller-handle'] = 'caller'
        score = bench(cand)
        assert cand.lesions == {'caller-handle': 'caller'}
        assert reader.seen == ['caller', 'functional', 'random']
        assert score.attrs['baseline_accuracy'] == 0.80

        def failing_read(subject):
            if subject.active == 'functional':
                raise RuntimeError('synthetic reading failure')
            return reader(subject)
        monkeypatch.setattr(bench, '_reading_score', failing_read)
        with pytest.raises(RuntimeError, match='synthetic reading failure'):
            bench(cand)
        assert cand.lesions == {'caller-handle': 'caller'}

    def test_selective_dyslexia_flagged(self, monkeypatch):
        # word-form lesion tanks reading (0.55); random lesion barely dents (0.90)
        bench, cand, reader = _make(
            {'none': 0.95, 'functional': 0.55, 'random': 0.90},
            monkeypatch, self.CANNED)
        score = bench(cand)
        assert score.attrs['baseline_accuracy'] == 0.95
        assert score.attrs['lesioned_accuracy'] == 0.55
        assert score.attrs['random_control_accuracy'] == 0.90
        assert abs(score.attrs['specific_deficit'] - 0.35) < 1e-9
        assert score.attrs['dyslexic'] is True
        assert float(score) == 0.55
        # The counts of the three readings: sums, and each condition apart.
        assert (score.attrs['n_trials'], score.attrs['n_invalid'], score.attrs['n_missing']) == (12, 3, 0)
        assert set(score.attrs['counts_by_condition']) == {'intact', 'lesion', 'random_control'}
        assert score.attrs['counts_by_condition']['lesion'] == {
            'n_trials': 4, 'n_valid': 3, 'n_invalid': 1, 'n_missing': 0}
        assert score.attrs['answer_policy'] == 'invalid: wrong, counted; missing: wrong, counted'
        # intact, then lesioned, then random control; no lesion left afterwards
        assert reader.seen == ['none', 'functional', 'random']
        assert cand.lesions == {}

    def test_not_dyslexic_when_above_threshold(self, monkeypatch):
        bench, cand, _ = _make(
            {'none': 0.95, 'functional': 0.72, 'random': 0.90},  # 0.72 > 0.65
            monkeypatch, self.CANNED)
        assert bench(cand).attrs['dyslexic'] is False

    def test_not_dyslexic_when_nonspecific(self, monkeypatch):
        # random ablation hurts just as much → not word-form-specific
        bench, cand, _ = _make(
            {'none': 0.95, 'functional': 0.55, 'random': 0.50},
            monkeypatch, self.CANNED)
        score = bench(cand)
        assert score.attrs['specific_deficit'] < 0      # random worse than lesion
        assert score.attrs['dyslexic'] is False

    def test_random_control_matches_lesion_size(self):
        # the matched random control draws the same #units at the same layer
        rs = RandomSelection(layer='L', n_units=3, n_total=10, seed=0).resolve(None)
        assert len(rs.indices) == 3 and all(0 <= i < 10 for i in rs.indices)


# -- pre-flight -------------------------------------------------------------

class TestPreflight:
    def _bench(self):
        return InducedDyslexia(identifier='Yeatman2021-induced_dyslexia_answer-text', channels=('text',), reading_benchmark=_Reader({}),
                               localizer_stimuli=None)

    def test_declares_what_it_sends_and_needs(self):
        bench = self._bench()
        assert bench.required_input_channels == {'text', 'instruction', 'lesion'}
        assert bench.trial_memory == 'none'
        assert bench.requested_output_channels == {'behavior:choice', 'neural:VWFA', 'perturbation'}

    def test_compatible_subject_matches(self):
        match = check_compatibility(_Subject(), self._bench())
        assert match.consumed_inputs == {'text', 'lesion'}

    def test_a_subject_without_the_words_is_na(self):
        # The lesion input is not the stimulus: a subject that cannot take the word
        # pictures never sees the words, so the pair is N/A.
        bench = InducedDyslexia(identifier='Yeatman2021-induced_dyslexia_answer-image',
                                channels=('vision:image',), reading_benchmark=_Reader({}),
                                localizer_stimuli=None)
        with pytest.raises(CompatibilityError, match='vision:image'):
            check_compatibility(_Subject(), bench)

    def test_a_subject_that_answers_only_imagenet_labels_is_na_before_compute(self):
        # The reading labels are the benchmark's own choice (rule 5.10, ADR-0088 decision 5).
        subject = _Subject()
        subject.traits = {'choice:imagenet_labels'}
        with pytest.raises(CompatibilityError, match='choice:any_labels'):
            check_compatibility(subject, self._bench())
        assert subject.sessions == 0

    @pytest.mark.parametrize('missing', ['perturbation', 'neural:VWFA'])
    def test_subject_without_output_is_na_before_compute(self, missing):
        subject = _Subject()
        subject.out_channels = _Subject.out_channels - {missing}
        with pytest.raises(CompatibilityError, match=missing):
            check_compatibility(subject, self._bench())
        assert subject.sessions == 0

    @pytest.mark.parametrize('in_channels', [{'text', 'stimulation'}, {'text'}])
    def test_subject_without_lesion_input_is_na_in_pre_flight(self, in_channels):
        # Declares every requested output, but not the lesion input: its lesion
        # record is answered only from the intervention inputs it takes (pre-flight
        # rule 4), and the benchmark sends none of them, so the pair is N/A.
        subject = _Subject()
        subject.in_channels = in_channels
        with pytest.raises(CompatibilityError, match="'perturbation'"):
            check_compatibility(subject, self._bench())
        assert subject.sessions == 0

    @pytest.mark.parametrize('listed', [{'text'}, {'text', 'lesion'}])
    def test_a_subject_that_lists_its_lesion_record_from_text_is_refused_before_compute(self, listed):
        # The record answers the lesion in every case: a stated map that gives it from
        # another input is a malformed declaration, refused by pre-flight in score().
        import brainscore

        class _ListsText(_Subject):
            output_inputs = property(lambda self: {'perturbation': frozenset(listed)})
        subject = _ListsText()
        with pytest.raises(ValueError, match="lists 'perturbation' in output_inputs from"):
            check_compatibility(subject, self._bench())
        with pytest.raises(ValueError, match='list only intervention inputs'):
            brainscore.score(subject, self._bench(), check_mem=False)
        assert subject.sessions == 0 and subject.applies == 0

    def test_an_addressed_lesion_declaration_is_refused_by_pre_flight(self):
        # The lesion channel has no address: the target is in the StateChange.
        subject = _Subject()
        subject.in_channels = {'text', 'lesion:other'}
        with pytest.raises(ValueError, match='not addressable'):
            check_compatibility(subject, self._bench())
        assert subject.sessions == 0


# -- composite per-layer localization ---------------------------------------

class TestCompositeLocalize:
    def _assembly(self, with_layer=True):
        # 4 presentations (2 real, 2 pseudo); 4 neuroids across 2 layers.
        # neuroid 0 (L1) and neuroid 2 (L2) are strongly real-selective; the
        # other two have no mean separation. Non-zero within-group variance so
        # Cohen's d is well-defined (a zero-variance unit yields d=0 by the
        # pooled-std guard). Presentations arrive in a different order from the
        # stimulus set, so labels must be joined by stimulus_id.
        data = np.array([
            [0.0, 1.0, 0.0, 1.0],   # s2 pseudo
            [5.0, 1.0, 5.0, 1.0],   # s0 real
            [1.0, 2.0, 1.0, 2.0],   # s3 pseudo
            [6.0, 2.0, 6.0, 2.0],   # s1 real
        ])
        return NeuroidAssembly(
            data, dims=['presentation', 'neuroid'],
            coords={'stimulus_id': ('presentation', ['s2', 's0', 's3', 's1']),
                    'stimulus_index': ('presentation', [2, 0, 3, 1]),
                    'neuroid_id': ('neuroid', [0, 1, 2, 3]),
                    **({'layer': ('neuroid', ['L1', 'L1', 'L2', 'L2'])} if with_layer else
                       {'neuroid_num': ('neuroid', [0, 1, 2, 3])})})

    def _stimuli(self):
        stimuli = StimulusSet({'stimulus_id': ['s0', 's1', 's2', 's3'],
                               'sentence': ['cat', 'dog', 'gat', 'pob'],
                               'image_label': ['real', 'real', 'pseudo', 'pseudo']})
        stimuli.identifier = 'dyslexia-localizer-synthetic'
        return stimuli

    def test_picks_real_selective_per_layer(self):
        cand = _Subject(recording=self._assembly())
        bench = InducedDyslexia(identifier='Yeatman2021-induced_dyslexia_answer-text', localizer_region='VWFA', n_units=1, channels=('text',),
                                reading_benchmark=_Reader({}),
                                localizer_stimuli=self._stimuli())
        sels = bench._localize(cand)
        assert len(sels) == 2
        by_layer = {s.layer: s.indices for s in sels}
        # within-layer index 0 is the real-selective neuroid in both layers
        assert by_layer['L1'] == [0]
        assert by_layer['L2'] == [0]
        assert all(s.metadata['n_recorded'] == 2 for s in sels)

    def test_recording_without_layer_is_refused_before_any_lesion(self):
        cand = _Subject(recording=self._assembly(with_layer=False))
        bench = InducedDyslexia(identifier='Yeatman2021-induced_dyslexia_answer-text', n_units=1, channels=('text',), reading_benchmark=_Reader({}),
                                localizer_stimuli=self._stimuli())
        with pytest.raises(ValueError, match="no 'layer' coord"):
            bench._localize(cand)
        assert cand.applies == 0


# -- end to end: real ROAR reading test, participate-only subject -------------

class _ReaderSubject(Subject):
    """Reads ``real-N`` / ``pseudo-N`` strings through ten units in one layer.

    Units 0 and 1 carry word form; with both silenced the subject calls every
    string real. It speaks only through ``participate``: neural activity as one
    assembly with a ``layer`` coord, answers as one choice cell per trial,
    lesions as records.
    """
    identifier = 'participate-only-reader'
    in_channels = {'text', 'lesion'}
    out_channels = {'behavior:choice', 'neural:VWFA', 'perturbation'}
    traits = {'choice:any_labels', 'choice:imagenet_labels'}

    def __init__(self):
        self.silenced = {}
        self.applied = []

    @staticmethod
    def _units(word):
        kind, number = word.split('-')
        units = np.sin((np.arange(10) + 1) * (int(number) + 1))
        units[:2] += 5.0 * (kind == 'real')
        return units

    def participate(self, session):
        requested = set(session.outputs)
        if requested == {'perturbation'}:
            change = session.next_input().payload
            if change.kind == 'reset':
                del self.silenced[change.handle_id]
                session.respond(StreamEvent('perturbation', None, 0.0,
                                            {'handle_id': change.handle_id}))
                return
            handle = f'h{len(self.applied)}'
            self.applied.append(change.target)
            self.silenced[handle] = set(change.target.indices)
            session.respond(StreamEvent('perturbation', PerturbationApplied(
                handle, change.target, change.perturbation), 0.0, {}))
            return
        events = []
        while (event := session.next_input()) is not None:
            if event.channel == 'text':
                events.append(event)
        if requested == {'neural:VWFA'}:
            rows = np.stack([self._units(event.payload) for event in events])
            session.respond(StreamEvent('neural:VWFA', NeuroidAssembly(
                rows, dims=['presentation', 'neuroid'],
                coords={'stimulus_id': ('presentation', [e.meta['stimulus_id'] for e in events]),
                        'stimulus_index': ('presentation', list(range(len(events)))),
                        'layer': ('neuroid', ['L'] * 10),
                        'neuroid_id': ('neuroid', list(range(10)))}), 0.0, {}))
            return
        silenced = set().union(*self.silenced.values())
        for event in events:
            real = event.payload.startswith('real') or {0, 1} <= silenced
            session.respond(StreamEvent('behavior:choice', 'real' if real else 'pseudo',
                                        event.t_ms, {'stimulus_id': event.meta['stimulus_id']}))

    def reset(self):
        self.silenced.clear()


@pytest.fixture
def synthetic_roar(monkeypatch):
    from brainscore.benchmarks.roar_yeatman2021 import benchmark as roar
    ids = [f's{i}' for i in range(500)]
    labels = ['real'] * 250 + ['pseudo'] * 250
    words = [f'{label}-{i}' for i, label in enumerate(labels)]
    # As the data plugin gives it: the word as an image file and as a string.
    stimuli = StimulusSet({'stimulus_id': ids, 'image_file_name': [f'{sid}.png' for sid in ids],
                           'sentence': words, 'image_label': labels})
    stimuli.identifier = 'synthetic-roar-dyslexia'
    stimuli.stimulus_paths = {sid: sid for sid in ids}
    monkeypatch.setattr(roar, 'load_stimulus_set', lambda identifier: stimuli)
    monkeypatch.setattr(roar, 'load_dataset', lambda identifier: None)
    monkeypatch.setattr(roar, '_human_accuracy_on_stimuli', lambda *a, **k: 1.0)


def test_participate_only_subject_runs_the_benchmark(synthetic_roar):
    subject = _ReaderSubject()
    bench = InducedDyslexia(identifier='Yeatman2021-induced_dyslexia_answer-text', n_units=2, channels=('text',))
    check_compatibility(subject, bench)
    score = bench(subject)
    assert score.attrs['baseline_accuracy'] == 1.0
    assert score.attrs['lesioned_accuracy'] == 0.5        # calls every string real
    assert score.attrs['random_control_accuracy'] == 1.0  # seed 0 misses units 0 and 1
    assert score.attrs['dyslexic'] is True
    assert score.attrs['n_layers_ablated'] == 1
    assert not subject.silenced                           # left as found
    lesion, control = subject.applied
    assert (lesion.layer, lesion.indices) == ('L', [0, 1])
    assert lesion.metadata['unit_population'] == list(range(10))
    expected = RandomSelection(layer='L', n_units=2, n_total=10, seed=0,
                               population=list(range(10))).resolve(None)
    assert (control.layer, control.indices) == ('L', expected.indices)
    assert control.metadata['unit_population'] == list(range(10))


def test_a_registered_factory_passes_positional_arguments_to_the_class(monkeypatch):
    import brainscore
    from brainscore.benchmarks.induced_dyslexia import benchmark as module
    received = []
    monkeypatch.setattr(module, 'InducedDyslexia', lambda *a, **k: received.append((a, k)))
    brainscore.benchmark_registry['Yeatman2021-induced_dyslexia_answer-text']('VWFA', 10)
    assert received[0][0] == ('VWFA', 10)

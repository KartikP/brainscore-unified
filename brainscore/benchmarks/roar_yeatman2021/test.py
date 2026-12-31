"""Tests for the ROAR (Yeatman2021) lexical decision benchmark.

Protocol replicates Honarmand et al. (2026 ICLR): 400 train / 100 test,
accuracy metric, 65% dyslexia threshold.

ROAR is registered in two variants (ADR-0088), each for word images and word strings:
``Yeatman2021-lexical_decision_answer-*`` (the subject states the label) and
``Yeatman2021-lexical_decision_readout-*`` (the benchmark fits the readout on a region).
"""


import numpy as np
import pytest

from brainscore_core.compatibility import benchmark_required_input_channels
from brainscore.benchmarks.roar_yeatman2021.benchmark import Yeatman2021LexicalDecision
from brainscore_core import Subject
from brainscore_core.events import PerturbationApplied
from brainscore_core.streaming import StreamEvent
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
import xarray as xr

# -- shared stand-ins: a participate-only reader and synthetic ROAR words ----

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
            real = self._reads_real(event.payload, silenced)
            session.respond(StreamEvent('behavior:choice', 'real' if real else 'pseudo',
                                        event.t_ms, {'stimulus_id': event.meta['stimulus_id']}))

    @staticmethod
    def _reads_real(word, silenced):
        return word.startswith('real') or {0, 1} <= silenced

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


# The cases marked slow load CLIP and the ROAR benchmark data (run on demand). The first case
# uses synthetic words, so the offline run of this file has a test.
slow = pytest.mark.slow


def test_a_participate_only_subject_gets_a_score(synthetic_roar):
    subject = _ReaderSubject()
    score = Yeatman2021LexicalDecision(channels=('text',), identifier='Yeatman2021-lexical_decision_answer-text')(subject)
    assert float(score.attrs['raw']) == 1.0
    assert score.attrs['n_trials'] == 100


@slow
class TestRoarYeatman2021:
    @pytest.fixture(scope='class')
    def benchmark(self):
        import brainscore
        return brainscore.load_benchmark('Yeatman2021-lexical_decision_readout-image')

    def test_split_sizes(self, benchmark):
        assert len(benchmark._train_stimuli) == 400
        assert len(benchmark.stimulus_set) == 100
        train_counts = benchmark._train_stimuli['image_label'].value_counts().to_dict()
        test_counts = benchmark.stimulus_set['image_label'].value_counts().to_dict()
        assert train_counts['real'] == 200 and train_counts['pseudo'] == 200
        assert test_counts['real'] == 50 and test_counts['pseudo'] == 50

    def test_no_train_test_leakage(self, benchmark):
        train_ids = set(benchmark._train_stimuli['stimulus_id'])
        test_ids = set(benchmark.stimulus_set['stimulus_id'])
        assert not (train_ids & test_ids), "train and test overlap"

    def test_human_accuracy_on_test(self, benchmark):
        """Human accuracy on the 100-stim test set should be in the
        expected range (mean ~0.80 overall)."""
        acc = benchmark._human_accuracy
        assert 0.6 < acc < 0.95, f"unexpected human accuracy: {acc}"

    def test_dyslexia_threshold(self, benchmark):
        from brainscore.benchmarks.roar_yeatman2021.benchmark import DYSLEXIA_THRESHOLD
        assert DYSLEXIA_THRESHOLD == 0.65

    def test_score_clip(self, benchmark):
        """End-to-end: the benchmark fits its readout on CLIP's IT layer, measures
        test accuracy, check metric structure."""
        import brainscore
        import brainscore_vision  # noqa: F401  (registers CLIP)
        model = brainscore.load_model('clip-vit-b-32')
        score = benchmark(model)

        raw = float(score.attrs['raw'])
        ceiled = float(score)
        ceiling = float(score.attrs['ceiling'])

        # Accuracy is in [0, 1]
        assert 0.0 <= raw <= 1.0
        assert score.attrs['region'] == 'IT'
        # Human accuracy is ceiling
        assert 0.6 < ceiling < 0.95
        assert score.attrs['ceiling'].attrs == {'status': 'reference', 'reference': 'the mean accuracy of the '
                                                'participants on the same test stimuli'}
        # Ceiled score is raw / ceiling
        assert np.isclose(ceiled, raw / ceiling)
        # CLIP should do better than chance
        assert raw > 0.55, f"CLIP raw accuracy too low: {raw}"
        # Per-class accuracies are reported
        assert 'accuracy_real' in score.attrs
        assert 'accuracy_pseudo' in score.attrs
        # Dyslexia flag present
        assert isinstance(score.attrs['dyslexic'], bool)
        assert score.attrs['dyslexia_threshold'] == 0.65


@slow
class TestParameterizedChannels:
    """Direct construction with the `channels` parameter (toolbox path).

    Each variant projects the stimulus set so the session sends one input format
    picks unambiguously, and the train/test partition is shared across
    variants so cross-variant scientific comparisons remain valid.
    """

    def test_default_channel_is_the_image(self):
        from brainscore.benchmarks.roar_yeatman2021.benchmark import (
            Yeatman2021LexicalDecision,
        )
        bm = Yeatman2021LexicalDecision(identifier='Yeatman2021-lexical_decision_answer-image')
        assert benchmark_required_input_channels(bm) == {'vision:image', 'instruction'}

    def test_vision_variant_columns(self):
        from brainscore.benchmarks.roar_yeatman2021.benchmark import (
            Yeatman2021LexicalDecision,
        )
        bm = Yeatman2021LexicalDecision(channels=('vision:image',), identifier='Yeatman2021-lexical_decision_answer-image')
        assert benchmark_required_input_channels(bm) == {'vision:image', 'instruction'}
        assert 'image_file_name' in bm._train_stimuli.columns
        assert 'sentence' not in bm._train_stimuli.columns
        assert 'image_file_name' in bm.stimulus_set.columns
        assert 'sentence' not in bm.stimulus_set.columns

    def test_text_variant_columns(self):
        from brainscore.benchmarks.roar_yeatman2021.benchmark import (
            Yeatman2021LexicalDecision,
        )
        bm = Yeatman2021LexicalDecision(channels=('text',), identifier='Yeatman2021-lexical_decision_answer-text')
        assert benchmark_required_input_channels(bm) == {'text', 'instruction'}
        assert 'sentence' in bm._train_stimuli.columns
        assert 'image_file_name' not in bm._train_stimuli.columns
        assert 'sentence' in bm.stimulus_set.columns
        assert 'image_file_name' not in bm.stimulus_set.columns

    def test_invalid_channels_raise(self):
        from brainscore.benchmarks.roar_yeatman2021.benchmark import (
            Yeatman2021LexicalDecision,
        )
        with pytest.raises(ValueError, match="channels must be one of"):
            Yeatman2021LexicalDecision(channels=('audio',), identifier='Yeatman2021-test')

    def test_variants_share_split(self):
        """Train/test split is consistent across the variants — only
        the presentation differs, so cross-variant comparisons remain valid."""
        from brainscore.benchmarks.roar_yeatman2021.benchmark import (
            Yeatman2021LexicalDecision,
        )
        bm_vision = Yeatman2021LexicalDecision(channels=('vision:image',), identifier='Yeatman2021-lexical_decision_answer-image')
        bm_text = Yeatman2021LexicalDecision(channels=('text',), identifier='Yeatman2021-lexical_decision_answer-text')
        assert (sorted(bm_vision._train_stimuli['stimulus_id'].values)
                == sorted(bm_text._train_stimuli['stimulus_id'].values))
        assert (sorted(bm_vision.stimulus_set['stimulus_id'].values)
                == sorted(bm_text.stimulus_set['stimulus_id'].values))

    def test_variant_identifiers_distinct(self):
        import brainscore
        bm_vision = brainscore.load_benchmark('Yeatman2021-lexical_decision_answer-image')
        bm_text = brainscore.load_benchmark('Yeatman2021-lexical_decision_answer-text')
        assert bm_vision.identifier == 'Yeatman2021-lexical_decision_answer-image'
        assert bm_text.identifier == 'Yeatman2021-lexical_decision_answer-text'

    def test_variants_share_ceiling(self):
        """Both variants are scored against the same human accuracy on the
        same 100 test stimulus_ids, so the ceiling is identical."""
        from brainscore.benchmarks.roar_yeatman2021.benchmark import (
            Yeatman2021LexicalDecision,
        )
        bm_vision = Yeatman2021LexicalDecision(channels=('vision:image',), identifier='Yeatman2021-lexical_decision_answer-image')
        bm_text = Yeatman2021LexicalDecision(channels=('text',), identifier='Yeatman2021-lexical_decision_answer-text')
        assert np.isclose(bm_vision._human_accuracy, bm_text._human_accuracy)


def test_roar_task_carries_no_answer_path_and_splits_train_from_test(monkeypatch):
    """How a subject answers is its own property: the ROAR task names no path."""
    from brainscore.benchmarks.roar_yeatman2021 import benchmark as module
    from brainscore_core import Subject
    from brainscore_core.streaming import StreamEvent
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    ids = [f's{i}' for i in range(500)]
    labels = ['real'] * 250 + ['pseudo'] * 250
    stimuli = StimulusSet({'stimulus_id': ids, 'sentence': ids, 'image_label': labels})
    stimuli.identifier = 'synthetic-roar'
    stimuli.stimulus_paths = {sid: sid for sid in ids}
    human = xr.Dataset({
        'data': ('presentation', np.ones(500)),
        'correct': ('presentation', np.ones(500)),
        'stimulus_id': ('presentation', ids),
    })
    monkeypatch.setattr(module, 'load_stimulus_set', lambda identifier: stimuli)
    monkeypatch.setattr(module, 'load_dataset', lambda identifier: human)
    benchmark = module.Yeatman2021LexicalDecision(channels=('text',), identifier='Yeatman2021-lexical_decision_answer-text')
    assert benchmark.identifier == 'Yeatman2021-lexical_decision_answer-text'
    tasks = []
    truth = dict(zip(stimuli.stimulus_id, stimuli.image_label))

    class Reader(Subject):
        # A contract subject: participate() and declarations only.
        identifier = 'roar-participate-only'
        in_channels = {'text'}
        out_channels = {'behavior:choice'}

        def participate(self, session):
            tasks.append(session.task)
            while (event := session.next_input()) is not None:
                if event.channel != 'text':
                    continue
                # ROAR requests behavior:choice: one chosen label per trial.
                session.respond(StreamEvent('behavior:choice', truth[event.meta['stimulus_id']],
                                            event.t_ms, {'stimulus_id': event.meta['stimulus_id']}))

    result = benchmark(Reader())
    assert not hasattr(tasks[0], 'prefer_path')
    assert result.attrs['n_trials'] == len(benchmark.stimulus_set)
    assert float(result) == 1
    assert 'requested_behavioral_path' not in result.attrs
    assert not set(benchmark._train_stimuli.stimulus_id) & set(benchmark.stimulus_set.stimulus_id)

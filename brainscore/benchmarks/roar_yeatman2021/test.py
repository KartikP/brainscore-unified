"""Tests for the ROAR (Yeatman2021) lexical decision benchmark.

Protocol replicates Honarmand et al. (2026 ICLR): 400 train / 100 test,
accuracy metric, 65% dyslexia threshold.

ROAR is registered in two variants (ADR-0088), each for word images and word strings:
``Yeatman2021-lexical_decision_answer-*`` (the subject states the label) and
``Yeatman2021-lexical_decision_readout-*`` (the benchmark fits the readout on a region).
The old names are no longer registered.
"""


import numpy as np
import pytest

from brainscore_core.compatibility import benchmark_required_input_channels
from brainscore.benchmarks.roar_yeatman2021.benchmark import Yeatman2021LexicalDecision
from brainscore.benchmarks.induced_dyslexia.test import _ReaderSubject, synthetic_roar  # noqa: F401  (fixture)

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
        import brainscore_vision  # register CLIP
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


@slow
@pytest.mark.parametrize('retired', ['Yeatman2021-lexical_decision', 'Yeatman2021-lexical_decision-image',
                                     'Yeatman2021-lexical_decision-text'])
def test_the_retired_names_are_not_registered(retired):
    """The old names are gone; the variants remain."""
    import brainscore
    with pytest.raises(KeyError):
        brainscore.load_benchmark(retired)

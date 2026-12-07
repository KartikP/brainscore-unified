"""The induced dyslexia experiment gives the values the benchmark class gave."""
import pytest

from brainscore_core.compatibility import CompatibilityError
from brainscore.benchmarks.roar_yeatman2021.test import _ReaderSubject, synthetic_roar  # noqa: F401  (fixture)
from brainscore.experiments.induced_dyslexia import induced_dyslexia


class _GradedReader(_ReaderSubject):
    """Each silenced unit flips its own share of the words, so the three readings differ."""

    @staticmethod
    def _reads_real(word, silenced):
        kind, number = word.split('-')
        n = int(number)
        flips = ((n % 13 == 0) + (0 in silenced and n % 3 == 0) + (1 in silenced and n % 4 == 1)
                 + (bool(silenced - {0, 1}) and n % 5 == 2))
        return (kind == 'real') != bool(flips % 2)


# InducedDyslexia(n_units=2, control_seed=0, channels=('text',)) at 81cb4a68 on this subject:
# baseline_accuracy, lesioned_accuracy, random_control_accuracy.
CLASS_VALUES = {'intact': 0.93, 'lesion': 0.65, 'random_control': 0.73}


def test_the_experiment_gives_the_values_of_the_benchmark_class(synthetic_roar):
    subject = _GradedReader()
    trials = induced_dyslexia(subject, 'text', n_units=2, seed=0).run().trials()
    accuracy = (trials['choice'] == trials['image_label']).groupby(trials['condition']).mean()
    assert accuracy.to_dict() == CLASS_VALUES                    # equal floats, bit for bit
    lesion, control = subject.applied
    assert (lesion.layer, lesion.indices) == ('L', [0, 1])
    assert not subject.silenced                                  # every lesion undone


@pytest.mark.parametrize('change, refused', [
    (lambda s: setattr(s, 'in_channels', {'lesion'}), 'text'),
    (lambda s: setattr(s, 'in_channels', {'text'}), 'perturbation'),
    (lambda s: setattr(s, 'out_channels', {'behavior:choice', 'perturbation'}), 'neural:VWFA'),
    (lambda s: setattr(s, 'traits', {'choice:imagenet_labels'}), 'choice:any_labels'),
])
def test_a_subject_that_does_not_fit_is_refused_before_any_session(synthetic_roar, change, refused):
    subject = _GradedReader()
    change(subject)
    with pytest.raises(CompatibilityError, match=refused):
        induced_dyslexia(subject, 'text', n_units=2)
    assert subject.applied == []

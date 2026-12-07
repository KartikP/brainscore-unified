"""The induced dyslexia experiment gives the values the benchmark class gave."""
import numpy as np
import pytest

from brainscore_core.compatibility import CompatibilityError
from brainscore_core.streaming import StreamEvent
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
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


class _TwoLayerReader(_GradedReader):
    """Ten units in each of the layers L and M; a silenced unit records zero. Counts its sessions
    and the lesions undone through it; ``fail`` makes one step raise: ``'read'`` (a reading under a
    lesion), ``'install'`` (the second lesion of a condition), ``'undo'`` (the first undo)."""
    required_channels = set()

    def __init__(self, fail=None):
        super().__init__()
        self.fail, self.sessions, self.installed, self.undone = fail, 0, [], []

    def participate(self, session):
        self.sessions += 1
        requested = set(session.outputs)
        if requested == {'neural:VWFA'}:
            off = set().union(*self.silenced.values())
            events = [e for e in iter(session.next_input, None) if e.channel == 'text']
            rows = np.stack([np.concatenate([self._units(e.payload)] * 2) for e in events])
            rows[:, [u for u in off if u < 10]] = 0.
            session.respond(StreamEvent('neural:VWFA', NeuroidAssembly(rows, dims=['presentation', 'neuroid'], coords={
                'stimulus_id': ('presentation', [e.meta['stimulus_id'] for e in events]),
                'stimulus_index': ('presentation', list(range(len(events)))),
                'layer': ('neuroid', ['L'] * 10 + ['M'] * 10), 'neuroid_id': ('neuroid', list(range(20)))}), 0., {}))
            return
        if requested == {'behavior:choice'} and self.silenced and self.fail == 'read':
            raise RuntimeError('synthetic failure')
        before = dict(self.silenced)
        # Each failure happens once: the second change of a condition is an install, the third an undo.
        if requested == {'perturbation'} and len(self.silenced) == {'install': 1, 'undo': 2}.get(self.fail):
            self.fail = None
            raise RuntimeError('synthetic failure')
        super().participate(session)
        self.installed += [h for h in self.silenced if h not in before]
        self.undone += [h for h in before if h not in self.silenced]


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
    # Takes the lesion as an input of the run, but requires it on every reading session.
    (lambda s: setattr(s, 'required_channels', {'lesion'}), 'lesion'),
])
def test_a_subject_that_does_not_fit_is_refused_before_any_session(synthetic_roar, change, refused):
    subject = _TwoLayerReader()
    change(subject)
    with pytest.raises(CompatibilityError, match=refused):
        induced_dyslexia(subject, 'text', n_units=2)
    assert subject.sessions == 0


def test_an_output_folder_that_exists_is_refused_before_any_session(synthetic_roar, tmp_path):
    subject = _TwoLayerReader()
    with pytest.raises(FileExistsError):
        induced_dyslexia(subject, 'text', n_units=2, output_dir=tmp_path)
    assert subject.sessions == 0


def test_the_localizer_measures_the_subject_the_readings_measure(synthetic_roar):
    """The run resets the subject before each reading; the localizer sees the same reset subject,
    not a change the caller left on it."""
    subject = _TwoLayerReader()
    subject.silenced['caller'] = {0, 1}
    induced_dyslexia(subject, 'text', n_units=2).run()
    lesions = subject.applied[:2]
    assert [(s.layer, s.indices) for s in lesions] == [('L', [0, 1]), ('M', [0, 1])]


@pytest.mark.parametrize('fail', [None, 'read', 'install', 'undo'])
def test_every_lesion_of_each_layer_is_undone_on_every_path(synthetic_roar, fail):
    subject = _TwoLayerReader(fail)
    experiment = induced_dyslexia(subject, 'text', n_units=2)
    if fail is None:
        experiment.run()
        assert [s.layer for s in subject.applied] == ['L', 'M', 'L', 'M']   # one lesion per layer
    else:
        with pytest.raises(Exception, match='synthetic failure'):
            experiment.run()
    assert not subject.silenced
    # Each lesion the experiment installed is undone by the experiment itself (all but one whose undo failed).
    assert len(subject.undone) == len(subject.installed) - (fail == 'undo')

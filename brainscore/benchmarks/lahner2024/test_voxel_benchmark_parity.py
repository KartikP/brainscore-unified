"""The four visual-only variants on ``VoxelBenchmark`` (two clip forms, two frame forms) give
the values of the class ``Lahner2024BOLDMoments`` bit for bit, through ``score()`` and
``participate``, on the synthetic data of ``tests/lahner_synthetic.py``: clips, frames, a
response with and without a time bin, whole cortex and the reliability mask. A subject of
the other form is N/A before any compute."""
import numpy as np
import pytest

import brainscore
from brainscore.benchmarks.lahner2024 import VISUAL_ROI_CEILING
from brainscore.benchmarks.lahner2024.benchmark import Lahner2024BOLDMoments
from tests.lahner_synthetic import Recorder, install

# Each registered visual variant: the identifier of the class that gave its value before the
# split by input form (one name took both forms), and the class configuration.
VARIANTS = {'Lahner2024-fMRI-naturalistic': ('Lahner2024-fMRI-naturalistic', {}),
            'Lahner2024-fMRI-naturalistic-frames': ('Lahner2024-fMRI-naturalistic', {}),
            'Lahner2024-fMRI-naturalistic-visualROI': (
                'Lahner2024-fMRI-naturalistic-visualROI', dict(reliability_threshold=0.3, ceiling=VISUAL_ROI_CEILING)),
            'Lahner2024-fMRI-naturalistic-frames-visualROI': (
                'Lahner2024-fMRI-naturalistic-visualROI', dict(reliability_threshold=0.3, ceiling=VISUAL_ROI_CEILING))}
CLIPS = [name for name in VARIANTS if '-frames' not in name]
FRAMES = [name for name in VARIANTS if '-frames' in name]
# The route attributes of the class that the voxel benchmark states as ``input_adaptation`` and
# ``scored_inputs`` alone.
# ``runtime_sec`` is a clock. ``compatibility`` is the pre-flight record: the class took both forms (a
# partial match that drops one), a variant takes one form (a full match); checked on its own.
NOT_COMPARED = {'pipeline', 'note', 'sample_times_ms', 'n_frames_per_video', 'runtime_sec', 'compatibility',
                'benchmark_identifier'}          # the name: checked on its own


def _same(a, b) -> bool:
    try:
        return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)
    except (TypeError, ValueError):     # a text, a list of texts or a mapping
        return a == b


def _old(identifier, inputs, time_bins):
    """The value of the class, which shows a clip subject the clips and any other subject the frames."""
    old_identifier, configuration = VARIANTS[identifier]
    return brainscore.score(Recorder(inputs, time_bins=time_bins),
                            Lahner2024BOLDMoments(identifier=old_identifier, **configuration))


@pytest.mark.parametrize('identifier, inputs, time_bins', [
    *[(name, {'vision:video'}, None) for name in CLIPS],
    *[(name, {'vision:video'}, 1) for name in CLIPS],
    *[(name, {'vision:image'}, None) for name in FRAMES]])     # the class takes no frame response with a time bin
def test_the_voxel_benchmark_gives_the_values_of_the_class(monkeypatch, tmp_path, identifier, inputs, time_bins):
    install(monkeypatch, tmp_path)
    old = _old(identifier, inputs, time_bins)
    subject = Recorder(inputs, time_bins=time_bins)
    new = brainscore.score(subject, brainscore.load_benchmark(identifier))
    assert float(new) == float(old)
    differ = [key for key in set(old.attrs) - NOT_COMPARED if key not in new.attrs or not _same(new.attrs[key], old.attrs[key])]
    assert not differ, {key: (old.attrs[key], new.attrs.get(key)) for key in differ}
    assert new.attrs['benchmark_identifier'] == identifier
    (shown,) = inputs
    assert new.attrs['compatibility']['match'] == 'full' and new.attrs['compatibility']['dropped_inputs'] == []
    assert new.attrs['scored_inputs'] == [shown]
    assert [channels for channels, _, _, _ in subject.seen][-1] == [shown]       # the run shows one form


@pytest.mark.parametrize('identifier', VARIANTS)
def test_a_subject_of_both_forms_sees_the_form_of_the_name(monkeypatch, tmp_path, identifier):
    install(monkeypatch, tmp_path)
    shown = 'vision:image' if identifier in FRAMES else 'vision:video'
    old = _old(identifier, {shown}, None)
    subject = Recorder({'vision:image', 'vision:video'})
    new = brainscore.score(subject, brainscore.load_benchmark(identifier))
    assert float(new) == float(old)
    assert new.attrs['scored_inputs'] == [shown]
    assert {channel for channels, _, _, _ in subject.seen for channel in channels} == {shown}


@pytest.mark.parametrize('identifier', VARIANTS)
def test_a_subject_of_the_other_form_is_not_applicable_before_any_compute(monkeypatch, tmp_path, identifier):
    install(monkeypatch, tmp_path)
    subject = Recorder({'vision:video'} if identifier in FRAMES else {'vision:image'})
    score = brainscore.score(subject, brainscore.load_benchmark(identifier))
    assert score.attrs['status'] == 'N/A', score.attrs
    assert subject.seen == []                                                # no participate call


@pytest.mark.parametrize('identifier', VARIANTS)
def test_the_memory_plan_is_the_plan_of_the_class(monkeypatch, tmp_path, identifier):
    install(monkeypatch, tmp_path)
    old_identifier, configuration = VARIANTS[identifier]
    old = Lahner2024BOLDMoments(identifier=old_identifier, **configuration).execution_plan
    new = brainscore.load_benchmark(identifier).execution_plan
    for field in ('metric_observations', 'metric_category', 'runs_ceiling_metric'):
        assert getattr(new, field) == getattr(old, field), field
    # the class counts the frames for every subject; a clip form shows one row a clip
    clips = old.metric_observations
    assert new.n_extraction_presentations == (old.n_extraction_presentations if identifier in FRAMES else clips)


def test_the_score_states_the_fit_and_its_target(monkeypatch, tmp_path):
    install(monkeypatch, tmp_path)
    score = brainscore.score(Recorder({'vision:image'}), brainscore.load_benchmark('Lahner2024-fMRI-naturalistic-frames'))
    assert 'penalty fixed at 1' in score.attrs['fit'] and 'mean of the 10 participants' in score.attrs['fit']
    assert score.attrs['participants'] == ['participant-mean']
    assert score.attrs['input_adaptation']['kind'] == 'frames_from_clip'

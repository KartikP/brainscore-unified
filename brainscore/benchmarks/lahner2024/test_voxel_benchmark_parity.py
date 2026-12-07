"""The two visual-only variants on ``VoxelBenchmark`` give the values of the class
``Lahner2024BOLDMoments`` bit for bit, through ``score()`` and ``participate``, on the
synthetic data of ``tests/lahner_synthetic.py``: clips, frames, a response with and
without a time bin, whole cortex and the reliability mask."""
import numpy as np
import pytest

import brainscore
from brainscore.benchmarks.lahner2024 import VISUAL_ROI_CEILING
from brainscore.benchmarks.lahner2024.benchmark import Lahner2024BOLDMoments
from tests.lahner_synthetic import Recorder, install

VARIANTS = {'Lahner2024-fMRI-naturalistic': {},
            'Lahner2024-fMRI-naturalistic-visualROI': dict(reliability_threshold=0.3, ceiling=VISUAL_ROI_CEILING)}
# The route attributes of the class that the voxel benchmark states as ``input_adaptation`` and
# ``scored_inputs`` alone.
# ``runtime_sec`` is a clock.
NOT_COMPARED = {'pipeline', 'note', 'sample_times_ms', 'n_frames_per_video', 'runtime_sec'}


def _same(a, b) -> bool:
    try:
        return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)
    except (TypeError, ValueError):     # a text, a list of texts or a mapping
        return a == b


@pytest.mark.parametrize('identifier', VARIANTS)
@pytest.mark.parametrize('inputs, time_bins', [
    ({'vision:video'}, None), ({'vision:video'}, 1), ({'vision:image'}, None),
    ({'vision:image', 'vision:video'}, None)],       # the class takes no frame response with a time bin
    ids=['clips', 'clips-one-time-bin', 'frames', 'both-forms'])
def test_the_voxel_benchmark_gives_the_values_of_the_class(monkeypatch, tmp_path, identifier, inputs, time_bins):
    install(monkeypatch, tmp_path)
    old = brainscore.score(Recorder(inputs, time_bins=time_bins),
                           Lahner2024BOLDMoments(identifier=identifier, **VARIANTS[identifier]))
    subject = Recorder(inputs, time_bins=time_bins)
    new = brainscore.score(subject, brainscore.load_benchmark(identifier))
    assert float(new) == float(old)
    differ = [key for key in set(old.attrs) - NOT_COMPARED if key not in new.attrs or not _same(new.attrs[key], old.attrs[key])]
    assert not differ, {key: (old.attrs[key], new.attrs.get(key)) for key in differ}
    shown = 'vision:video' if 'vision:video' in inputs else 'vision:image'
    assert new.attrs['scored_inputs'] == [shown]
    assert [channels for channels, _, _, _ in subject.seen][-1] == [shown]       # the run shows one form


@pytest.mark.parametrize('identifier', VARIANTS)
def test_the_memory_plan_is_the_plan_of_the_class(monkeypatch, tmp_path, identifier):
    install(monkeypatch, tmp_path)
    old = Lahner2024BOLDMoments(identifier=identifier, **VARIANTS[identifier]).execution_plan
    new = brainscore.load_benchmark(identifier).execution_plan
    for field in ('n_extraction_presentations', 'metric_observations', 'metric_category', 'runs_ceiling_metric'):
        assert getattr(new, field) == getattr(old, field), field


def test_the_score_states_the_fit_and_its_target(monkeypatch, tmp_path):
    install(monkeypatch, tmp_path)
    score = brainscore.score(Recorder({'vision:image'}), brainscore.load_benchmark('Lahner2024-fMRI-naturalistic'))
    assert 'penalty fixed at 1' in score.attrs['fit'] and 'mean of the 10 participants' in score.attrs['fit']
    assert score.attrs['participants'] == ['participant-mean']
    assert score.attrs['input_adaptation']['kind'] == 'frames_from_clip'

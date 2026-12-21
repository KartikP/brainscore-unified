"""The direct step of the two Lahner2024 clip forms, on the made-up data of ``tests/lahner_synthetic.py``: a subject
that predicts the 20,484 vertices of fsaverage5 itself is compared with the participant mean on the test-set videos,
with no fit; the frame forms have no direct step."""
import numpy as np
import pytest

import brainscore
from brainscore.benchmarks import region_score
from brainscore.model_helpers.direct import responds_in
from brainscore_core.compatibility import CompatibilityError, ExecutionNotFeasibleError, check_compatibility
from tests.lahner_synthetic import GLM_CLIPS, GLM_REPS, N_VOXELS, TEST_CLIPS, glm_values, install

CALLS = []


@responds_in('fsaverage5', identifier='made-up-vertices', regions=('IT',), inputs={'vision:video'},
             time='one value for each clip, chosen on no row', training_data='none')
def made_up_vertices(stimuli):
    CALLS.append(len(stimuli))
    return np.stack([np.random.default_rng(int(clip[-4:])).standard_normal(N_VOXELS)
                     for clip in stimuli['stimulus_id']]).astype(np.float32)


def _expected_r():
    """numpy Pearson of each vertex over the test-set videos: the participant mean against the prediction."""
    values = glm_values().reshape(GLM_REPS, len(GLM_CLIPS), N_VOXELS).mean(axis=0)
    rows = [GLM_CLIPS.index(clip) for clip in TEST_CLIPS]
    target = values[rows].astype(np.float64)
    prediction = np.stack([np.random.default_rng(int(clip[-4:])).standard_normal(N_VOXELS)
                           for clip in TEST_CLIPS]).astype(np.float32).astype(np.float64)
    target, prediction = target - target.mean(0), prediction - prediction.mean(0)
    return (target * prediction).sum(0) / np.sqrt((target ** 2).sum(0) * (prediction ** 2).sum(0))


@pytest.mark.parametrize('identifier', ['Lahner2024-fMRI-naturalistic', 'Lahner2024-fMRI-naturalistic-visualROI'])
def test_a_direct_subject_is_scored_on_the_test_set_videos_with_no_fit(monkeypatch, tmp_path, identifier):
    install(monkeypatch, tmp_path)
    score = brainscore.score(made_up_vertices(), brainscore.load_benchmark(identifier), check_mem=False)
    table = score.attrs['unit_scores']
    np.testing.assert_allclose(table['r'].values[0], _expected_r()[table['index'].values], rtol=1e-4, atol=1e-6)
    assert region_score(score) == float(score)
    assert 'fit' not in score.attrs and 'n_videos_fitted' not in score.attrs
    assert score.attrs['n_videos_scored'] == len(TEST_CLIPS)
    record = score.attrs['neural_response']
    assert (record['method'], record['space'], record['index_map'], record['participant_heads']) == (
        'direct', 'fsaverage5', None, 'group')
    assert record['time'] == 'one value for each clip, chosen on no row' and np.isfinite(record['null_raw'])


@pytest.mark.parametrize('identifier', ['Lahner2024-fMRI-naturalistic-frames',
                                        'Lahner2024-fMRI-naturalistic-frames-visualROI'])
def test_the_frame_forms_have_no_direct_step(monkeypatch, tmp_path, identifier):
    install(monkeypatch, tmp_path)
    benchmark = brainscore.load_benchmark(identifier)
    assert benchmark.direct_spaces == frozenset()
    CALLS.clear()
    with pytest.raises(CompatibilityError) as refused:        # the frames are images: the first reason of the check
        check_compatibility(made_up_vertices(), benchmark)
    with pytest.raises(ExecutionNotFeasibleError) as direct:
        benchmark(made_up_vertices())
    assert str(direct.value) == str(refused.value)
    assert CALLS == []

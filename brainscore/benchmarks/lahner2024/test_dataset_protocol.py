"""Lahner2024 GLM betas follow the protocol of the data set: one fit on the training-set
videos, the correlation on the test-set videos (id above 1000), the voxel mask from the
training-set videos and the ceilings from the scored test-set videos.

Synthetic data behind the registered loaders (``tests/lahner_synthetic.py``): six
training clips and five test clips, four participants each. Expected values are
computed here with scikit-learn, in the same process.
"""
import numpy as np
import pytest
from sklearn.linear_model import Ridge

import brainscore
import brainscore.benchmarks.lahner2024.benchmark as lahner
from brainscore.benchmarks import across_trial_variance
from brainscore.benchmarks.lahner2024.benchmark import Lahner2024BOLDMoments
from brainscore.benchmarks.lahner2024.benchmark import (
    boldmoments_test_set, participant_reliability, reliability_on_test_set)
from tests.lahner_synthetic import (
    CLIPS, GLM_CLIPS, GLM_REPS, N_VOXELS, TEST_CLIPS, Recorder, glm_assembly, glm_values,
    install, unit_values)

VISUAL_ROI = 'Lahner2024-fMRI-naturalistic-visualROI'
MULTIMODAL_ROI = 'Lahner2024-fMRI-naturalistic-multimodal-visualROI'
FRAMES_ROI = 'Lahner2024-fMRI-naturalistic-frames-visualROI'
MASK_VARIANTS = [(VISUAL_ROI, {'vision:video'}, ('IT',)),
                 (FRAMES_ROI, {'vision:image'}, ('IT',)),
                 (MULTIMODAL_ROI, {'vision:video', 'audio'}, ('IT', 'A1'))]


def _replace(values, clips, seed):
    """``values`` with the betas of ``clips`` replaced by unrelated random values."""
    values = values.copy()
    rows = np.array([clip in clips for _ in range(GLM_REPS) for clip in GLM_CLIPS])
    values[rows] = np.random.default_rng(seed).standard_normal((rows.sum(), N_VOXELS)) * 5
    return values


class _Spy:
    """Wraps the benchmark's ``cross_validated_r``: keeps the folds, counts the fits and
    keeps the predictions of each fit."""

    def __init__(self, monkeypatch):
        self.folds, self.fits = [], []
        original = lahner.cross_validated_r

        def spy(features, Y, folds, fit, **kwargs):
            folds = list(folds)
            self.folds.append(folds)

            def counted(train_bands, Y_train, test_bands, groups=None):
                predictions, chosen = fit(train_bands, Y_train, test_bands, groups)
                self.fits.append((len(Y_train), np.array(predictions)))
                return predictions, chosen
            return original(features, Y, folds, counted, **kwargs)
        monkeypatch.setattr(lahner, 'cross_validated_r', spy)


def _score(monkeypatch, folder, identifier, channels, regions, values):
    folder.mkdir()
    install(monkeypatch, folder, glm=values)
    spy = _Spy(monkeypatch)
    subject = Recorder(channels, regions=regions)
    benchmark = brainscore.load_benchmark(identifier)
    return brainscore.score(subject, benchmark, check_mem=False), benchmark, subject, spy


def pearson(Y, P):
    Y, P = np.asarray(Y, dtype=float), np.asarray(P, dtype=float)
    Yc, Pc = Y - Y.mean(0), P - P.mean(0)
    den = np.sqrt((Yc ** 2).sum(0) * (Pc ** 2).sum(0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (Yc * Pc).sum(0) / den, np.nan)


def _keep_rows(monkeypatch, rows):
    """The registered BOLDMoments table, with the rows that ``rows`` keeps."""
    full = brainscore.load_stimulus_set('BOLDMoments')
    monkeypatch.delitem(brainscore.stimulus_set_registry, 'BOLDMoments')    # a registry refuses a second entry
    monkeypatch.setitem(brainscore.stimulus_set_registry, 'BOLDMoments', lambda *a, **k: rows(full))


def test_the_test_set_is_the_videos_above_1000():
    assert boldmoments_test_set(glm_assembly()['stimulus_id'].values) == sorted(TEST_CLIPS)


@pytest.mark.parametrize('kept, message', [(CLIPS, 'no test-set video'),
                                           (TEST_CLIPS, 'no training-set video')])
def test_a_benchmark_refuses_an_assembly_without_one_of_the_sets(monkeypatch, tmp_path, kept,
                                                                 message):
    values = glm_values()
    install(monkeypatch, tmp_path, glm=values)
    rows = np.array([clip in kept for _ in range(GLM_REPS) for clip in GLM_CLIPS])
    part = glm_assembly(values).isel(presentation=rows)
    monkeypatch.delitem(brainscore.data_registry, 'Lahner2024-fMRI')
    monkeypatch.setitem(brainscore.data_registry, 'Lahner2024-fMRI', lambda *a, **k: part)
    _keep_rows(monkeypatch, lambda s: s[s['stimulus_id'].isin(kept)])
    subject = Recorder({'vision:video'})
    with pytest.raises(ValueError, match=message):
        brainscore.load_benchmark('Lahner2024-fMRI-naturalistic')(subject)
    assert subject.seen == []                     # it fails before the subject runs


@pytest.mark.parametrize('assembly_lacks, table_lacks', [(['stimulus_0002'], []),
                                                         ([], ['stimulus_1003'])])
def test_a_benchmark_refuses_a_table_and_an_assembly_that_differ(monkeypatch, tmp_path,
                                                                 assembly_lacks, table_lacks):
    """A table video without BOLD, or an assembly video that is not presented (it would
    enter the mask and the ceilings but not the fit or the score), is refused before the
    subject runs; the error names the count and examples in each direction."""
    values = glm_values()
    install(monkeypatch, tmp_path, glm=values)
    rows = np.array([clip not in assembly_lacks for _ in range(GLM_REPS) for clip in GLM_CLIPS])
    part = glm_assembly(values).isel(presentation=rows)
    monkeypatch.delitem(brainscore.data_registry, 'Lahner2024-fMRI')
    monkeypatch.setitem(brainscore.data_registry, 'Lahner2024-fMRI', lambda *a, **k: part)
    _keep_rows(monkeypatch, lambda s: s[~s['stimulus_id'].isin(table_lacks)])
    subject = Recorder({'vision:video'})
    with pytest.raises(ValueError) as error:
        brainscore.load_benchmark(VISUAL_ROI)(subject)
    message = str(error.value)
    assert f'{len(assembly_lacks)} stimuli of the table have no BOLD' in message
    assert f'{len(table_lacks)} videos of the assembly are not in the table' in message
    assert all(clip in message for clip in assembly_lacks + table_lacks)
    assert subject.seen == []


def test_the_reliability_is_the_across_trial_variance_of_the_participants():
    """``reliability_on_test_set`` (the GLM ceilings, the time-resolved mask) is ``participant_reliability`` on the
    test-set videos, with the participants told apart by their coordinate, in any row order; a call needs a subset: no
    caller can compute on every video by default."""
    values = glm_values()
    assembly = glm_assembly(values)
    cube = values.reshape(GLM_REPS, len(GLM_CLIPS), N_VOXELS).transpose(1, 0, 2)      # videos x participants x voxels
    expected = across_trial_variance(cube[[GLM_CLIPS.index(clip) for clip in TEST_CLIPS]], trials_are='participant')
    np.testing.assert_allclose(reliability_on_test_set(assembly), expected, rtol=1e-6)
    shuffled = assembly.isel(presentation=np.random.default_rng(0).permutation(assembly.sizes['presentation']))
    np.testing.assert_allclose(reliability_on_test_set(shuffled), expected, rtol=1e-6)
    statement = reliability_on_test_set(assembly).attrs
    assert {key: statement[key] for key in ('status', 'estimator', 'trials')} == {
        'status': 'lower_bound', 'estimator': 'across_trial_variance', 'trials': 'participant'}
    with pytest.raises(TypeError):
        participant_reliability(assembly)


@pytest.mark.parametrize('rows', [slice(1, None), [0, *range(GLM_REPS * len(GLM_CLIPS))]])
def test_a_participant_without_one_row_for_each_video_is_refused(rows):
    with pytest.raises(ValueError, match='1 pairs have none or more than one'):
        participant_reliability(glm_assembly().isel(presentation=rows), stimuli=GLM_CLIPS)


@pytest.mark.parametrize('identifier, channels, regions', MASK_VARIANTS)
def test_the_mask_follows_the_training_videos(monkeypatch, tmp_path, identifier, channels,
                                              regions):
    values = glm_values()
    score, _, _, _ = _score(monkeypatch, tmp_path / 'a', identifier, channels, regions, values)
    other, _, _, _ = _score(monkeypatch, tmp_path / 'b', identifier, channels, regions,
                            _replace(values, CLIPS, seed=12))
    assert not np.array_equal(other.attrs['unit_scores']['index'].values, score.attrs['unit_scores']['index'].values)


def test_one_fit_on_the_training_rows_and_r_on_the_test_rows(monkeypatch, tmp_path):
    values = glm_values()
    score, _, subject, spy = _score(monkeypatch, tmp_path / 'a', 'Lahner2024-fMRI-naturalistic',
                                    {'vision:video'}, ('IT',), values)
    [(_, _, ids, _)] = subject.seen
    [[(train, test)]] = spy.folds                 # one call, one fixed split
    assert sorted(np.asarray(ids)[train]) == sorted(CLIPS)
    assert sorted(np.asarray(ids)[test]) == sorted(TEST_CLIPS)
    assert len(spy.fits) == 1 and spy.fits[0][0] == len(CLIPS)
    assert (score.attrs['n_videos_fitted'], score.attrs['n_videos_scored']) == (6, 5)

    features = np.stack([unit_values(clip, 'neural:IT')[0] for clip in ids])
    neural = values.reshape(GLM_REPS, len(GLM_CLIPS), N_VOXELS).mean(0)
    neural = neural[[GLM_CLIPS.index(clip) for clip in ids]]
    predictions = Ridge(alpha=1.0).fit(features[train], neural[train]).predict(features[test])
    expected = pearson(neural[test], predictions)
    counts = np.isfinite(expected)
    np.testing.assert_allclose(score.attrs['unit_scores']['r'].values[0][counts], expected[counts],
                               rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('identifier, channels, regions', MASK_VARIANTS)
def test_no_test_response_reaches_the_fit_or_the_mask(monkeypatch, tmp_path, identifier,
                                                      channels, regions):
    """Other test-set betas (more noise) leave the mask and the predictions equal; the score moves."""
    values = glm_values()
    score, _, _, spy = _score(monkeypatch, tmp_path / 'a', identifier, channels, regions, values)
    other, _, _, other_spy = _score(monkeypatch, tmp_path / 'b', identifier, channels, regions,
                                    values + _replace(np.zeros_like(values), TEST_CLIPS, seed=11) / 10)
    np.testing.assert_array_equal(other.attrs['unit_scores']['index'].values, score.attrs['unit_scores']['index'].values)
    np.testing.assert_array_equal(other_spy.fits[0][1], spy.fits[0][1])
    assert not np.array_equal(other.attrs['unit_scores']['r'].values[0], score.attrs['unit_scores']['r'].values[0])


def _fixed_mask_score(monkeypatch, folder, values):
    """A measured ceiling over a fixed set of voxels, so that the mask cannot move."""
    folder.mkdir()
    install(monkeypatch, folder, glm=values)
    mask = np.zeros(N_VOXELS, dtype=bool)
    mask[N_VOXELS - 200:] = True
    benchmark = Lahner2024BOLDMoments(reliability_threshold=0.3, identifier=VISUAL_ROI)
    benchmark._voxel_mask = mask
    return benchmark(Recorder({'vision:video'}))


def test_ceilings_do_not_see_the_training_videos(monkeypatch, tmp_path):
    values = glm_values()
    score = _fixed_mask_score(monkeypatch, tmp_path / 'a', values)
    other = _fixed_mask_score(monkeypatch, tmp_path / 'b', _replace(values, CLIPS, seed=13))
    assert float(other.attrs['ceiling']) == float(score.attrs['ceiling'])


def test_ceilings_follow_the_test_videos(monkeypatch, tmp_path):
    values = glm_values()
    score = _fixed_mask_score(monkeypatch, tmp_path / 'a', values)
    noisier = values + _replace(np.zeros_like(values), TEST_CLIPS, seed=14) / 10
    other = _fixed_mask_score(monkeypatch, tmp_path / 'b', noisier)
    assert float(other.attrs['ceiling']) != float(score.attrs['ceiling'])


@pytest.mark.parametrize('identifier, channels, regions', MASK_VARIANTS)
def test_mask_from_the_training_videos_ceilings_from_the_test_videos(monkeypatch, tmp_path,
                                                                     identifier, channels,
                                                                     regions):
    """Each visual-ROI variant: the mask is reliability >= 0.3 on the training-set
    videos, the ceiling of each voxel is its reliability on the test-set videos; a voxel
    whose ceiling is 0 stays in both medians."""
    values = glm_values()
    score, benchmark, _, _ = _score(monkeypatch, tmp_path / 'a', identifier, channels,
                                    regions, values)
    assembly = glm_assembly(values)
    mask = np.asarray(participant_reliability(assembly, stimuli=CLIPS)) >= 0.3
    np.testing.assert_array_equal(score.attrs['unit_scores']['index'].values, np.flatnonzero(mask))
    ceiling = np.asarray(reliability_on_test_set(assembly))[mask]
    r = score.attrs['unit_scores']['r'].values[0]
    counts = np.isfinite(r)
    assert score.attrs['ceiling_aggregation'] == 'median_over_voxels' and score.attrs['normalized'] is True
    assert score.attrs['n_voxels_excluded'] == int((~counts).sum())
    assert float(score.attrs['ceiling']) == pytest.approx(np.median(ceiling[counts]), rel=1e-12)
    m = float(np.median(r[counts]))         # r is float32; the score is computed in float64
    assert float(score) == pytest.approx(np.sign(m) * m ** 2 / np.median(ceiling[counts]), rel=1e-12)
    assert score.attrs['ceiling'].attrs == {'status': 'lower_bound', 'estimator': 'across_trial_variance',
                                            'trials': 'participant'}
    ends = sorted((np.sign(m) * m ** 2, min(1, float(score))))          # one participant mean: one value
    assert score.attrs['interval'] == pytest.approx(ends, rel=1e-12)
    # The benchmark states where the ceiling comes from; the number is on each score only.
    assert np.isnan(float(benchmark.ceiling)) and 'Ceiling: the reliability' in benchmark.ceiling.attrs['reference']


GLM_VARIANTS = [
    ('Lahner2024-fMRI-naturalistic', {'vision:video'}, ('IT',)),
    ('Lahner2024-fMRI-naturalistic-frames', {'vision:image'}, ('IT',)),   # picture form
    (VISUAL_ROI, {'vision:video'}, ('IT',)),
    (FRAMES_ROI, {'vision:image'}, ('IT',)),
    ('Lahner2024-fMRI-naturalistic-multimodal', {'vision:video', 'audio'}, ('IT', 'A1')),
    ('Lahner2024-fMRI-naturalistic-multimodal', {'audio'}, ('IT', 'A1')),  # sound route alone
    (MULTIMODAL_ROI, {'vision:image', 'audio'}, ('IT', 'A1')),
    ('Lahner2024-fMRI-naturalistic-multimodal-auditoryROI', {'vision:video', 'audio'},
     ('IT', 'A1')),
]


@pytest.mark.parametrize('identifier, channels, regions', GLM_VARIANTS)
def test_every_glm_variant_through_participate(monkeypatch, tmp_path, identifier, channels,
                                               regions):
    """Each variant presents every video of the table under its own identifier, fits on
    the six training clips and scores the five test clips."""
    install(monkeypatch, tmp_path)
    subject = Recorder(channels, regions=regions)
    score = brainscore.score(subject, brainscore.load_benchmark(identifier), check_mem=False)
    assert np.isfinite(float(score))
    assert (score.attrs['n_videos_fitted'], score.attrs['n_videos_scored']) == (6, 5)
    assert 'n_videos' not in score.attrs
    for _, _, ids, table in subject.seen:
        assert {i.split('_t')[0] for i in ids} == set(GLM_CLIPS)
        assert table.startswith('BOLDMoments') and '-train' not in table

"""The visual-ROI variants divide by the reliability of the voxels they score; whole cortex reports the raw correlation.
Synthetic data: no model weights, no download.
"""
import numpy as np
import pytest

import brainscore
from brainscore.benchmarks import region_score
from brainscore.benchmarks.lahner2024.benchmark import Lahner2024BOLDMoments
from tests.lahner_synthetic import N_VOXELS, Recorder, install


@pytest.mark.unit
def test_no_variant_types_a_ceiling_and_each_states_where_it_comes_from():
    roi = brainscore.benchmark_registry['Lahner2024-fMRI-naturalistic-multimodal-visualROI']().ceiling
    whole = Lahner2024BOLDMoments(identifier='Lahner2024-fMRI-naturalistic').ceiling
    assert roi.attrs['status'] == whole.attrs['status'] == 'not_estimated'      # the benchmark; the score measures it
    assert 'variance across the participants' in roi.attrs['reference']
    assert 'No ceiling' in whole.attrs['reference'] and 'No ceiling' not in roi.attrs['reference']
    with pytest.raises(TypeError, match='ceiling'):
        Lahner2024BOLDMoments(identifier='Lahner2024-fMRI-naturalistic', ceiling=0.7)


@pytest.mark.parametrize('identifier, inputs', [('Lahner2024-fMRI-naturalistic', {'vision:video'}),
                                               ('Lahner2024-fMRI-naturalistic-frames', {'vision:image'})])
def test_whole_cortex_takes_the_scalar_path(monkeypatch, tmp_path, identifier, inputs):
    install(monkeypatch, tmp_path)
    score = brainscore.score(Recorder(inputs), brainscore.load_benchmark(identifier), check_mem=False)
    assert score.attrs['ceiling_aggregation'] == 'scalar'
    assert score.attrs['normalized'] is False
    assert float(score) == float(score.attrs['raw'])
    assert region_score(score) == float(score)          # the number from the table, to the bit


@pytest.mark.parametrize('identifier, inputs', [('Lahner2024-fMRI-naturalistic-visualROI', {'vision:video'}),
                                               ('Lahner2024-fMRI-naturalistic-frames-visualROI', {'vision:image'})])
def test_roi_normalizes_per_voxel_and_names_the_scored_voxels(monkeypatch, tmp_path, identifier, inputs):
    """The value is sign(m) m^2 / C (median r, median reliability: voxel_score); the
    per-voxel scores are ordered over the kept voxels, and the indices place them back
    on the surface."""
    install(monkeypatch, tmp_path)
    score = brainscore.score(Recorder(inputs), brainscore.load_benchmark(identifier), check_mem=False)
    assert score.attrs['ceiling_aggregation'] == 'median_over_voxels'
    assert score.attrs['normalized'] is True
    indices = score.attrs['unit_scores']['index'].values
    assert len(indices) == score.attrs['voxel_mask_n_kept'] == len(score.attrs['unit_scores']['r'].values[0])
    assert np.all(np.diff(indices) > 0) and indices[-1] < N_VOXELS     # places in the full fsaverage5 space
    assert region_score(score) == float(score)          # the number from the table, to the bit

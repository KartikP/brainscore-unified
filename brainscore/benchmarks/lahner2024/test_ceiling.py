"""The visual-ROI variant must divide by the measured noise ceiling, not by 1.0.

Before 2026-07-31 this benchmark reported a raw, undivided median correlation while
MajajHong/Pereira reported ceiling-normalized scores, so the two could not be shown on
one scale. The ceiling was measured on EC2 (task7_ceiling.json) and pinned; these tests
guard that it stays applied and stays sane.

No model weights, no data download.
"""
import numpy as np
import pytest

import brainscore
from brainscore.benchmarks import region_score
from brainscore.benchmarks.lahner2024 import VISUAL_ROI_CEILING
from brainscore.benchmarks.lahner2024.benchmark import Lahner2024BOLDMoments
from tests.lahner_synthetic import N_VOXELS, Recorder, install


@pytest.mark.unit
def test_visual_roi_ceiling_is_applied_not_one():
    # The class of the multimodal variant reports the constant; the visual-only variant is a
    # VoxelBenchmark and states its ceiling on each score (test below).
    bench = brainscore.benchmark_registry['Lahner2024-fMRI-naturalistic-multimodal-visualROI']()
    assert float(bench.ceiling) == pytest.approx(VISUAL_ROI_CEILING)
    assert float(bench.ceiling) != 1.0, (
        "visual-ROI reverted to an undivided score; its numbers are then not "
        "comparable to MajajHong/Pereira and must not be shown beside them")


@pytest.mark.unit
def test_ceiling_is_a_plausible_reliability():
    # A reliability, a share of variance: a value >1 would deflate every score;
    # <=0 would divide by ~nothing.
    assert 0.0 < VISUAL_ROI_CEILING <= 1.0


@pytest.mark.unit
def test_normalized_beats_raw_but_stays_below_one():
    # V-JEPA v1 raw on this benchmark (median correlation over the mask), measured 2026-11-15.
    vjepa1_raw = 0.3435100279459528
    normalized = vjepa1_raw ** 2 / VISUAL_ROI_CEILING     # the unit of voxel_score
    assert normalized > vjepa1_raw ** 2, "a reliability <1 must raise the explained variance"
    assert normalized < 1.0, (
        "normalized score at/above 1.0 means the ceiling is underestimated -- "
        "the model would be claimed to beat the data's own reliability")


@pytest.mark.unit
def test_whole_cortex_variant_does_not_borrow_the_roi_ceiling():
    # The ceiling was measured on the voxels of the ROI mask. Whole cortex has a very
    # different reliability profile, so applying this number there would be wrong.
    ceiling = Lahner2024BOLDMoments(identifier='Lahner2024-fMRI-naturalistic').ceiling
    assert ceiling.attrs['status'] == 'not_estimated'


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

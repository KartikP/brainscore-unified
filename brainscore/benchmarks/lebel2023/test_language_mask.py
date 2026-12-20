"""Tests for the LanA language-network mask on fsaverage5.

The mask decides which vertices a reported mean is taken over, so an error here
moves a headline number without failing anything. Two of its assumptions are
silent if wrong — that fsaverage5 is the leading block of the fsaverage7 mesh,
and that both the atlas and this benchmark order the hemispheres left-first —
so both are checked against the data rather than asserted in a comment.
"""

import numpy as np
import pytest

from brainscore.benchmarks.lebel2023.language_mask import (
    FSAVERAGE5_PER_HEMISPHERE, lana_mask, lana_probabilities, mask_summary)

N_VERTICES = 2 * FSAVERAGE5_PER_HEMISPHERE


@pytest.fixture
def atlas():
    try:
        lana_probabilities()
    except (FileNotFoundError, ImportError):
        pytest.skip('LanA atlas not present; put it at $BRAINSCORE_DATA_HOME/lana-atlas (osf.io/kzwbh)')


def needs_atlas(test):
    """The test reads the user's LanA atlas: real data, so it is in the slow tier, and the
    atlas is looked for only when the test runs (never while tests are collected)."""
    return pytest.mark.slow(pytest.mark.usefixtures('atlas')(test))


class TestMaskShape:
    def test_fsaverage5_hemisphere_size(self):
        assert FSAVERAGE5_PER_HEMISPHERE == 10242      # ico5: 10 * 4**5 + 2

    def test_top_fraction_is_validated(self):
        for bad in (0, -0.1, 1.5):
            with pytest.raises(ValueError, match='top_fraction'):
                lana_mask(top_fraction=bad)


    def test_a_share_that_rounds_to_no_vertex_is_refused(self, monkeypatch):
        from brainscore.benchmarks.lebel2023 import language_mask
        monkeypatch.setattr(language_mask, 'lana_probabilities', lambda atlas_dir=None: np.linspace(0, 1, N_VERTICES))
        with pytest.raises(ValueError, match='no vertex'):
            lana_mask(top_fraction=1e-6)
        assert lana_mask(top_fraction=0.10).sum() == round(N_VERTICES * 0.10)


class TestMaskSummary:
    def test_reports_both_conventions_for_one_fit(self):
        """A mean within the mask and a median over all cortex, same scores."""
        r = np.zeros(N_VERTICES)
        mask = np.zeros(N_VERTICES, dtype=bool)
        mask[:100] = True
        r[:100] = 0.5
        summary = mask_summary(r, mask)
        assert summary['language_mask_mean'] == pytest.approx(0.5)
        assert summary['whole_cortex_median'] == pytest.approx(0.0)
        assert summary['n_mask_vertices'] == 100

    def test_a_vertex_without_a_correlation_is_left_out_of_each_statistic(self):
        r = np.zeros(N_VERTICES)
        mask = np.zeros(N_VERTICES, dtype=bool)
        mask[:100] = True
        r[:100] = 0.5
        r[0] = np.nan
        summary = mask_summary(r, mask)
        assert summary['language_mask_mean'] == 0.5 and summary['mask_mean_left'] == 0.5
        assert summary['whole_cortex_median'] == 0.0 and np.isnan(summary['mask_mean_right'])
        assert summary['n_mask_vertices'] == 100

    def test_a_mask_with_no_finite_vertex_raises(self):
        r = np.full(10, np.nan)
        r[5:] = 0.3
        with pytest.raises(ValueError, match='no vertex of the 5 in the language mask'):
            mask_summary(r, np.arange(10) < 5)

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match='against'):
            mask_summary(np.zeros(10), np.ones(11, dtype=bool))


@needs_atlas
class TestAgainstTheAtlas:
    def test_mask_holds_the_requested_share_of_cortex(self):
        mask = lana_mask(top_fraction=0.10)
        assert len(mask) == N_VERTICES
        assert mask.mean() == pytest.approx(0.10, abs=0.005)

    def test_mask_is_left_lateralised(self):
        """LanA is a left-lateralised network.

        This is the check that the atlas files are being read and concatenated
        left-first: a right-first read would invert the ratio.
        """
        mask = lana_mask()
        left = mask[:FSAVERAGE5_PER_HEMISPHERE].sum()
        assert left / mask.sum() > 0.6, 'mask is not left-lateralised'

    def test_probabilities_are_a_probability(self):
        p = lana_probabilities()
        assert p.shape == (N_VERTICES,)
        assert 0.0 <= p.min() and p.max() <= 1.0

    def test_downsampling_takes_the_leading_ico5_block(self):
        """fsaverage5 is the fsaverage7 prefix, not an interpolation.

        FreeSurfer's icosahedra are hierarchical, so the first 10242 vertices of
        the 163842-vertex mesh *are* the coarser mesh. Pinned by re-reading the
        source and confirming the kept block is its head.
        """
        import nibabel as nib
        from brainscore.benchmarks.lebel2023 import language_mask
        full = np.asarray(nib.load(
            language_mask._atlas_dir() / 'LH_LanA_n804.nii.gz').dataobj).squeeze()
        assert len(full) == 163842                      # ico7: 10 * 4**7 + 2
        kept = lana_probabilities()[:FSAVERAGE5_PER_HEMISPHERE]
        assert np.allclose(kept, full[:FSAVERAGE5_PER_HEMISPHERE])


class TestLanguageMaskVariant:
    """The registered variant reports the reference statistic off the same fit."""

    def test_registered(self):
        from brainscore import benchmark_registry
        from brainscore.benchmarks.lebel2023.benchmark import (
            LeBel2023EncodingLanguageMask)
        benchmark = benchmark_registry['LeBel2023-UTS03-encoding-languagemask']()
        assert isinstance(benchmark, LeBel2023EncodingLanguageMask)
        # Its reference names the mean over the mask; the plain variant keeps the median over vertices.
        assert 'mean Pearson r over the vertices of the language mask' in benchmark.ceiling.attrs['reference']
        assert 'median Pearson r' in benchmark_registry['LeBel2023-UTS03-encoding']().ceiling.attrs['reference']

    def test_subsampling_targets_is_refused(self):
        """A random target subset would not line up with the mask."""
        from brainscore.benchmarks.lebel2023.benchmark import (
            LeBel2023EncodingLanguageMask)
        with pytest.raises(ValueError, match='max_targets'):
            LeBel2023EncodingLanguageMask(max_targets=2000)

    def test_parent_reports_the_median_over_all_cortex(self):
        from brainscore.benchmarks.lebel2023.benchmark import (
            LeBel2023EncodingWordLevel)
        reported, extra = LeBel2023EncodingWordLevel()._summarize(
            np.array([0.1, 0.2, 0.3]), median_r=0.2, mean_r=0.2)
        assert reported == 0.2 and extra == {}

    @needs_atlas
    def test_variant_reports_the_masked_mean(self):
        from brainscore.benchmarks.lebel2023.benchmark import (
            LeBel2023EncodingLanguageMask)
        from brainscore.benchmarks.lebel2023.language_mask import lana_mask

        mask = lana_mask()
        per_vertex = np.zeros(N_VERTICES)
        per_vertex[mask] = 0.4                      # signal only inside the mask
        reported, extra = LeBel2023EncodingLanguageMask()._summarize(
            per_vertex, median_r=0.0, mean_r=per_vertex.mean())
        assert reported == pytest.approx(0.4)
        assert extra['whole_cortex_median'] == pytest.approx(0.0)
        assert extra['top_fraction'] == pytest.approx(0.10)

    def test_the_table_gives_the_masked_mean_to_the_bit(self, monkeypatch):
        """The table of the variant counts the vertices of the mask with a finite r, and its rule (the mean) gives
        the reported value to the bit. A made-up mask stands for the atlas."""
        from brainscore.benchmarks import benchmark_score, region_score
        from brainscore.benchmarks.lebel2023 import language_mask
        from brainscore.benchmarks.lebel2023.benchmark import LeBel2023EncodingLanguageMask

        rng = np.random.default_rng(0)
        mask = rng.random(N_VERTICES) < 0.1
        monkeypatch.setattr(language_mask, 'lana_mask', lambda top_fraction=None, atlas_dir=None: mask)
        per_vertex = rng.normal(0.1, 0.1, N_VERTICES).astype(np.float32)
        per_vertex[np.flatnonzero(mask)[:3]] = np.nan          # a constant vertex inside the mask
        benchmark = LeBel2023EncodingLanguageMask()
        reported, _ = benchmark._summarize(per_vertex, median_r=0.0, mean_r=0.0)
        r, counted, rule = benchmark._units(per_vertex)
        assert counted.sum() == mask.sum() - 3 and rule['unit_value'] == 'mean'
        score = benchmark_score(benchmark, raw=reported, metric=benchmark.metric, unit_rule=rule, unit_scores={
            'participant': 'UTS03', 'r': r, 'counted': counted, 'space': 'fsaverage5', 'index': np.arange(N_VERTICES)})
        assert region_score(score) == reported == float(score)

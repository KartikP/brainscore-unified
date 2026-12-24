"""The NSD whole-cortex benchmark and its data plugin on small made-up files (no download, no real model)."""
import hashlib
import json
import pickle
import re
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore import BrainScoreModel
from brainscore_core import Subject
from brainscore_core.metrics import Score
from brainscore.benchmarks import across_trial_variance, region_score
from brainscore.benchmarks.allen2022 import benchmark as nsd_benchmark
from brainscore.benchmarks.allen2022.benchmark import Allen2022Cortex
from brainscore.data.allen2022 import data as nsd_data
from brainscore.data.allen2022.data_packaging import package
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

pytestmark = pytest.mark.unit
pytest.importorskip('himalaya', reason='the whole-cortex fit is the banded ridge of himalaya (unified dependency)')

N_LATENT, N_IMAGES, N_VERTICES = 6, 60, 80
NSD_IDS = np.arange(100, 100 + N_IMAGES)
IMAGES = [nsd_data.stimulus_id(i) for i in NSD_IDS]
LATENT = dict(zip(IMAGES, np.random.default_rng(0).standard_normal((N_IMAGES, N_LATENT))))
RELIABLE = np.arange(N_VERTICES) < 60       # the other vertices have a noise ceiling below the limit
# The atlas labels of the regions (regions.csv): with these, every region has selected vertices.
KASTNER, STREAMS = np.arange(N_VERTICES) % 26, (np.arange(N_VERTICES) // 3) % 8
ATLASES = {'Kastner2015': KASTNER, 'streams': STREAMS,
           'Kastner2015_names': np.array(['Unknown', 'V1v', 'V1d', 'V2v', 'V2d', 'V3v', 'V3d', 'hV4', 'VO1', 'VO2',
                                          'PHC1', 'PHC2', 'TO2', 'TO1', 'LO2', 'LO1', 'V3B', 'V3A', 'IPS0', 'IPS1',
                                          'IPS2', 'IPS3', 'IPS4', 'IPS5', 'SPL1', 'FEF']),
           'streams_names': np.array(['Unknown', 'early', 'midventral', 'midlateral', 'midparietal', 'ventral',
                                      'lateral', 'parietal'])}


class _Extractor:
    """The made-up model: each layer answers a fixed linear map of the image's latent features."""

    identifier = 'made-up-nsd-extractor'
    independent_layers = True       # a layer's values do not depend on the other layers asked (the parts tests)

    def __call__(self, stimuli, layers):
        latent = np.array([LATENT[i] for i in stimuli['stimulus_id']])
        blocks = [latent @ np.random.default_rng(zlib.crc32(layer.encode())).standard_normal((N_LATENT, 12))
                  for layer in layers]
        return NeuroidAssembly(np.concatenate(blocks, axis=1), dims=['presentation', 'neuroid'], coords={
            **{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
            'layer': ('neuroid', [layer for layer in layers for _ in range(12)]),
            'neuroid_id': ('neuroid', [f'{layer}.{unit}' for layer in layers for unit in range(12)])})


def _participant(root, name, seed):
    """The packaged files of one participant: each image three times, signal in every vertex."""
    rng = np.random.default_rng(seed)
    signal = np.array([LATENT[i] for i in IMAGES]) @ rng.standard_normal((N_LATENT, N_VERTICES))
    by_repetition = signal[:, None, :] + 0.6 * rng.standard_normal((N_IMAGES, 3, N_VERTICES))
    folder = root / name
    folder.mkdir(parents=True)
    np.save(folder / 'shared_per_rep.npy', by_repetition.astype(np.float32))
    np.save(folder / 'ncsnr.npy', np.where(RELIABLE, 1.0, 0.1).astype(np.float32))
    np.save(folder / 'nsd_id.npy', NSD_IDS.astype(np.int32))
    (folder / 'done.json').write_text(json.dumps({'subject': name}))
    return folder


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    root = tmp_path / 'packaged'
    for seed, name in enumerate(('subj01', 'subj02')):
        _participant(root, name, seed)
    np.savez(root / 'vertices.npz', hemisphere=np.repeat(['lh', 'rh'], N_VERTICES // 2),
             vertex_index=np.tile(np.arange(N_VERTICES // 2), 2), HCP_MMP1=np.arange(1, N_VERTICES + 1), **ATLASES)
    table = pd.DataFrame({'stimulus_id': IMAGES[::-1], 'nsd_id': NSD_IDS[::-1],      # not the packaged order
                          'image_path': [str(tmp_path / f'{i}.jpg') for i in IMAGES[::-1]],
                          'split': ['test'] * 15 + ['train'] * 45,
                          'fold': [1] * 15 + [2 + i % 4 for i in range(45)], 'scene_group': [1 + i % 5 for i in range(60)]})
    stimuli = StimulusSet(table)
    stimuli.identifier = 'made-up-nsd'
    stimuli.stimulus_paths = dict(zip(table['stimulus_id'], table['image_path']))
    monkeypatch.setattr(nsd_benchmark, 'load_stimulus_set', lambda name, n_images: stimuli)
    return root


def _model(cortex=('early', 'late')):
    from brainscore.selection import CompositeSelector
    layers = {'cortex': CompositeSelector(tuple((layer, None) for layer in cortex))} if cortex else {'IT': 'early'}
    return BrainScoreModel('made-up-nsd', region_layer_map=layers, extractor={'vision': _Extractor()})


def _benchmark(root, participants=('subj01', 'subj02'), **options):
    return Allen2022Cortex(participants, identifier='Allen2022-fMRI-nsd-cortex-shared515', root=root, **options)


def test_a_model_whose_layers_carry_the_signal_scores_near_its_ceiling(packaged):
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert score.attrs['participants'] == ['subj01', 'subj02'] and score.attrs['layers'] == ['early', 'late']
    assert 0.8 < float(score) < 1.2 and score.attrs['normalized']
    assert float(score.attrs['raw']) > 0.6 and 0.5 < float(score.attrs['ceiling']) < 1.0
    facts = score.attrs['per_participant']
    assert float(score) == pytest.approx(np.mean([np.mean([m ** 2 / c for m, c in zip(f['fold_median_r'], f['fold_ceilings'])])
                                                  for f in facts.values()]))
    assert 'three repetitions' in score.attrs['differs_from_brainscore_vision']
    kept = score.attrs['per_vertex']['subj01']
    assert facts['subj01']['fold_median_r'] == pytest.approx(list(np.median(kept['r'][:5], axis=1)))   # the same vertices
    table = score.attrs['unit_scores']
    assert list(table['fold'].values) == ['fold1', 'fold2', 'fold3', 'fold4', 'fold5']
    assert table.sizes == {'fold': 5, 'unit': 120} and set(table['space'].values) == {'fsaverage'}
    of_subj01 = table['participant'].values == 'subj01'
    assert list(table['index'].values[of_subj01]) == list(kept['vertex'])
    assert np.array_equal(table['r'].values[:, of_subj01], kept['r'][:5], equal_nan=True)     # the 5 folds of the score
    assert region_score(score) == float(score)                  # the number from the table, to the bit
    for name, value in score.attrs['region_values'].items():    # a region: the same rule on fewer vertices
        if np.isfinite(value) and all(np.isfinite(of['region_values'][name]) for of in facts.values()):
            assert region_score(score, {'region': name}) == value, name
    # The table is the only growth of the score object: it repeats 5 of the 10 rows of r and ceiling.
    without = score.copy()
    without.attrs = {key: value for key, value in score.attrs.items() if key not in ('unit_scores', 'unit_rule')}
    assert len(pickle.dumps(score)) - len(pickle.dumps(without)) <= len(pickle.dumps(table)) + 1000
    facts = score.attrs['per_participant']['subj01']
    assert facts['n_images_fitted'] == 45 and facts['n_images_scored'] == 15
    assert facts['n_vertices_selected'] == 60 and 'part of the data set' in score.attrs['subset']


def test_only_vertices_above_the_noise_ceiling_limit_are_scored_and_each_keeps_its_r(packaged):
    score = brainscore.score(_model(), _benchmark(packaged, ('subj01',)), check_mem=False)
    kept = score.attrs['per_vertex']['subj01']
    assert list(kept['vertex']) == list(np.flatnonzero(RELIABLE))
    assert kept['r'].shape == kept['ceiling'].shape == (10, 60) and float(np.median(kept['r'][0])) > 0.6
    assert kept['prediction'].shape == kept['target'].shape == (60, 60) and len(kept['stimulus_id']) == 60
    assert list(kept['hemisphere'][:2]) == ['lh', 'lh'] and list(kept['vertex_index'][:3]) == [0, 1, 2]
    assert all(np.asarray(value).dtype != object for value in kept.values())      # each array saves with no pickle
    for fold in range(1, 6):                                   # the kept values give the r of each fold again
        rows = kept['fold'] == fold
        again = [np.corrcoef(kept['prediction'][rows, v], kept['target'][rows, v])[0, 1] for v in range(60)]
        assert np.allclose(again, kept['r'][fold - 1], atol=1e-5)


def test_a_map_of_all_vertices_keeps_the_score_and_the_values_of_the_selected_vertices(packaged):
    wall = N_VERTICES - 1                                       # a vertex with no response, as on the medial wall
    for participant in ('subj01', 'subj02'):
        by_repetition = np.load(packaged / participant / 'shared_per_rep.npy')
        by_repetition[:, :, wall] = np.nan
        by_repetition[2, 1, N_VERTICES - 2] = np.nan            # a vertex below the limit that lacks one repetition
        np.save(packaged / participant / 'shared_per_rep.npy', by_repetition)
    plain = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    mapped = brainscore.score(_model(), Allen2022Cortex(('subj01', 'subj02'), identifier='Allen2022-fMRI-nsd-cortex-shared515',
                                                        root=packaged, all_vertices=True), check_mem=False)
    assert float(mapped) == float(plain)
    assert 'surface_map' not in plain.attrs and 'its own band weights and penalty' in mapped.attrs['surface_map']
    for participant in ('subj01', 'subj02'):
        some, every = plain.attrs['per_vertex'][participant], mapped.attrs['per_vertex'][participant]
        assert some['selected'].all() and list(every['selected']) == list(RELIABLE)
        assert every['prediction'].shape == every['target'].shape == (N_IMAGES, N_VERTICES)
        assert np.isfinite(every['r'][:, :wall]).all()
        for key in ('r', 'ceiling'):
            assert np.array_equal(every[key][:, RELIABLE], some[key]) and np.isnan(every[key][:, wall]).all()
        for key in ('prediction', 'target'):
            assert np.array_equal(every[key][:, RELIABLE], some[key]) and np.isnan(every[key][:, wall]).all()
        facts, plain_facts = mapped.attrs['per_participant'][participant], plain.attrs['per_participant'][participant]
        for key in ('value', 'median_r', 'ceiling', 'n_vertices_selected', 'n_vertices_scored',
                    'n_vertices_without_data_in_a_repetition', 'median_of_vertex_values'):
            assert facts[key] == plain_facts[key], key


NO_AREA = [5, 70, 71, N_VERTICES - 1]      # the HCP_MMP1 label 0 (the medial wall); vertex 5 is selected


def _without_an_area(root) -> np.ndarray:
    """Give the vertices ``NO_AREA`` the label 0; the vertices of the map: those in an area and the selected ones."""
    labels = np.arange(1, N_VERTICES + 1)
    labels[NO_AREA] = 0
    np.savez(root / 'vertices.npz', **{**np.load(root / 'vertices.npz'), 'HCP_MMP1': labels})
    return np.flatnonzero((labels > 0) | RELIABLE)


@pytest.mark.parametrize('layers_per_pass', [None, 1])
def test_the_map_leaves_out_the_vertices_in_no_cortex_area_and_keeps_the_score_bit_for_bit(packaged, layers_per_pass):
    mapped = lambda: brainscore.score(_model(cortex=('early', 'middle', 'late')), _benchmark(
        packaged, all_vertices=True, layers_per_pass=layers_per_pass), check_mem=False)
    every = mapped()                                            # every vertex is in an area
    in_map = _without_an_area(packaged)
    masked = mapped()
    assert float(masked).hex() == float(every).hex()
    for key in ('fold_values', 'scene_group_values', 'error', 'error_participants', 'error_images'):
        assert masked.attrs[key] == every.attrs[key], key
    assert 'HCP_MMP1 label above 0' in masked.attrs['surface_map']
    for participant in ('subj01', 'subj02'):
        some, all_of_them = masked.attrs['per_vertex'][participant], every.attrs['per_vertex'][participant]
        assert list(some['vertex']) == list(in_map)            # no vertex outside an area, but the selected one
        assert list(some['vertex'][some['selected']]) == list(np.flatnonzero(RELIABLE))
        for key in ('r', 'ceiling', 'prediction', 'target'):
            assert np.array_equal(some[key][:, some['selected']], all_of_them[key][:, all_of_them['selected']])
        facts, before = masked.attrs['per_participant'][participant], every.attrs['per_participant'][participant]
        assert facts['n_vertices_in_map'] == len(in_map) and facts['n_vertices_selected_outside_cortex'] == 1
        assert before['n_vertices_in_map'] == N_VERTICES and before['n_vertices_selected_outside_cortex'] == 0
        for key in ('value', 'median_r', 'ceiling', 'n_vertices_scored', 'median_of_vertex_values'):
            assert facts[key] == before[key], key


def test_a_vertex_is_scored_on_the_test_images_with_every_repetition_and_one_without_them_is_left_out(packaged):
    by_repetition = np.load(packaged / 'subj01' / 'shared_per_rep.npy')
    by_repetition[:, 0, 3] = np.nan         # no image has every repetition: no r, no ceiling
    by_repetition[1, 1, 9] = np.nan         # one image lacks one: the r and the ceiling are from the others
    by_repetition[:, :, 5] = np.nan         # no data
    by_repetition[0, :, 7] = np.nan         # no data for one image
    np.save(packaged / 'subj01' / 'shared_per_rep.npy', by_repetition)
    score = brainscore.score(_model(), _benchmark(packaged, ('subj01',)), check_mem=False)
    kept, facts = score.attrs['per_vertex']['subj01'], score.attrs['per_participant']['subj01']
    assert facts['n_vertices_scored'] == [58] * 5 and facts['n_vertices_without_data_in_a_repetition'] == 4
    for values in (kept['r'], kept['ceiling']):
        assert np.isnan(values[:, [3, 5]]).all() and np.isfinite(values[:, [7, 9]]).all()
    # each vertex counts its own complete test images (each image is a test image in one fold)
    counts = kept['n_images_with_data'].sum(axis=0)
    assert counts[3] == 0 and counts[5] == 0 and counts[7] == counts[9] == 59 and counts[10] == 60


def _partial_image(root, others):
    """Vertex 9 of image 1 lacks its first repetition in each participant; its two others hold ``others``."""
    for participant in ('subj01', 'subj02'):
        by_repetition = np.load(root / participant / 'shared_per_rep.npy')
        by_repetition[1, :, 9] = [np.nan, others, others]
        np.save(root / participant / 'shared_per_rep.npy', by_repetition)


@pytest.mark.parametrize('path', ['fitted', 'direct'])
def test_a_partial_test_image_is_in_neither_the_r_nor_the_target_nor_the_ceiling_of_its_vertex(
        packaged, monkeypatch, path):
    def scored(others):
        _partial_image(packaged, others)
        subject = _model() if path == 'fitted' else _direct_subject(monkeypatch)[0]()
        return brainscore.score(subject, _variant(packaged), check_mem=False).attrs['per_vertex']['subj01']
    stimuli = nsd_benchmark.load_stimulus_set(None, None)
    row = list(stimuli['stimulus_id']).index(IMAGES[1])
    of_image = [index for index, cut in enumerate(nsd_benchmark._cuts(stimuli)) if cut[row]]
    kept, other = scored(3.0), scored(-3.0)
    vertex = list(kept['vertex']).index(9)
    rows = kept['fold'] == of_image[0] + 1
    assert len(of_image) == 2 and kept['n_images_with_data'][of_image[0], vertex] == rows.sum() - 1
    # The r and the count of the fold are those of the images that the ceiling reads.
    for values in (kept, other):
        assert np.isnan(values['target'][row, vertex]) and np.isfinite(values['prediction'][row, vertex])
        complete = rows & np.isfinite(values['target'][:, vertex])
        assert complete.sum() == rows.sum() - 1
        assert values['r'][of_image[0], vertex] == pytest.approx(np.corrcoef(
            values['prediction'][complete, vertex], values['target'][complete, vertex])[0, 1], abs=1e-5)
    # The two repetitions left move nothing on the folds where the image is a test image.
    assert np.array_equal(kept['ceiling'][of_image], other['ceiling'][of_image])
    np.testing.assert_allclose(kept['r'][of_image, vertex], other['r'][of_image, vertex], atol=1e-6)


def test_a_partial_shared_image_is_not_scored_in_the_form_with_own_images(packaged_own):
    def scored(others):
        _partial_image(packaged_own, others)
        facts = brainscore.score(_model(), _own(packaged_own), check_mem=False).attrs['per_participant']
        return facts['subj01']['per_vertex']
    kept, other = scored(3.0), scored(-3.0)
    vertex, row = list(kept['vertex']).index(9), list(kept['stimulus_id']).index(IMAGES[1])
    assert np.isnan(kept['target'][row, vertex]) and kept['n_images_with_data'][vertex] == N_SHARED - 1
    for key in ('r', 'ceiling'):
        assert np.isfinite(kept[key][vertex]) and np.array_equal(kept[key], other[key]), key


def test_the_form_with_1000_images_states_its_split_and_a_participant_without_them_is_told_why(packaged):
    benchmark = Allen2022Cortex(('subj01',), identifier='Allen2022-fMRI-nsd-cortex-shared1000', root=packaged, n_images=1000)
    score = brainscore.score(_model(), benchmark, check_mem=False)
    assert '5 folds of 200' in score.attrs['split'] and '1 of the 8 participants' in score.attrs['subset']
    by_repetition = np.load(packaged / 'subj02' / 'shared_per_rep.npy')
    by_repetition[3] = np.nan                                   # an image this participant did not see
    np.save(packaged / 'subj02' / 'shared_per_rep.npy', by_repetition)
    with pytest.raises(ValueError, match='subj02 lacks a repetition') as refusal:
        brainscore.score(_model(), _benchmark(packaged, ('subj02',)), check_mem=False)
    assert 'participants 1, 2, 5' not in str(refusal.value)        # the hint is for the 1,000 images only
    with pytest.raises(ValueError, match='the forms are'):
        Allen2022Cortex(identifier='x', root=packaged, n_images=700)
    assert Allen2022Cortex(identifier='x', root=packaged, n_images=1000)._participants == (
        'subj01', 'subj02', 'subj05', 'subj07')
    with pytest.raises(ValueError, match='hosted sets'):
        nsd_data.load_stimulus_set(700)


def test_the_score_is_the_mean_of_five_folds_and_states_fold_1_the_error_and_the_scene_groups(packaged):
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    folds = score.attrs['fold_values']
    assert len(folds) == 5 and float(score) == pytest.approx(np.mean(folds))
    assert score.attrs['value_on_the_brainscore_vision_split'] == folds[0] and np.isfinite(score.attrs['error'])
    assert len(score.attrs['scene_group_values']) == 5 and 0 < score.attrs['value_with_scene_groups_held_out'] < 1.2
    assert 'Limit: read no difference between models' in score.attrs['scene_groups']
    assert 'Limit:' in score.attrs['error_method']
    kept = score.attrs['per_vertex']['subj01']
    assert sorted(kept['stimulus_id']) == sorted(IMAGES) and list(np.bincount(kept['fold'])) == [0, 15, 12, 11, 11, 11]
    assert list(kept['cut']) == [f'fold{k}' for k in range(1, 6)] + [f'scene_group{k}' for k in range(1, 6)]


def test_the_error_holds_the_participant_part_and_a_fixed_image_part(packaged):
    first, again = (brainscore.score(_model(), _benchmark(packaged), check_mem=False).attrs for _ in range(2))
    for key in ('error', 'error_participants', 'error_images'):
        assert np.isfinite(first[key]) and first[key] > 0 and first[key] == again[key]     # no randomness between runs
    assert first['error'] == pytest.approx(np.hypot(first['error_participants'], first['error_images']))
    assert 'error_images' in first['error_method'] and 'leaves out the noise of the image sample' not in \
        first['error_method']


def test_a_draw_that_counts_each_image_once_gives_the_values_without_weights():
    rng = np.random.default_rng(0)
    cube = rng.normal(size=(30, 3, 7)) + rng.normal(size=(30, 1, 7))
    ones = np.ones((1, 30))
    assert nsd_benchmark._drawn_ceilings(cube, ones)[0] == pytest.approx(np.median(nsd_benchmark._ceilings(cube)))
    a, b = rng.normal(size=(30, 7)), rng.normal(size=(30, 7))
    assert np.allclose(nsd_benchmark._weighted_r(ones, a, b)[0], [np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(7)])
    counts = nsd_benchmark._draw_counts(30)
    assert counts.shape == (100, 30) and (counts.sum(axis=1) == 30).all()
    assert np.array_equal(counts, nsd_benchmark._draw_counts(30))
    rows = np.concatenate([[image] * int(count) for image, count in enumerate(counts[3])]).astype(int)
    assert nsd_benchmark._drawn_ceilings(cube, counts)[3] == np.median(
        across_trial_variance(cube[rows], trials_are='repetition'))       # an image drawn twice is two rows


def test_fold_1_is_the_split_of_the_hosted_sets_bit_for_bit(packaged, monkeypatch):
    five = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    monkeypatch.setattr(nsd_benchmark, '_cuts', lambda stimuli: [stimuli['split'].values == 'test'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)         # one fit: no scene group to average
        one = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    for participant in ('subj01', 'subj02'):
        of_five, of_one = five.attrs['per_vertex'][participant], one.attrs['per_vertex'][participant]
        assert np.array_equal(of_five['r'][0], of_one['r'], equal_nan=True)
        assert np.array_equal(of_five['ceiling'][0], of_one['ceiling'], equal_nan=True)
        rows = of_five['fold'] == 1
        assert list(of_five['stimulus_id'][rows]) == list(of_one['stimulus_id'])
        assert np.array_equal(of_five['prediction'][rows], of_one['prediction'])
        assert np.array_equal(of_five['target'][rows], of_one['target'])
        first, alone = five.attrs['per_participant'][participant], one.attrs['per_participant'][participant]
        assert first['fold_values'][0].hex() == alone['value'].hex()
    assert five.attrs['value_on_the_brainscore_vision_split'].hex() == float(one).hex()


def test_a_scene_group_is_never_on_both_sides_of_its_fit(packaged):
    stimuli = nsd_benchmark.load_stimulus_set('allen2022-nsd', 515)
    cuts = nsd_benchmark._cuts(stimuli)
    assert len(cuts) == 10 and all(np.array_equal(cut, stimuli['fold'].values == k) for k, cut in enumerate(cuts[:5], 1))
    for group, cut in enumerate(cuts[5:], 1):
        assert set(stimuli['scene_group'][cut]) == {group} and group not in set(stimuli['scene_group'][~cut])


def test_the_fit_and_its_penalty_search_see_no_score_image(packaged, monkeypatch):
    def predictions():
        kept = brainscore.score(_model(), _benchmark(packaged, ('subj01',)), check_mem=False)
        kept = kept.attrs['per_vertex']['subj01']
        return dict(zip(kept['stimulus_id'], kept['prediction']))
    before = predictions()
    # Other responses to the score images (rows 45 on) and another model response to one of them.
    by_repetition = np.load(packaged / 'subj01' / 'shared_per_rep.npy')
    by_repetition[45:] = 5 - 3 * by_repetition[45:][::-1].copy()
    np.save(packaged / 'subj01' / 'shared_per_rep.npy', by_repetition)
    monkeypatch.setitem(LATENT, IMAGES[-1], 20 * LATENT[IMAGES[-1]] + 7)
    after = predictions()
    others = IMAGES[45:-1]
    assert len(others) == 14 and not np.allclose(before[IMAGES[-1]], after[IMAGES[-1]])
    assert np.allclose([before[i] for i in others], [after[i] for i in others], atol=1e-4)


def test_a_model_can_name_many_layers_and_a_wide_layer_does_not_outweigh_the_others(packaged):
    score = brainscore.score(_model(cortex=tuple(f'layer{i}' for i in range(30))), _benchmark(packaged, ('subj01',)),
                             check_mem=False)
    assert len(score.attrs['layers']) == 30 and float(score.attrs['raw']) > 0.6


class _SplitExtractor:
    """Layer ``a`` carries latents 0 to 2, layer ``b`` latents 3 to 5, a layer ``noise<k>`` none (a fixed value per
    image)."""

    identifier = 'made-up-nsd-split-extractor'

    def __call__(self, stimuli, layers):
        latent = np.array([LATENT[i] for i in stimuli['stimulus_id']])
        of = {'a': latent[:, :3] @ np.random.default_rng(1).standard_normal((3, 12)),
              'b': latent[:, 3:] @ np.random.default_rng(2).standard_normal((3, 12))}
        for layer in layers:
            if layer.startswith('noise'):
                of[layer] = np.array([np.random.default_rng(zlib.crc32((layer + i).encode())).standard_normal(12)
                                      for i in stimuli['stimulus_id']])
        return NeuroidAssembly(np.concatenate([of[layer] for layer in layers], axis=1), dims=['presentation', 'neuroid'],
                               coords={**{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
                                       'layer': ('neuroid', [layer for layer in layers for _ in range(12)]),
                                       'neuroid_id': ('neuroid', [f'{layer}.{u}' for layer in layers for u in range(12)])})


def _split_signal(root):
    """subj01's responses: the first half of the vertices driven by latents 0 to 2, the second half by 3 to 5."""
    rng = np.random.default_rng(7)
    latent = np.array([LATENT[i] for i in IMAGES])
    signal = np.concatenate([latent[:, :3] @ rng.standard_normal((3, N_VERTICES // 2)),
                             latent[:, 3:] @ rng.standard_normal((3, N_VERTICES // 2))], axis=1)
    np.save(root / 'subj01' / 'shared_per_rep.npy',
            (signal[:, None, :] + 0.6 * rng.standard_normal((N_IMAGES, 3, N_VERTICES))).astype(np.float32))


def _split_model():
    from brainscore.selection import CompositeSelector
    return BrainScoreModel('made-up-nsd-split', extractor={'vision': _SplitExtractor()}, region_layer_map={
        'cortex': CompositeSelector(tuple((layer, None) for layer in ('a', 'b', 'noise1', 'noise2', 'noise3',
                                                                      'noise4')))})


def test_the_banded_fit_beats_one_band_where_layers_explain_different_vertices(packaged, monkeypatch):
    from brainscore.metrics import encoding
    _split_signal(packaged)
    banded = brainscore.score(_split_model(), _benchmark(packaged, ('subj01',)), check_mem=False)
    # One band: only the first draw of the search, the equal weights (today's one-band kernel), each penalty per vertex.
    monkeypatch.setitem(encoding._HIMALAYA_SEARCH, 'n_iter', 1)
    one = brainscore.score(_split_model(), _benchmark(packaged, ('subj01',)), check_mem=False)
    assert float(banded.attrs['raw']) > float(one.attrs['raw']) + 0.05
    assert banded.attrs['fit_search']['n_iter'] == 100 and 'banded ridge' in banded.attrs['fit']
    assert one.attrs['fit_search']['n_iter'] == 1          # the score states the search that ran


def test_a_fixed_seed_gives_equal_values_twice(packaged):
    first, second = (brainscore.score(_model(), _benchmark(packaged, ('subj01',)), check_mem=False) for _ in range(2))
    assert float(first) == float(second)
    for key in ('r', 'prediction'):
        assert np.array_equal(first.attrs['per_vertex']['subj01'][key], second.attrs['per_vertex']['subj01'][key],
                              equal_nan=True)


def test_a_model_with_no_layers_for_cortex_is_not_applicable(packaged):
    score = brainscore.score(_model(cortex=None), _benchmark(packaged), check_mem=False)
    assert np.isnan(float(score))


def test_a_participant_that_lacks_an_image_is_refused(packaged):
    by_repetition = np.load(packaged / 'subj02' / 'shared_per_rep.npy')
    by_repetition[7] = np.nan
    np.save(packaged / 'subj02' / 'shared_per_rep.npy', by_repetition)
    with pytest.raises(ValueError, match='subj02 lacks a repetition'):
        brainscore.score(_model(), _benchmark(packaged), check_mem=False)


def test_the_packaging_z_scores_each_session_and_averages_the_repetitions_that_have_data(tmp_path, monkeypatch):
    import nibabel
    from tests.nsd_stand_in import ORDER, make_source
    shapes, open_memmap = [], np.lib.format.open_memmap
    monkeypatch.setattr(np.lib.format, 'open_memmap',
                        lambda *args, **kwargs: shapes.append(kwargs['shape']) or open_memmap(*args, **kwargs))
    betas = make_source(tmp_path / 'store', nibabel)
    package.main(['--source', str(tmp_path / 'store'), '--out', str(tmp_path / 'out')])
    # a numpy integer in a shape makes a header that numpy 2 cannot read
    assert len(shapes) == 2 and all(type(size) is int for shape in shapes for size in shape), shapes

    z = {key: (value - value.mean(axis=1, keepdims=True)) / value.std(axis=1, keepdims=True)
         for key, value in betas.items()}
    trials = np.concatenate([np.concatenate([z[1, 'lh'], z[1, 'rh']]), np.concatenate([z[2, 'lh'], z[2, 'rh']])],
                            axis=1).T                                              # 12 trials x 6 vertices
    with np.errstate(invalid='ignore'):
        expected = np.array([np.nanmean(trials[ORDER == image], axis=0) for image in (1, 2, 3, 4)])
    folder = tmp_path / 'out' / 'subj01'
    mean = np.load(folder / 'betas_mean.npy')
    assert np.allclose(mean, expected, atol=1e-6) and not np.isnan(mean).any()
    assert list(np.load(folder / 'n_reps.npy')) == [3, 3, 3, 3] and list(np.load(folder / 'nsd_id.npy')) == [10, 11, 12, 13]
    by_repetition = np.load(folder / 'shared_per_rep.npy')
    assert by_repetition.shape == (2, 3, 6) and np.allclose(by_repetition[0, :, 0], trials[ORDER == 1][:, 0], atol=1e-6)
    assert np.isnan(by_repetition[0, 2, 4]) and list(np.load(folder / 'missing.npz')['vertex']) == [4]
    vertices = np.load(tmp_path / 'out' / 'vertices.npz')
    assert list(vertices['region_V4']) == [False, False, True] * 2 and list(vertices['region_IT']) == [False, True, True] * 2
    assert str(vertices['space']) == 'fsaverage' and vertices['Kastner2015_names'][7] == 'seventh'
    assert list(vertices['hemisphere']) == ['lh'] * 3 + ['rh'] * 3 and list(vertices['vertex_index']) == [0, 1, 2] * 2
    assert json.loads((folder / 'done.json').read_text()) == {
        'subject': 1, 'sessions': 2, 'images_shown': 4, 'images_with_3_repetitions': 4,
        'vertices_missing_in_a_session': 1, 'source': package.BETAS.format(subject=1)}


def test_the_loader_keeps_the_vertices_above_the_noise_ceiling(packaged):
    trials = nsd_data.load_trials('subj01', 30.0, root=packaged)
    assert trials.shape == (N_IMAGES * 3, 60) and trials['stimulus_id'].values[0] == 'nsd_00100'
    assert list(trials['repetition'].values[:4]) == [1, 2, 3, 1] and trials['noise_ceiling'].values[0] == pytest.approx(75.0)
    assert nsd_data.load_trials('subj01', root=packaged).shape[1] == N_VERTICES


def test_the_committed_folds_cut_each_form_into_five_equal_folds():
    table = pd.read_csv(nsd_data.FOLDS)
    assert len(table) == 1000 and table['stimulus_id'].is_unique
    for n_images in (515, 1000):
        fold = table[f'fold_{n_images}'].dropna().astype(int)
        assert len(fold) == n_images and list(np.bincount(fold)[1:]) == [n_images // 5] * 5
    assert set(table['scene_group']) == {1, 2, 3, 4, 5}


def test_the_stimulus_set_has_the_folds_and_refuses_a_fold_1_that_is_not_the_test_images(monkeypatch):
    table = pd.read_csv(nsd_data.FOLDS).head(30)
    hosted = pd.DataFrame({'stimulus_id': table['stimulus_id'], 'nsd_id': 0, 'image_path': 'x.png',
                           'split': np.where(table['fold_1000'] == 1, 'test', 'train')})
    monkeypatch.setattr(nsd_data, 'hosted_table', lambda n_images: hosted.copy())
    stimuli = nsd_data.load_stimulus_set(1000)
    assert list(stimuli['fold']) == list(table['fold_1000']) and list(stimuli['scene_group']) == list(table['scene_group'])
    hosted['split'] = 'train'
    with pytest.raises(ValueError, match='fold 1 of the 1000 images is not the test images'):
        nsd_data.load_stimulus_set(1000)


@pytest.mark.parametrize('column, value', [('fold_1000', 6), ('fold_1000', 0), ('fold_1000', np.nan),
                                           ('scene_group', np.nan)])
def test_the_stimulus_set_refuses_an_unknown_or_empty_fold(monkeypatch, tmp_path, column, value):
    table = pd.read_csv(nsd_data.FOLDS).head(30)
    hosted = pd.DataFrame({'stimulus_id': table['stimulus_id'], 'nsd_id': 0, 'image_path': 'x.png',
                           'split': np.where(table['fold_1000'] == 1, 'test', 'train')})
    table.loc[table['fold_1000'] != 1, column] = value         # not fold 1: the test images stay as they are
    table.to_csv(tmp_path / 'folds.csv', index=False)
    monkeypatch.setattr(nsd_data, 'FOLDS', tmp_path / 'folds.csv')
    monkeypatch.setattr(nsd_data, 'hosted_table', lambda n_images: hosted.copy())
    with pytest.raises(ValueError, match=f'{column} of .* images is empty or not 1 to 5'):
        nsd_data.load_stimulus_set(1000)


def test_the_ceiling_is_the_reliability_of_the_mean_of_three_and_uses_the_images_a_vertex_has():
    rng = np.random.default_rng(0)
    signal = rng.standard_normal((2000, 1, 3))
    by_repetition = signal + np.array([0.0, 1.0, 1.0]) * rng.standard_normal((2000, 3, 3))   # vertex 0: no noise
    by_repetition[:500, 1, 2] = np.nan
    ceilings = nsd_benchmark._ceilings(by_repetition)
    # signal variance 1, noise variance 1: the mean of three has the reliability 0.75
    assert ceilings[0] == pytest.approx(1.0) and ceilings[1] == pytest.approx(0.75, abs=0.03)
    assert ceilings[2] == across_trial_variance(by_repetition[500:, :, 2], trials_are='repetition')   # its complete images
    assert {key: ceilings.attrs[key] for key in ('status', 'estimator', 'trials')} == {
        'status': 'unbiased', 'estimator': 'across_trial_variance', 'trials': 'repetition'}
    whole = np.nan_to_num(by_repetition)
    assert np.array_equal(ceilings[:2], nsd_benchmark._ceilings(whole)[:2])      # a gap of one vertex moves no other
    opposed = np.stack([signal[:, 0], -signal[:, 0], rng.standard_normal((2000, 3))], axis=1)
    assert (nsd_benchmark._ceilings(opposed) == 0).all()                         # no agreement: 0
    two = by_repetition.copy()
    two[:, 2, 1] = np.nan                                                    # vertex 1 has no third repetition
    assert np.isnan(nsd_benchmark._ceilings(two)[1]) and np.isfinite(nsd_benchmark._ceilings(two)[[0, 2]]).all()


def test_a_negative_median_r_gives_a_negative_value_and_a_missing_test_response_is_not_scored():
    class Stand:
        from brainscore.benchmarks import not_estimated
        ceiling, version = not_estimated('a stand-in reference'), 1
    r = np.array([-0.3, -0.2, -0.4, np.nan])
    value, median_r, ceiling, facts = nsd_benchmark._value_of_one_fit(
        Stand(), r, Score([0.5, 0.0, 0.5, 0.5], dims=['unit'], attrs={'status': 'unbiased'}), np.ones(4, dtype=bool))
    assert float(ceiling) == 0.5 and ceiling.attrs == {'status': 'unbiased'}
    assert median_r == pytest.approx(-0.3) and value == pytest.approx(-0.09 / 0.5)
    # each vertex by its own ceiling: the vertex with a ceiling of 0 has no value
    assert facts['median_of_vertex_values'] == pytest.approx(np.median([-0.09 / 0.5, -0.16 / 0.5]))
    assert facts['n_vertices_with_own_ceiling'] == 2
    a, b = np.arange(10.0)[:, None] * np.ones((1, 2)), np.arange(10.0)[:, None] * np.array([[1.0, -1.0]])
    a[:4, 1] = np.nan
    assert list(nsd_benchmark._pearson_over_rows_with_data(a, b)) == pytest.approx([1.0, -1.0])


def test_a_download_with_another_sha1_than_recorded_is_removed_and_refused(tmp_path, monkeypatch):
    import io
    key = package.BETAS.format(subject=1) + 'lh.ncsnr.mgh'
    assert len(package._recorded()) == 601 and len(package._recorded()[key]) == 40

    class Response(io.BytesIO):
        status = 200
    import urllib.request
    monkeypatch.setattr(urllib.request, 'urlopen', lambda request, timeout=None: Response(b'not the file'))
    with pytest.raises(OSError, match='does not have the sha1 recorded'):
        package.fetch(tmp_path, key)
    assert not list(tmp_path.rglob('*.mgh*'))
    with pytest.raises(KeyError, match='has no sha1'):
        package.fetch(tmp_path, 'nsddata/a_file_that_is_not_recorded')


class _OneEvent(Subject):
    """A subject that answers the whole response in one event, as a legacy model does: it ignores the parts."""

    identifier = 'made-up-nsd'
    in_channels, out_channels, required_channels = frozenset({'vision:image'}), frozenset({'neural:cortex'}), frozenset()

    def __init__(self, model):
        self.model = model

    def participate(self, session):
        from brainscore_core.streaming_helpers import neural_response
        from brainscore_core.session_drivers import drive_neural_session
        drive_neural_session(self, session, channel_runner=lambda stimuli, *_: {
            'neural:cortex': neural_response(self.model, stimuli, ['neural:cortex'])})

    def reset(self):
        pass


def _parts_benchmark(root, participants=('subj01', 'subj02')):
    return Allen2022Cortex(participants, identifier='Allen2022-fMRI-nsd-cortex-shared515', root=root, layers_per_pass=1)


def _whole_and_parts(packaged, subject):
    """The score of ``subject`` with the response in parts and whole (the registered default)."""
    parts = brainscore.score(subject(), _parts_benchmark(packaged), check_mem=False)
    whole = brainscore.score(subject(), _benchmark(packaged), check_mem=False)
    return parts, whole


def _equal_bit_for_bit(first, second):
    assert float(first).hex() == float(second).hex()
    for participant, kept in first.attrs['per_vertex'].items():
        for key in ('r', 'prediction', 'target', 'ceiling'):
            assert np.array_equal(kept[key], second.attrs['per_vertex'][participant][key], equal_nan=True), key
    assert first.attrs['per_participant'] == second.attrs['per_participant']
    assert first.attrs['layers'] == second.attrs['layers']


def test_the_response_in_parts_gives_the_value_r_and_prediction_of_the_whole_response(packaged):
    calls = []
    original = _Extractor.__call__
    _Extractor.__call__ = lambda self, stimuli, layers: calls.append(list(layers)) or original(self, stimuli, layers)
    try:
        parts, whole = _whole_and_parts(packaged, lambda: _model(cortex=('early', 'middle', 'late')))
    finally:
        _Extractor.__call__ = original
    _equal_bit_for_bit(parts, whole)
    assert calls == [['early'], ['middle'], ['late'], ['early', 'middle', 'late']]    # parts: one pass per layer
    assert parts.attrs['layers_per_pass'] == 1 and parts.attrs['neuroid_parts'] == 3
    assert 'layers_per_pass' not in whole.attrs


def test_a_subject_that_answers_in_one_event_gives_the_same_values(packaged):
    parts, whole = _whole_and_parts(packaged, lambda: _OneEvent(_model()))
    _equal_bit_for_bit(parts, whole)
    assert parts.attrs['neuroid_parts'] == 1
    with_parts = brainscore.score(_model(), _parts_benchmark(packaged), check_mem=False)
    _equal_bit_for_bit(parts, with_parts)


def test_the_memory_check_takes_the_largest_part(packaged):
    from brainscore_core.memory import _probe_feature_dim
    assert _benchmark(packaged).execution_plan.layers_per_pass is None       # registered: the whole response
    benchmark = _parts_benchmark(packaged)
    plan = benchmark.execution_plan
    assert plan.layers_per_pass == 1 and plan.part_copy_bytes == 16 and plan.metric_feature_width == 515
    original = nsd_benchmark.load_dataset
    nsd_benchmark.load_dataset = lambda name, *args, **kwargs: (
        original(name, *args, **kwargs) if name == 'allen2022-nsd-noise-ceiling'
        else pytest.fail('the memory check read the responses'))
    try:
        assert benchmark.execution_plan.n_targets == 60                                     # the reliable vertices
        assert Allen2022Cortex(identifier='x', root=packaged, all_vertices=True,
                               participants=('subj01',)).execution_plan.n_targets == N_VERTICES
    finally:
        nsd_benchmark.load_dataset = original
    probe = lambda per_pass: _probe_feature_dim(_model(), benchmark, None, probe_stimuli=plan.probe_stimuli,
                                                layers_per_pass=per_pass)
    assert probe(1) == (12, 'cortex') and probe(None) == (24, 'cortex')
    assert np.isfinite(float(brainscore.score(_model(), benchmark, check_mem=True)))


def test_a_pair_that_is_not_compatible_is_not_applicable_before_any_pass(packaged):
    calls = []
    original = _Extractor.__call__
    _Extractor.__call__ = lambda self, stimuli, layers: calls.append(layers) or original(self, stimuli, layers)
    try:
        score = brainscore.score(_model(cortex=None), _benchmark(packaged), check_mem=True)
    finally:
        _Extractor.__call__ = original
    assert np.isnan(float(score)) and calls == []


# The form with each participant's own images (stand-in data: 20 shared images, 40 own per participant).

N_SHARED = 20


@pytest.fixture
def packaged_own(tmp_path, monkeypatch):
    root = tmp_path / 'packaged-own'
    tables = {}
    for seed, name in enumerate(('subj01', 'subj02')):
        rng = np.random.default_rng(10 + seed)
        own = IMAGES[N_SHARED:] if seed == 0 else IMAGES[N_SHARED:][::-1]
        images = IMAGES[:N_SHARED] + list(own)
        weights = rng.standard_normal((N_LATENT, N_VERTICES))
        signal = np.array([LATENT[i] for i in images]) @ weights
        by_repetition = signal[:, None, :] + 0.6 * rng.standard_normal((len(images), 3, N_VERTICES))
        folder = root / name
        folder.mkdir(parents=True)
        np.save(folder / 'shared_per_rep.npy', by_repetition[:N_SHARED].astype(np.float32))
        np.save(folder / 'betas_mean.npy', by_repetition.mean(axis=1).astype(np.float32))
        np.save(folder / 'n_reps.npy', np.full(len(images), 3, dtype=np.int8))
        np.save(folder / 'ncsnr.npy', np.where(RELIABLE, 1.0, 0.1).astype(np.float32))
        np.save(folder / 'nsd_id.npy', np.array([NSD_IDS[IMAGES.index(i)] for i in images], dtype=np.int32))
        (folder / 'done.json').write_text(json.dumps({'subject': name}))
        table = pd.DataFrame({'stimulus_id': images, 'nsd_id': [NSD_IDS[IMAGES.index(i)] for i in images],
                              'image_path': [str(tmp_path / f'{i}.png') for i in images],
                              'split': ['test'] * N_SHARED + ['train'] * len(own)})
        stimuli = StimulusSet(table)
        stimuli.identifier = f'made-up-own-{name}'
        stimuli.stimulus_paths = dict(zip(table['stimulus_id'], table['image_path']))
        tables[name] = stimuli
    np.savez(root / 'vertices.npz', hemisphere=np.repeat(['lh', 'rh'], N_VERTICES // 2),
             vertex_index=np.tile(np.arange(N_VERTICES // 2), 2), HCP_MMP1=np.arange(1, N_VERTICES + 1), **ATLASES)
    monkeypatch.setattr(nsd_benchmark, 'load_stimulus_set', lambda name, participant, root=None: tables[participant])
    return root


def _own(root, **options):
    return nsd_benchmark.Allen2022CortexOwnImages(('subj01', 'subj02'), identifier='Allen2022-fMRI-nsd-cortex-full',
                                                  root=root, **options)


def test_the_own_images_form_fits_on_own_images_and_scores_the_shared_ones(packaged_own):
    score = brainscore.score(_model(), _own(packaged_own, layers_per_pass=None), check_mem=False)
    facts = score.attrs['per_participant']
    assert score.attrs['participants'] == ['subj01', 'subj02'] and 0.8 < float(score) < 1.2
    assert facts['subj01']['n_images_fitted'] == 40 and facts['subj01']['n_images_scored'] == N_SHARED
    kept = facts['subj02']['per_vertex']
    assert kept['prediction'].shape == (N_SHARED, 60) and list(kept['stimulus_id']) == IMAGES[:N_SHARED]
    assert 'own images' in score.attrs['split'] and 'per_vertex' not in score.attrs
    assert 'blocks of units' in score.attrs['differs_from_the_shared_forms']
    assert 'kept in float32' in score.attrs['fit']        # the products of about 10,000 images (owner, 2026-12-08)
    assert kept['r'].shape == (60,) and 'fold_values' not in score.attrs and 'fold' not in kept     # one fit
    for of in facts.values():           # the region values of the one fit, per participant only
        assert sum(of['n_vertices_by_region'].values()) == 60 and np.isfinite(list(of['region_values'].values())).all()
    assert 'region_values' not in score.attrs and 'per participant only' in score.attrs['regions']
    assert list(score.attrs['unit_scores']['fold'].values) == ['all']          # one fit: one fold
    assert region_score(score) == float(score)                  # the number from the table, to the bit
    for participant, of in facts.items():       # a region of one participant: the same rule on fewer vertices
        for name, value in of['region_values'].items():
            assert region_score(score, {'participant': participant, 'region': name}) == value, (participant, name)


@pytest.mark.parametrize('layers_per_pass', [None, 'memory'])
def test_the_own_images_form_maps_the_cortex_areas_and_keeps_its_value(packaged_own, layers_per_pass):
    model = lambda: _model(cortex=('early', 'middle', 'late'))
    plain = brainscore.score(model(), _own(packaged_own, layers_per_pass=layers_per_pass), check_mem=False)
    in_map = _without_an_area(packaged_own)
    masked = brainscore.score(model(), _own(packaged_own, layers_per_pass=layers_per_pass, all_vertices=True),
                              check_mem=False)
    assert float(masked).hex() == float(plain).hex()
    assert 'HCP_MMP1 label above 0' in masked.attrs['surface_map']
    for participant in ('subj01', 'subj02'):
        facts, before = (s.attrs['per_participant'][participant] for s in (masked, plain))
        some, selected = facts['per_vertex'], facts['per_vertex']['selected']
        assert list(some['vertex']) == list(in_map) and list(some['vertex'][selected]) == list(np.flatnonzero(RELIABLE))
        assert facts['n_vertices_in_map'] == len(in_map) and facts['n_vertices_selected_outside_cortex'] == 1
        assert np.array_equal(some['r'][selected], before['per_vertex']['r'])
        assert np.array_equal(some['ceiling'][selected], before['per_vertex']['ceiling'])
        for key in ('prediction', 'target'):
            assert np.array_equal(some[key][:, selected], before['per_vertex'][key]), key
        for key in ('value', 'median_r', 'ceiling', 'n_vertices_scored'):
            assert facts[key] == before[key], key


@pytest.mark.parametrize('form', ['shared', 'own'])
def test_data_packaged_without_the_cortex_label_scores_as_before_and_the_map_names_the_remedy(request, form):
    root = request.getfixturevalue('packaged' if form == 'shared' else 'packaged_own')
    benchmark = (lambda **options: _benchmark(root, **options)) if form == 'shared' else (
        lambda **options: _own(root, layers_per_pass=None, **options))
    with_label = brainscore.score(_model(), benchmark(), check_mem=False)
    np.savez(root / 'vertices.npz', **{key: value for key, value in np.load(root / 'vertices.npz').items()
                                       if key != 'HCP_MMP1'})
    without = brainscore.score(_model(), benchmark(), check_mem=False)
    assert float(without).hex() == float(with_label).hex()
    first, second = ((s.attrs['per_vertex'] if form == 'shared' else
                      {p: f['per_vertex'] for p, f in s.attrs['per_participant'].items()}) for s in (without, with_label))
    for participant, kept in first.items():
        for key, value in kept.items():
            assert np.array_equal(value, second[participant][key]), key
    for check_mem in (False, True):
        with pytest.raises(ValueError, match="no HCP_MMP1 label.*package_data\\('allen2022-nsd'"):
            brainscore.score(_model(), benchmark(all_vertices=True), check_mem=check_mem)


def test_the_own_images_form_gives_the_same_values_in_parts_and_whole(packaged_own):
    model = lambda: _model(cortex=('early', 'middle', 'late'))
    scores = [brainscore.score(model(), _own(packaged_own, layers_per_pass=per_pass), check_mem=False)
              for per_pass in (None, 1, 'memory')]
    for other in scores[1:]:
        assert float(other).hex() == float(scores[0]).hex()
        for name in ('subj01', 'subj02'):
            first, second = (s.attrs['per_participant'][name]['per_vertex'] for s in (scores[0], other))
            assert np.array_equal(first['r'], second['r']) and np.array_equal(first['prediction'], second['prediction'])
    assert scores[1].attrs['neuroid_parts'] == 3


def _judged(monkeypatch, available, refuse_above=None):
    """The host memory set to ``available`` bytes; the memory check of core records each count it judges."""
    import brainscore_core.memory as memory
    judged = []

    def check(subject, benchmark, feature_dim=None):
        judged.append((benchmark.execution_plan.layers_per_pass, feature_dim))
        if refuse_above is not None and benchmark.execution_plan.layers_per_pass > refuse_above:
            raise memory.MemoryError('made-up refusal')     # the error class of core
        return 'estimated'
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: available)
    monkeypatch.setattr(memory, 'check_memory', check)
    return judged


def test_the_count_keeps_a_reserve_and_the_memory_check_judges_it(packaged_own, monkeypatch):
    # 60 rows x 12 units x 4 B: a layer held twice is 5,760 B; with 9,072 B free, 70 percent holds one layer
    # (a choice with no reserve and a factor 1.5 took two). One layer is the plan score() judges before the run.
    judged = _judged(monkeypatch, 9_072)
    score = brainscore.score(_model(cortex=('early', 'middle', 'late')), _own(packaged_own), check_mem=False)
    assert judged == [] and score.attrs['layers_per_pass'] == 1 and score.attrs['neuroid_parts'] == 3     # 1: judged by score()


def test_the_count_is_chosen_once_and_the_score_states_only_the_run(packaged_own, monkeypatch):
    judged = _judged(monkeypatch, 10 ** 12)
    score = brainscore.score(_model(cortex=('early', 'middle', 'late')), _own(packaged_own), check_mem=False)
    (count, width), = judged                       # one choice for the two participants
    assert count == 3 and width == 12 * count         # at most the three layers
    assert score.attrs['layers_per_pass'] == count and score.attrs['neuroid_parts'] == 1     # no probe session


def test_a_count_the_memory_check_refuses_is_lowered(packaged_own, monkeypatch):
    judged = _judged(monkeypatch, 10 ** 12, refuse_above=1)
    score = brainscore.score(_model(cortex=('early', 'middle', 'late')), _own(packaged_own), check_mem=False)
    assert judged == [(3, 36), (2, 24)] and score.attrs['layers_per_pass'] == 1


@pytest.mark.parametrize('fault', ['two repetitions', 'no response', 'shared and own'])
def test_an_own_image_without_its_responses_is_refused(packaged_own, monkeypatch, fault):
    folder = packaged_own / 'subj01'
    if fault == 'two repetitions':
        repetitions = np.load(folder / 'n_reps.npy')
        repetitions[N_SHARED + 3] = 2
        np.save(folder / 'n_reps.npy', repetitions)
    elif fault == 'no response':
        means = np.load(folder / 'betas_mean.npy')
        means[N_SHARED + 3] = np.nan
        np.save(folder / 'betas_mean.npy', means)
    else:
        table = nsd_benchmark.load_stimulus_set('allen2022-nsd-images', 'subj01')
        table.loc[N_SHARED + 3, 'stimulus_id'] = table.loc[0, 'stimulus_id']
    with pytest.raises(ValueError, match='three times with a response|both an own'):
        brainscore.score(_model(), _own(packaged_own, layers_per_pass=None), check_mem=False)


def test_the_own_images_form_states_its_plan_and_reads_no_response_for_it(packaged_own):
    benchmark = _own(packaged_own)
    plan = benchmark.execution_plan
    assert plan.layers_per_pass == 1 and plan.metric_feature_width == 10_000 and benchmark.execution_plan.n_targets == 60


def test_the_image_means_name_each_vertex_as_the_trials_do(packaged_own):
    from brainscore import load_dataset
    means = load_dataset('allen2022-nsd-means', 'subj01', 30.0, root=packaged_own)
    trials = load_dataset('allen2022-nsd', 'subj01', 30.0, root=packaged_own)
    assert list(means['neuroid_id'].values) == list(trials['neuroid_id'].values)


def _without_himalaya(monkeypatch):
    """The plan without the arrays of himalaya (the test below counts them)."""
    monkeypatch.setattr(nsd_benchmark, 'banded_ridge_bytes', lambda *args, **kwargs: 0)


@pytest.mark.parametrize('form', ['shared', 'own'])
def test_the_plan_counts_the_arrays_of_himalaya_on_the_host(request, form, monkeypatch):
    from brainscore.metrics import encoding
    root = request.getfixturevalue('packaged' if form == 'shared' else 'packaged_own')
    plan = lambda: (_benchmark(root) if form == 'shared' else _own(root)).execution_plan.data_bytes
    alphas = len(nsd_benchmark.ALPHA_GRID)
    of_himalaya = lambda: (encoding.banded_ridge_bytes(48, 12, 40, alphas, 60) if form == 'shared'   # 60 images
                           else encoding.banded_ridge_bytes(9_000, 1_000, 40, alphas, 60, itemsize=4))
    counted = {}
    for backend in ('torch_cuda', 'numpy'):
        monkeypatch.setattr(encoding, '_himalaya_backend', lambda backend=backend: backend)
        counted[backend] = plan(), of_himalaya()
    assert counted['numpy'][0] - counted['torch_cuda'][0] == counted['numpy'][1] - counted['torch_cuda'][1]
    assert counted['numpy'][1] > counted['torch_cuda'][1] > 0      # with CUDA, the arrays it keeps on the host


def test_the_plan_states_the_data_of_the_participants(packaged, monkeypatch):
    _without_himalaya(monkeypatch)
    plan = _benchmark(packaged).execution_plan     # 2 participants, the 515 images, 60 reliable vertices; the products of
                                                   # the 60 made-up images of the stimulus set
    assert plan.data_bytes == 2 * 515 * 60 * (3 * 4 + 1) + nsd_benchmark._kept_products(N_IMAGES) + 2 * 60 * (
        40 * 4 + 5 * 2) and plan.part_copy_bytes == 16       # the band weights and the image counts of each vertex
    # 40 layers of products in float64: kept, each participant's rows and the scaled kernels of one fit
    assert nsd_benchmark._kept_products(515) == 3 * 40 * 515 ** 2 * 8
    reading, draws = 3 * 1000 * 4 + 3 * 515 * 4, 4 * 515 * 4 + nsd_benchmark._draw_bytes(515)
    assert plan.data_peak_bytes == plan.data_bytes + 60 * max(reading, draws)


@pytest.mark.parametrize('n_images', [515, 1000])
def test_the_plan_bounds_the_arrays_of_the_image_bootstrap(n_images):
    import tracemalloc
    vertices, rows = 4000, np.arange(n_images) < n_images // nsd_benchmark.N_FOLDS       # the images of one fold
    cube = np.random.default_rng(0).standard_normal((n_images, 3, vertices)).astype(np.float32)
    counts = nsd_benchmark._draw_counts(n_images)
    peaks = []
    for step in (lambda: nsd_benchmark._drawn_ceilings(cube[rows], counts[:, rows]),
                 lambda: nsd_benchmark._weighted_r(counts[:, rows], cube[rows, 0], cube[rows, 1])):
        tracemalloc.start()
        try:
            step()
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    assert max(peaks) <= nsd_benchmark._draw_bytes(n_images) * vertices


def test_the_plan_of_the_map_holds_the_vertices_of_the_map_and_reads_every_vertex(packaged, monkeypatch):
    _without_himalaya(monkeypatch)
    in_map = _without_an_area(packaged)
    benchmark = _benchmark(packaged, all_vertices=True)
    plan = benchmark.execution_plan
    assert plan.n_targets == len(in_map)
    assert plan.data_bytes == (515 * (3 * 4 + 1) + 40 * 4 + 5 * 2) * 2 * len(in_map) + nsd_benchmark._kept_products(N_IMAGES)
    assert plan.data_peak_bytes >= plan.data_bytes + 3 * 1000 * N_VERTICES * 4          # the repetitions read


def test_the_own_images_plan_states_one_participant_and_the_work_block(packaged_own, monkeypatch):
    _without_himalaya(monkeypatch)
    own = _own(packaged_own).execution_plan                  # one participant at a time, 10,000 images
    products = nsd_benchmark._kept_products(10_000, own=True)
    assert own.data_bytes == 10_000 * (60 * 4 + nsd_benchmark.COLUMN_BLOCK * 16) + products + 2 * 60 * (40 * 4 + 2)
    assert products == 2 * 40 * 10_000 ** 2 * 4         # float32 kernels: kept and the scaled kernels of the fit
    assert own.part_copy_bytes is None


def test_the_plan_reads_the_noise_ceiling_files_once(packaged, monkeypatch):
    reads = []
    original = nsd_benchmark.load_dataset
    monkeypatch.setattr(nsd_benchmark, 'load_dataset', lambda name, *args, **kwargs: (
        reads.append(name), original(name, *args, **kwargs))[1])
    benchmark = _benchmark(packaged)
    benchmark.execution_plan
    benchmark.execution_plan
    assert reads.count('allen2022-nsd-noise-ceiling') == 2           # one per participant, for both plan reads


# Units of one model with very different scales: the benchmark applies no scale to them (owner, 2026-12-08).

class _UnitsExtractor:
    """A made-up model of named units: ``'<layer>:<kind>'``. Kind ``signal<k>`` is the latent feature k of the image,
    ``loud`` has a variance 10,000 times larger and no signal, ``noise<k>`` has the variance of a latent feature and
    no signal, ``constant`` is the same on every image, ``flat`` differs only by a few float32 roundings."""

    identifier = 'made-up-nsd-units'

    def __init__(self, units):
        self.units = units

    def __call__(self, stimuli, layers):
        units = [unit for unit in self.units if unit.split(':')[0] in layers]
        rows = []
        for image in stimuli['stimulus_id']:
            noise = np.random.default_rng(zlib.crc32(image.encode())).standard_normal(2 + N_NOISE)
            kinds = {'loud': 100 * noise[0], 'constant': 5.0, 'flat': 5.0 + 2e-6 * noise[1],
                     **{f'signal{k}': LATENT[image][k] for k in range(N_LATENT)},
                     **{f'noise{k}': noise[2 + k] for k in range(N_NOISE)}}
            rows.append([kinds[unit.split(':')[1]] for unit in units])
        return NeuroidAssembly(np.array(rows, dtype=np.float32), dims=['presentation', 'neuroid'], coords={
            **{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
            'layer': ('neuroid', [unit.split(':')[0] for unit in units]),
            'neuroid_id': ('neuroid', [f'{unit}.{index}' for index, unit in enumerate(units)])})


# Two units of one layer carry two latent features under a loud unit; another layer carries the other four among
# units with no signal: the one penalty of the fit must hold these back, and it also holds back the two units that
# the loud unit makes small (the case of the large ViT models).
N_NOISE = 40
LOUD = ('block:signal0', 'block:signal1', 'block:loud') + tuple(f'other:signal{k}' for k in range(2, N_LATENT)) + tuple(
    f'other:noise{k}' for k in range(N_NOISE))


def _units_model(units=LOUD):
    from brainscore.selection import CompositeSelector
    layers = tuple(dict.fromkeys(unit.split(':')[0] for unit in units))
    return BrainScoreModel('made-up-nsd-units', extractor={'vision': _UnitsExtractor(units)},
                           region_layer_map={'cortex': CompositeSelector(tuple((layer, None) for layer in layers))})


def test_the_score_states_its_fit_with_no_unit_scale_and_the_limits_of_the_search(packaged):
    score = brainscore.score(_units_model(), _benchmark(packaged), check_mem=False)
    assert score.attrs['fit'] == nsd_benchmark.STATED['fit'] and 'unit_scale' not in score.attrs
    for facts in score.attrs['per_participant'].values():       # what the search chose, the mean of the 5 folds
        assert 0 <= facts['penalty_at_lowest'] <= 1 and 0 <= facts['penalty_at_highest'] <= 1
        assert list(facts['band_weights']) == ['block', 'other'] and sum(facts['band_weights'].values()) == \
            pytest.approx(1.0)
    assert 'penalty_at_highest' in score.attrs['fit_choice']
    assert 'not stable at 100 draws' in score.attrs['fit_limits']
    with pytest.raises(TypeError, match='unit_scale'):
        _benchmark(packaged, unit_scale='range')


def test_the_standard_form_keeps_the_value_of_this_case(packaged):
    # The value of this synthetic case with the banded ridge of himalaya (numpy backend, on the Mac), the ceiling from
    # the variance across the repetitions. The tolerance only allows the rounding of another machine.
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert float(score) == pytest.approx(0.9999228812170486, rel=1e-9)


def test_the_fit_keeps_the_signal_under_a_loud_unit_with_no_unit_scale(packaged):
    # Every unit in one layer: the band weights can lower a loud layer, not a loud unit inside a layer; the penalty
    # chosen per vertex down to 1e-4 keeps the signal (measured 2026-12-08: raw 0.912 with the loud unit).
    one_layer = tuple('block:' + unit.split(':')[1] for unit in LOUD)
    loud = brainscore.score(_units_model(one_layer), _benchmark(packaged), check_mem=False)
    quiet = brainscore.score(_units_model(tuple(u for u in one_layer if u != 'block:loud')), _benchmark(packaged),
                             check_mem=False)
    assert float(loud.attrs['raw']) == pytest.approx(float(quiet.attrs['raw']), abs=0.05)


def test_a_constant_unit_and_one_constant_to_rounding_add_nothing(packaged):
    without = brainscore.score(_units_model(LOUD), _benchmark(packaged), check_mem=False)
    with_constant = brainscore.score(_units_model(LOUD[:1] + ('block:constant', 'block:flat') + LOUD[1:]),
                                     _benchmark(packaged), check_mem=False)
    assert float(with_constant) == pytest.approx(float(without), rel=1e-6)


def test_the_products_hold_no_more_memory_than_the_plan_counts(packaged):
    import tracemalloc
    from brainscore.metrics.encoding import layer_products
    rows, units = 100, 20000
    features = np.random.default_rng(3).standard_normal((rows, units)).astype(np.float32)
    add, _ = layer_products(rows, centre=np.arange(rows) % 5 != 0)
    tracemalloc.start()
    add(features, np.array(['layer'] * units), np.arange(rows))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak <= rows * units * _benchmark(packaged).execution_plan.part_copy_bytes


def _region_by_hand(vertex: int) -> str:
    """The region of a vertex of the made-up atlases, by the rules of regions.csv written out."""
    k, s = KASTNER[vertex], STREAMS[vertex]
    if k in (1, 2, 3, 4, 5, 6, 7):
        return {1: 'V1', 2: 'V1', 3: 'V2', 4: 'V2', 5: 'V3', 6: 'V3', 7: 'V4'}[k]
    if s == 5:
        return 'IT'
    return 'dorsal_lateral' if s in (3, 4, 6, 7) or 12 <= k <= 24 else 'other'


def test_each_region_value_is_the_function_of_the_value_on_the_vertices_of_the_region(packaged):
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    of_participants = []
    for participant, kept in score.attrs['per_vertex'].items():
        region = np.array([_region_by_hand(v) for v in kept['vertex']])
        expected, raw = {}, {}
        for name in nsd_benchmark.REGIONS:
            values, medians = [], []
            for fold in range(5):
                r, c = kept['r'][fold][region == name], kept['ceiling'][fold][region == name]
                m = float(np.median(r[np.isfinite(r) & np.isfinite(c)]))      # r is float32; the value is a float64
                values.append(np.sign(m) * m ** 2 / np.median(c[np.isfinite(r) & np.isfinite(c)]))
                medians.append(m)
            expected[name], raw[name] = np.mean(values), np.mean(medians)
        facts = score.attrs['per_participant'][participant]
        assert facts['region_values'] == pytest.approx(expected, rel=1e-12)
        assert facts['region_median_r'] == pytest.approx(raw, rel=1e-6)        # r is float32; the test's median too
        assert facts['n_vertices_by_region'] == {name: int((region == name).sum()) for name in nsd_benchmark.REGIONS}
        of_participants.append(facts)
    for key in ('region_values', 'region_median_r'):
        assert score.attrs[key] == pytest.approx(
            {name: np.mean([of[key][name] for of in of_participants]) for name in nsd_benchmark.REGIONS}, rel=1e-12)
    assert 'brainscore_vision Allen2022 surface benchmarks' in score.attrs['regions']
    # the made-up participants have 60 selected vertices: each region states its value and the note of few vertices
    assert all(f'fewer than {nsd_benchmark.FEW_REGION_VERTICES}' in facts['region_notes'][name]
               for name in nsd_benchmark.REGIONS)


def test_a_region_with_enough_vertices_has_no_note(packaged, monkeypatch):
    monkeypatch.setattr(nsd_benchmark, 'FEW_REGION_VERTICES', 3)
    score = brainscore.score(_model(), _benchmark(packaged, ('subj01',)), check_mem=False)
    facts = score.attrs['per_participant']['subj01']
    assert min(facts['n_vertices_by_region'].values()) >= 3 and 'region_notes' not in facts


@pytest.mark.parametrize('all_vertices', [False, True])
def test_the_regions_partition_the_selected_vertices(packaged, all_vertices):
    _without_an_area(packaged)          # a selected vertex in no HCP_MMP1 area keeps its region
    score = brainscore.score(_model(), _benchmark(packaged, all_vertices=all_vertices), check_mem=False)
    for facts in score.attrs['per_participant'].values():
        counts = facts['n_vertices_by_region']
        assert list(counts) == list(nsd_benchmark.REGIONS) and min(counts.values()) > 0
        assert sum(counts.values()) == facts['n_vertices_selected'] == int(RELIABLE.sum())
    table = pd.read_csv(nsd_benchmark.REGIONS_TABLE)
    assert set(table['region']) == set(nsd_benchmark.REGIONS) - {'other'}
    assert not table.duplicated(['atlas', 'label']).any()          # each label in one row: one region
    names = dict(np.load(packaged / 'vertices.npz'))
    names['streams_names'] = names['streams_names'][::-1]
    np.savez(packaged / 'vertices.npz', **names)
    with pytest.raises(ValueError, match="is '[A-Za-z]+' in vertices.npz, not '.*not the one of the table"):
        brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    del names['streams_names']          # labels without their names: nothing to check them by
    np.savez(packaged / 'vertices.npz', **names)
    with pytest.raises(ValueError, match='without their names'):
        brainscore.score(_model(), _benchmark(packaged), check_mem=False)


def test_a_region_without_vertices_has_no_value_and_the_reason(packaged):
    np.savez(packaged / 'vertices.npz', **{**np.load(packaged / 'vertices.npz'), 'streams': np.zeros(N_VERTICES, int)})
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    facts = score.attrs['per_participant']['subj01']
    assert facts['n_vertices_by_region']['IT'] == 0 and np.isnan(facts['region_values']['IT'])
    assert 'no vertex' in facts['region_notes']['IT'] and np.isnan(score.attrs['region_values']['IT'])
    assert np.isnan(facts['region_median_r']['IT'])
    assert np.isfinite(score.attrs['region_values']['V1'])


def test_the_region_values_change_no_value_bit_for_bit(packaged):
    with_regions = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    np.savez(packaged / 'vertices.npz', **{key: value for key, value in np.load(packaged / 'vertices.npz').items()
                                           if key not in ATLASES})
    without = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert float(without).hex() == float(with_regions).hex()
    assert 'region_values' in with_regions.attrs and 'region_values' not in without.attrs
    assert 'no region values' in without.attrs['regions']
    for key in ('raw', 'ceiling'):
        assert float(without.attrs[key]).hex() == float(with_regions.attrs[key]).hex()
    for key in ('fold_values', 'scene_group_values', 'error', 'error_participants', 'error_images'):
        assert without.attrs[key] == with_regions.attrs[key], key
    for participant, facts in without.attrs['per_participant'].items():
        assert 'region_values' not in facts
        assert facts == {key: value for key, value in with_regions.attrs['per_participant'][participant].items()
                         if key not in ('region_values', 'region_median_r', 'n_vertices_by_region',
                                        'region_band_weights', 'n_vertices_significant_by_region',
                                        'region_share_significant', 'region_notes')}
        for key, value in without.attrs['per_vertex'][participant].items():
            assert np.array_equal(value, with_regions.attrs['per_vertex'][participant][key]), key


@pytest.mark.parametrize('all_vertices', [False, True])
def test_the_band_weights_of_each_vertex_keep_the_value_raw_ceiling_and_r_bit_for_bit(packaged, all_vertices,
                                                                                    monkeypatch):
    # The same run with the fit of before (no weights per target asked; made-up weights given to the rest): every
    # value of the score is equal bit for bit. A pin of r across machines would not hold: the r of the made-up case
    # differs in its last bits between the Mac and the ubuntu runner.
    with_weights = brainscore.score(_model(), _benchmark(packaged, all_vertices=all_vertices), check_mem=False)
    fit = nsd_benchmark.banded_ridge

    def as_before(*args, target_weights=False, **options):
        held, chosen = fit(*args, **options)
        return held, {**chosen, 'target_band_weights': np.zeros((2, held.shape[1]), np.float32)}
    monkeypatch.setattr(nsd_benchmark, 'banded_ridge', as_before)
    before = brainscore.score(_model(), _benchmark(packaged, all_vertices=all_vertices), check_mem=False)
    for key in ('raw', 'ceiling', 'error', 'error_participants', 'error_images'):
        assert float(before.attrs[key]).hex() == float(with_weights.attrs[key]).hex(), key
    assert float(before).hex() == float(with_weights).hex()
    assert before.attrs['fold_values'] == with_weights.attrs['fold_values']
    for participant, kept in before.attrs['per_vertex'].items():
        for key in ('r', 'ceiling', 'prediction', 'target'):
            assert np.array_equal(kept[key], with_weights.attrs['per_vertex'][participant][key], equal_nan=True), key


def test_the_band_weights_of_each_vertex_give_the_depth_profile_of_each_region(packaged):
    score = brainscore.score(_model(cortex=('early', 'middle', 'late')), _benchmark(packaged), check_mem=False)
    profiles = []
    for participant, kept in score.attrs['per_vertex'].items():
        weights, facts = kept['band_weights'], score.attrs['per_participant'][participant]
        assert weights.dtype == np.float32 and weights.shape == (3, int(kept['selected'].sum()))
        layers = score.attrs['layers']                  # the order of the response
        assert layers == ['early', 'middle', 'late']    # the model's order, not the order of the names
        assert list(kept['band_layer']) == layers and np.allclose(weights.sum(axis=0), 1, atol=1e-5)
        # the mean over the vertices is the band weight the score already stated per participant
        assert weights.mean(axis=1, dtype=np.float64) == pytest.approx(list(facts['band_weights'].values()), rel=1e-5)
        region = np.array([_region_by_hand(v) for v in kept['vertex'][kept['selected']]])
        profile = facts['region_band_weights']
        assert list(profile) == list(nsd_benchmark.REGIONS)
        for name in nsd_benchmark.REGIONS:
            assert list(profile[name]) == layers
            expected = weights[:, region == name].mean(axis=1)
            assert list(profile[name].values()) == pytest.approx(list(expected), rel=1e-6)
        profiles.append(profile)
    assert score.attrs['region_band_weights']['V1']['late'] == pytest.approx(
        np.mean([profile['V1']['late'] for profile in profiles]), rel=1e-12)
    assert 'region_band_weights' in score.attrs['regions']


def test_a_vertex_is_significant_by_stouffer_over_the_folds_and_benjamini_hochberg_per_participant():
    from scipy.stats import norm
    n = np.array([103, 103, 103, 103, 103, 103, 3, 103])
    # one-sided p of one fit; the family is the 7 selected vertices (BH limits 0.05 k / 7: 0.0071, 0.0143, 0.0214,
    # 0.0286): 0.005, 0.012 and 0.02 pass, 0.15 does not (Bonferroni would pass 0.005 only); then r = 0, no r, too few
    # test images (p = 1 for both), and a vertex that is not selected
    p = np.array([0.005, 0.012, 0.02, 0.15, 0.5, np.nan, 0.001, 1e-9])
    r = np.tanh(norm.isf(p) / np.sqrt(n - 3))
    selected = np.array([True] * 7 + [False])
    one = nsd_benchmark._significant(r[None], n[None], selected)
    assert one.tolist() == [True, True, True, False, False, False, False, False]
    # the same r in each of 5 folds: z grows by the square root of 5, so 0.15 passes too (p 0.0103)
    five = nsd_benchmark._significant(np.tile(r, (5, 1)), np.tile(n, (5, 1)), selected)
    assert five.tolist() == [True, True, True, True, False, False, False, False]


def test_the_score_states_the_significant_vertices_per_participant_region_and_mean(packaged):
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    shares = []
    for participant, facts in score.attrs['per_participant'].items():
        kept = score.attrs['per_vertex'][participant]
        images = [int((kept['fold'] == fold).sum()) for fold in range(1, 6)]      # every image has data
        assert kept['n_images_with_data'].tolist() == [[count] * 60 for count in images]
        expected = nsd_benchmark._significant(kept['r'][:5], kept['n_images_with_data'], kept['selected'])
        assert facts['n_vertices_significant'] == int(expected.sum()) > 0
        assert facts['share_significant'] == facts['n_vertices_significant'] / 60
        assert sum(facts['n_vertices_significant_by_region'].values()) == facts['n_vertices_significant']
        assert facts['region_share_significant']['V1'] == (
            facts['n_vertices_significant_by_region']['V1'] / facts['n_vertices_by_region']['V1'])
        shares.append(facts['share_significant'])
    assert score.attrs['share_significant'] == pytest.approx(np.mean(shares), rel=1e-12)
    assert 'Benjamini-Hochberg' in score.attrs['significance'] and 'region_share_significant' in score.attrs


# The fsaverage5 variant on the made-up surface: 40 vertices a hemisphere, of which the first 10 are kept (the 20 of
# FIVE_VERTICES), as fsaverage5 keeps the first 10,242 of the 163,842 of fsaverage.
FIVE_VERTICES = np.r_[0:10, 40:50]


def _variant(root, participants=('subj01', 'subj02')):
    return nsd_benchmark.Allen2022CortexFsaverage5(
        participants, identifier='Allen2022-fMRI-nsd-cortex-shared515-fsaverage5', root=root, hemisphere_vertices=10)


# What a full-form score holds apart from the numbers of its random-search fit, which change with the machine.
_NOT_THE_SAME_ON_EACH_MACHINE = ('code_commits', 'software', 'runtime_sec', 'provenance', 'himalaya_version',
                                 'fit_backend', 'raw', 'ceiling', 'unit_scores', 'per_participant')
_FIXED_FACTS = ('n_images_fitted', 'n_images_scored', 'n_vertices_scored', 'n_vertices_selected',
                'n_vertices_with_own_ceiling', 'n_vertices_without_data_in_a_repetition', 'n_vertices_by_region',
                'region_notes')
_FIXED_PER_VERTEX = ('vertex', 'hemisphere', 'vertex_index', 'selected', 'n_images_with_data', 'band_layer',
                     'stimulus_id')

FULL_FORM_WITHOUT_THE_FIT = '12de607d4c7916255bc024ab88e8745f0812f5834346f9e1b1f0d30a546d2ed1'


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value


def _machine_free(score):
    """SHA-256 of the statements, the structure, the counts and the vertex selection of a full-form score."""
    shown = {'attrs': {key: _plain(value) for key, value in score.attrs.items()
                       if key not in _NOT_THE_SAME_ON_EACH_MACHINE},
             'facts': {name: {'keys': sorted(of), 'fixed': {key: _plain(of[key]) for key in _FIXED_FACTS},
                              'per_vertex': {key: [str(value.dtype), list(value.shape)] + (
                                  np.asarray(value).astype(str).tolist() if key in _FIXED_PER_VERTEX else [])
                                  for key, value in sorted(of['per_vertex'].items())}}
                       for name, of in sorted(score.attrs['per_participant'].items())}}
    return hashlib.sha256(json.dumps(shown, sort_keys=True, default=str).encode()).hexdigest()


@pytest.mark.parametrize('form, n_images, value, raw, ceiling', [
    ('shared515', 515, 0.9999228812170486, 0.9864117681980134, 0.9730906754240114),
    ('shared1000', 1000, 0.9995274031930746, 0.9869586944580078, 0.9745538949168797),
    ('full', None, 0.9934491780791642, 0.9823282957077026, 0.971334549824262)])
def test_the_parent_forms_keep_their_values_beside_the_variant(request, form, n_images, value, raw, ceiling):
    # The values of the parent forms on this synthetic case; the variant leaves every attribute of them as it
    # was. The tolerance only allows the rounding of another machine; the full form compares instead what does not
    # depend on its fit: its ceiling, its target and what it holds apart from the fit (_machine_free).
    if form == 'full':
        benchmark = _own(request.getfixturevalue('packaged_own'), layers_per_pass=None)
    else:
        benchmark = Allen2022Cortex(('subj01',) if n_images == 1000 else ('subj01', 'subj02'), identifier=form,
                                    root=request.getfixturevalue('packaged'), n_images=n_images)
    score = brainscore.score(_model(), benchmark, check_mem=False)
    if form == 'full':
        # The random-search fit of the full form differs between machines (up to about 3e-4): no fixed value.
        assert [float(score), float(score.attrs['raw'])] == pytest.approx([value, raw], rel=1e-2)
        assert float(score.attrs['ceiling']) == pytest.approx(ceiling, rel=1e-9)
        assert _machine_free(score) == FULL_FORM_WITHOUT_THE_FIT, 'a statement, count or selection of full changed'
        facts = score.attrs['per_participant']
        assert [np.abs(facts[p]['per_vertex']['target']).sum(dtype=np.float64) for p in ('subj01', 'subj02')] == (
            pytest.approx([963.4459433110896, 916.6599369801115], rel=1e-6))
        assert [facts[p]['per_vertex']['ceiling'].sum(dtype=np.float64) for p in ('subj01', 'subj02')] == (
            pytest.approx([57.847867660325, 57.14062773656981], rel=1e-6))
    else:
        assert [float(score), float(score.attrs['raw']), float(score.attrs['ceiling'])] == pytest.approx(
            [value, raw, ceiling], rel=1e-9)
    assert benchmark.required_input_channels == {'vision:image'} and 'input_adaptation' not in score.attrs
    kept = score.attrs['per_participant']['subj01']['per_vertex'] if form == 'full' else score.attrs['per_vertex'][
        'subj01']
    assert 'band_weights' in kept and 'direct' not in kept


def test_a_fitted_subject_has_on_the_variant_the_r_of_the_parent_on_those_vertices(packaged):
    images = []
    original = _Extractor.__call__
    _Extractor.__call__ = lambda self, stimuli, layers: images.append(list(stimuli['image_path'])) or original(
        self, stimuli, layers)
    try:
        variant = brainscore.score(_model(), _variant(packaged), check_mem=False)
    finally:
        _Extractor.__call__ = original
    parent = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert images and images[0] == list(nsd_benchmark.load_stimulus_set(None, None)['image_path'])   # the images
    for participant in ('subj01', 'subj02'):
        mine, theirs = variant.attrs['per_vertex'][participant], parent.attrs['per_vertex'][participant]
        place = np.searchsorted(theirs['vertex'], FIVE_VERTICES)
        assert list(mine['vertex']) == list(FIVE_VERTICES)
        np.testing.assert_allclose(mine['r'], theirs['r'][:, place], rtol=1e-9, atol=1e-12)
        np.testing.assert_array_equal(mine['ceiling'], theirs['ceiling'][:, place])
        assert variant.attrs['per_participant'][participant]['n_vertices_selected'] == 20
    table = variant.attrs['unit_scores']
    assert set(table['space'].values) == {'fsaverage'} and table.sizes == {'fold': 5, 'unit': 40}
    assert region_score(variant) == float(variant)
    assert variant.attrs['fit'] == nsd_benchmark.STATED['fit'] and 'himalaya_version' in variant.attrs
    assert variant.attrs['scored_inputs'] == ['vision:image'] and variant.attrs['input_adaptation'] is None
    assert 'fsaverage5' in variant.attrs['subset'] and 'neural_response' not in variant.attrs


def _direct_subject(monkeypatch, inputs=('vision:image',)):
    """A made-up subject that predicts the 20 vertices of the made-up fsaverage5 itself (``responds_in``): the signal
    of subj01, the same for every participant. ``seen`` holds the table of each prediction."""
    from brainscore.benchmarks import _voxel_benchmark
    from brainscore.model_helpers import direct
    monkeypatch.setitem(direct._SPACES, 'fsaverage5', 20)
    monkeypatch.setattr(_voxel_benchmark, '_FSAVERAGE5_HEMISPHERE', 10)
    monkeypatch.setattr(_voxel_benchmark, '_FSAVERAGE_HEMISPHERE', N_VERTICES // 2)
    weights = np.random.default_rng(0).standard_normal((N_LATENT, N_VERTICES))[:, FIVE_VERTICES]
    seen = []

    @direct.responds_in('fsaverage5', identifier='made-up-direct', regions=('cortex',), inputs=set(inputs),
                        time='one value for each image, chosen on no row of the benchmark', training_data='none')
    def predict(stimuli):
        seen.append(stimuli)
        return np.array([LATENT[i] for i in stimuli['stimulus_id']]) @ weights
    return predict, seen


def test_a_direct_subject_in_fsaverage5_is_scored_with_no_fit_and_equals_numpy_pearson(packaged, monkeypatch):
    predict, seen = _direct_subject(monkeypatch)
    score = brainscore.score(predict(), _variant(packaged), check_mem=False)
    record = score.attrs['neural_response']
    assert record['method'] == 'direct' and record['space'] == 'fsaverage5' and record['index_map']
    assert record['participant_heads'] == 'group' and abs(record['null_raw']) < 0.5 * float(score.attrs['raw'])
    assert region_score(score) == float(score) and np.isfinite(float(score))
    assert score.attrs['fit'] == nsd_benchmark.DIRECT_FIT and 'himalaya_version' not in score.attrs
    assert 'n_images_fitted' not in score.attrs['per_participant']['subj01']
    assert 'band_weights' not in score.attrs['per_vertex']['subj01'] and len(seen) == 1
    # The independent check: numpy's Pearson r of the prediction and the mean of the repetitions, fold by fold.
    stimuli = nsd_benchmark.load_stimulus_set(None, None)
    predicted = np.array([LATENT[i] for i in stimuli['stimulus_id']]) @ np.random.default_rng(0).standard_normal(
        (N_LATENT, N_VERTICES))[:, FIVE_VERTICES]
    table = score.attrs['unit_scores']
    for participant in ('subj01', 'subj02'):
        mean = np.load(packaged / participant / 'shared_per_rep.npy').mean(axis=1)[:, FIVE_VERTICES]
        mean = mean[[IMAGES.index(i) for i in stimuli['stimulus_id']]]
        mine = table['participant'].values == participant
        assert list(table['index'].values[mine]) == list(FIVE_VERTICES)
        for fold in range(1, 6):
            rows = stimuli['fold'].values == fold
            expected = [np.corrcoef(mean[rows, v], predicted[rows, v])[0, 1] for v in range(20)]
            np.testing.assert_allclose(table['r'].values[fold - 1, mine], expected, rtol=1e-5, atol=1e-6)


def _texts(value, key=''):
    """Every string of a score attribute, with its key."""
    if isinstance(value, str):
        yield key, value
    elif isinstance(value, dict):
        for name, item in value.items():
            yield from _texts(item, f'{key}/{name}')
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item, key)


def test_a_direct_score_states_no_fit_and_the_fitted_variant_keeps_its_statements(packaged, monkeypatch):
    fitted = brainscore.score(_model(), _variant(packaged), check_mem=False)
    predict, _ = _direct_subject(monkeypatch)
    score = brainscore.score(predict(), _variant(packaged), check_mem=False)
    for key, sentence in nsd_benchmark.STATED_DIRECT.items():
        assert score.attrs[key] == sentence and fitted.attrs[key] != sentence, key
    gone = set(nsd_benchmark.NOT_STATED_DIRECT) | set(nsd_benchmark.banded_ridge_stated(nsd_benchmark.ALPHA_GRID))
    assert gone <= set(fitted.attrs) and not gone & set(score.attrs)
    assert 'region_band_weights' in fitted.attrs and 'region_band_weights' not in score.attrs
    assert {key: fitted.attrs[key] for key in ('split', 'error_method', 'scene_groups', 'fit_images', 'fit')} == {
        'split': nsd_benchmark.STATED['split'], 'fit': nsd_benchmark.STATED['fit'],
        **{key: nsd_benchmark.STATED_OF_THE_FOLDS[key] for key in ('error_method', 'scene_groups', 'fit_images')}}
    # No sentence of the direct score speaks of a fit, a penalty, training images or band weights, but the one that
    # says there is none.
    # The number stands alone in a sentence; inside a longer word it is a part of a hash.
    words = (r'\b412\b', 'inner fold', 'penalt', 'training', 'band weight', 'fit image', 'fitted on', 'each fit',
             'the fit')
    said = [(key, word) for key, sentence in _texts(dict(score.attrs)) if key != '/fit'
            for word in words if re.search(word, sentence.lower())]
    assert said == []


REGION_ATTRS = ('region_values', 'region_median_r', 'n_vertices_by_region', 'n_vertices_significant_by_region',
                'region_share_significant')


@pytest.mark.parametrize('atlas', [True, False])
def test_the_region_sentences_of_a_direct_score_match_its_region_values(packaged, monkeypatch, atlas):
    if not atlas:       # packaged before the atlas labels: no region values
        np.savez(packaged / 'vertices.npz', **{key: value for key, value in np.load(packaged / 'vertices.npz').items()
                                               if key not in ATLASES})
    fitted = brainscore.score(_model(), _variant(packaged), check_mem=False)
    predict, _ = _direct_subject(monkeypatch)
    score = brainscore.score(predict(), _variant(packaged), check_mem=False)
    facts = score.attrs['per_participant']['subj01']
    if atlas:
        assert score.attrs['regions'] == nsd_benchmark.STATED_DIRECT['regions']
        assert score.attrs['significance'] == nsd_benchmark.STATED_SIGNIFICANCE
        assert all(name in score.attrs and name in score.attrs['regions'] for name in REGION_ATTRS)
        assert set(REGION_ATTRS) <= set(facts) and 'region_band_weights' not in score.attrs
    else:
        assert score.attrs['regions'] == fitted.attrs['regions'] and score.attrs['regions'].startswith('no region values')
        assert score.attrs['significance'] == nsd_benchmark.STATED_SIGNIFICANCE_WITHOUT_REGIONS
        assert 'region' not in score.attrs['significance']
        assert not [name for name in score.attrs if name.startswith('region_') or name.endswith('_by_region')]
        assert not [name for name in facts if 'region' in name]
    # Each other sentence of a direct score is the same with or without the atlas: those of STATED_DIRECT, and those of
    # the fitted score that do not speak of the fit or of the regions.
    for key, sentence in nsd_benchmark.STATED_DIRECT.items():
        if key != 'regions':
            assert score.attrs[key] == sentence, key
    for key in ('responses', 'voxel_selection', 'ceiling_method', 'normalization', 'median_of_vertex_values',
                'differs_from_brainscore_vision', 'subset', 'space', 'value_method', 'visual_degrees'):
        assert score.attrs[key] == fitted.attrs[key], key
    assert score.attrs['layers'] == [] and 'n_images_fitted' not in facts and 'band_weights' not in facts


def test_the_stored_target_of_a_direct_score_is_the_mean_standardized_on_the_images_outside_each_fold(packaged,
                                                                                                         monkeypatch):
    predict, _ = _direct_subject(monkeypatch)
    score = brainscore.score(predict(), _variant(packaged), check_mem=False)
    assert 'outside that fold' in score.attrs['target'] and 'divides by 1' in score.attrs['target']
    stimuli = nsd_benchmark.load_stimulus_set(None, None)
    order, fold = [IMAGES.index(i) for i in stimuli['stimulus_id']], stimuli['fold'].values
    for participant in ('subj01', 'subj02'):
        kept = score.attrs['per_vertex'][participant]
        assert list(kept['stimulus_id']) == list(stimuli['stimulus_id'])
        mean = np.nanmean(np.load(packaged / participant / 'shared_per_rep.npy').astype(np.float64), axis=1)
        mean = mean[order][:, FIVE_VERTICES]
        for k in range(1, 6):
            outside = mean[fold != k]
            spread = np.nanstd(outside, axis=0)
            expected = (mean[fold == k] - np.nanmean(outside, axis=0)) / np.where(spread > 0, spread, 1)
            assert not np.allclose(kept['target'][kept['fold'] == k], mean[fold == k], atol=1e-3)     # not the mean
            np.testing.assert_allclose(kept['target'][kept['fold'] == k], expected, rtol=1e-5, atol=1e-5)


def test_a_direct_subject_stays_refused_on_the_parent_benchmarks(packaged, monkeypatch):
    predict, seen = _direct_subject(monkeypatch)
    for benchmark in (_benchmark(packaged), Allen2022Cortex(('subj01',), identifier='Allen2022-fMRI-nsd-cortex-shared1000',
                                                            root=packaged, n_images=1000)):
        score = brainscore.score(predict(), benchmark, check_mem=False)
        assert score.attrs['status'] == 'N/A' and 'no direct step for fsaverage5' in score.attrs['reason']
    assert seen == []


def _images(packaged, size=(11, 15)):
    """Write a small picture of odd size at each image path of the made-up stimulus set."""
    import cv2
    for index, path in enumerate(nsd_benchmark.load_stimulus_set(None, None)['image_path']):
        cv2.imwrite(path, np.random.default_rng(index).integers(0, 255, (*size, 3), dtype=np.uint8))


def test_a_subject_that_takes_clips_only_sees_still_clips_in_a_temporary_place(packaged, monkeypatch):
    import tempfile
    pytest.importorskip('cv2')
    _images(packaged)
    predict, seen = _direct_subject(monkeypatch, inputs=('vision:video',))
    score = brainscore.score(predict(), _variant(packaged), check_mem=False)
    assert score.attrs['scored_inputs'] == ['vision:video'] and score.attrs['input_adaptation'] == nsd_benchmark.CLIP
    clips = [path for table in seen for path in table['vision:video']]
    folder = nsd_benchmark._clip_folder()
    assert clips and all(Path(clip).parent == folder and Path(clip).suffix == '.mkv' for clip in clips)
    assert Path(tempfile.gettempdir()) in folder.parents and packaged not in folder.parents
    assert not list(packaged.rglob('*.mkv')) and np.isfinite(float(score))
    assert set(seen[0].columns) == {'stimulus_id', 'vision:video'}


def test_a_still_clip_holds_the_image_in_each_frame_for_its_duration(tmp_path):
    cv2 = pytest.importorskip('cv2')
    picture = np.random.default_rng(1).integers(0, 255, (11, 15, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / 'image.png'), picture)
    clip = nsd_benchmark._still_clip(tmp_path / 'image.png', tmp_path)
    capture, frames = cv2.VideoCapture(str(clip)), []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    assert capture.get(cv2.CAP_PROP_FPS) == 30 and len(frames) / 30 == nsd_benchmark.CLIP['duration_s'] == 3.0
    even = np.concatenate([picture, picture[-1:]], axis=0)          # the last row once more: 12 x 15
    even = np.concatenate([even, even[:, -1:]], axis=1)             # the last column once more: 12 x 16
    assert all(np.array_equal(frame, even) for frame in frames)
    written = clip.stat().st_mtime_ns
    assert nsd_benchmark._still_clip(tmp_path / 'image.png', tmp_path) == clip and clip.stat().st_mtime_ns == written


# ---------------------------------------------------------------- xarray pins of brainscore.benchmarks._voxel_benchmark (no listed test file of the module) (tests/xarray_pins.json)

from types import SimpleNamespace as _Namespace  # noqa: E402

import numpy as _np  # noqa: E402

from brainscore_core.supported_data_standards.brainio.assemblies import (  # noqa: E402
    DataAssembly as _DataAssembly, NeuroidAssembly as _NeuroidAssembly)
from tests.xarray_pin_support import check_pin, neuroids, one_layer, outcome, pin_names  # noqa: E402


def xarray_pin_cases():
    from brainscore.benchmarks._voxel_benchmark import _joined_events, _unit_names
    no_names = _NeuroidAssembly(_np.zeros((1, 2)), coords={
        'stimulus_id': ('presentation', ['a']), 'layer': ('neuroid', ['l1', 'l1']),
        'neuroid_num': ('neuroid', [0, 1])}, dims=['presentation', 'neuroid'])
    one_unit_index = _DataAssembly([[1., 2.]], coords={'stimulus_id': ('presentation', ['a']),
                                                        'neuroid_id': ('neuroid', ['n1', 'n2'])},
                                   dims=['presentation', 'neuroid'])
    yield 'voxel/unit_names_level', outcome(_unit_names, neuroids())
    yield 'voxel/unit_names_single_index', outcome(_unit_names, one_unit_index)
    yield 'voxel/unit_names_none', outcome(_unit_names, no_names)
    events = [_Namespace(payload=one_layer('l1', [[1., 2.]], stimuli=('a',))),
              _Namespace(payload=one_layer('l1', [[3., 4.]], stimuli=('b',)))]
    yield 'voxel/joined_events', outcome(_joined_events, 'neural:IT', events)


@pytest.mark.parametrize('name', pin_names('brainscore.benchmarks.allen2022.test'))
def test_xarray_pin_result(name):
    check_pin('brainscore.benchmarks.allen2022.test', xarray_pin_cases, name)

"""The NSD whole-cortex benchmark and its data plugin on small made-up files (no download, no real model)."""
import json
import warnings
import zlib

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore import BrainScoreModel
from brainscore_core import Subject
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
             vertex_index=np.tile(np.arange(N_VERTICES // 2), 2), HCP_MMP1=np.arange(1, N_VERTICES + 1))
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


def test_a_vertex_without_data_in_one_repetition_uses_the_others_and_one_without_data_is_left_out(packaged):
    by_repetition = np.load(packaged / 'subj01' / 'shared_per_rep.npy')
    by_repetition[:, 0, 3] = np.nan         # one session missing
    by_repetition[:, :, 5] = np.nan         # no data
    np.save(packaged / 'subj01' / 'shared_per_rep.npy', by_repetition)
    score = brainscore.score(_model(), _benchmark(packaged, ('subj01',)), check_mem=False)
    r = score.attrs['per_vertex']['subj01']['r']
    assert (r[:, 3] > 0.5).all() and np.isnan(r[:, 5]).all()
    facts = score.attrs['per_participant']['subj01']
    assert facts['n_vertices_scored'] == [59] * 5 and facts['n_vertices_without_data_in_a_repetition'] == 2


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
    assert np.allclose(nsd_benchmark._weighted_consistency(ones, cube)[0], nsd_benchmark._internal_consistency(cube))
    a, b = rng.normal(size=(30, 7)), rng.normal(size=(30, 7))
    assert np.allclose(nsd_benchmark._weighted_r(ones, a, b)[0], [np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(7)])
    counts = nsd_benchmark._draw_counts(30)
    assert counts.shape == (100, 30) and (counts.sum(axis=1) == 30).all()
    assert np.array_equal(counts, nsd_benchmark._draw_counts(30))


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
    monkeypatch.setitem(encoding.HIMALAYA_SEARCH, 'n_iter', 1)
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


def test_the_band_of_each_fit_is_the_product_of_its_layer_scaled_on_its_training_rows():
    rng = np.random.default_rng(0)
    narrow, wide = rng.standard_normal((20, 3)), 50 * rng.standard_normal((20, 40))
    cuts = [np.arange(20) >= 15, np.arange(20) < 4]
    add, finish = nsd_benchmark._band(cuts)
    add(np.concatenate([narrow, wide], axis=1), np.repeat(['a', 'b'], [3, 40]), np.arange(20))
    products, names = finish()
    assert list(names) == ['a', 'b'] and products.shape == (20, 1, 2, 20)
    centre = lambda kernel, train: kernel - kernel[:, train].mean(1)[:, None] - kernel[train].mean(0)[None] + \
        kernel[np.ix_(train, train)].mean()
    for cut in cuts:
        train = ~cut
        kernels = nsd_benchmark._scaled_kernels(products[:, 0], train)
        for kernel, layer in zip(kernels, (narrow, wide)):
            scaled = (layer - layer[train].mean(0)) / np.sqrt(((layer - layer[train].mean(0))[train] ** 2).sum()
                                                              / train.sum())
            assert np.allclose(centre(kernel, train), scaled @ scaled.T)     # the fit centres on its training rows


def test_a_model_with_no_layers_for_cortex_is_not_applicable(packaged):
    score = brainscore.score(_model(cortex=None), _benchmark(packaged), check_mem=False)
    assert np.isnan(float(score))


def test_a_participant_that_lacks_an_image_is_refused(packaged):
    by_repetition = np.load(packaged / 'subj02' / 'shared_per_rep.npy')
    by_repetition[7] = np.nan
    np.save(packaged / 'subj02' / 'shared_per_rep.npy', by_repetition)
    with pytest.raises(ValueError, match='subj02 lacks a repetition'):
        brainscore.score(_model(), _benchmark(packaged), check_mem=False)


def test_the_packaging_z_scores_each_session_and_averages_the_repetitions_that_have_data(tmp_path):
    import nibabel
    from tests.nsd_stand_in import ORDER, make_source
    betas = make_source(tmp_path / 'store', nibabel)
    package.main(['--source', str(tmp_path / 'store'), '--out', str(tmp_path / 'out')])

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
    consistency = nsd_benchmark._internal_consistency(by_repetition)
    # signal variance 1, noise variance 1: one repetition against another r = 0.5, the mean of three 0.75
    assert consistency[0] == pytest.approx(1.0) and consistency[1] == pytest.approx(0.75, abs=0.03)
    assert consistency[2] == pytest.approx(0.75, abs=0.04)
    opposed = np.stack([signal[:, 0], -signal[:, 0], rng.standard_normal((2000, 3))], axis=1)   # mean pair r near -1/3
    assert (nsd_benchmark._internal_consistency(opposed) == 0).all()         # no agreement: 0, not a large number
    two = by_repetition.copy()
    two[:, 2, 1] = np.nan                                                    # vertex 1 has two repetitions
    assert nsd_benchmark._internal_consistency(two)[1] == pytest.approx(2 / 3, abs=0.03)     # the mean of two


def test_a_negative_median_r_gives_a_negative_value_and_a_missing_test_response_is_not_scored():
    class Stand:
        from brainscore.benchmarks import not_estimated
        ceiling, version = not_estimated(), 1
    r = np.array([-0.3, -0.2, -0.4, np.nan])
    value, median_r, ceiling, facts = nsd_benchmark._value_of_one_fit(
        Stand(), r, np.array([0.5, 0.0, 0.5, 0.5]), np.ones(4, dtype=bool))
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
    monkeypatch.setattr(package.urllib.request, 'urlopen', lambda request: Response(b'not the file'))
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
             vertex_index=np.tile(np.arange(N_VERTICES // 2), 2), HCP_MMP1=np.arange(1, N_VERTICES + 1))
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
    assert kept['r'].shape == (60,) and 'fold_values' not in score.attrs and 'fold' not in kept     # one fit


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


def test_the_band_in_blocks_agrees_with_the_band_to_rounding(monkeypatch):
    rng = np.random.default_rng(0)
    features, layers = rng.standard_normal((30, 50)), np.repeat(['a', 'b'], [20, 30])
    train = np.arange(30) < 24
    whole = nsd_benchmark._band([~train])
    monkeypatch.setattr(nsd_benchmark, 'COLUMN_BLOCK', 7)
    blocked = nsd_benchmark._one_band_in_blocks({'cuts': [~train]})
    for add, _ in (whole, blocked):
        add(features, layers, np.arange(30))
    (products, names), (in_blocks, same) = whole[1](), blocked[1]()
    assert list(names) == list(same) and np.allclose(products, in_blocks, atol=1e-10)


def test_the_own_images_form_states_its_plan_and_reads_no_response_for_it(packaged_own):
    benchmark = _own(packaged_own)
    plan = benchmark.execution_plan
    assert plan.layers_per_pass == 1 and plan.metric_feature_width == 10_000 and benchmark.execution_plan.n_targets == 60


def test_the_image_means_name_each_vertex_as_the_trials_do(packaged_own):
    from brainscore import load_dataset
    means = load_dataset('allen2022-nsd-means', 'subj01', 30.0, root=packaged_own)
    trials = load_dataset('allen2022-nsd', 'subj01', 30.0, root=packaged_own)
    assert list(means['neuroid_id'].values) == list(trials['neuroid_id'].values)


def test_the_plan_states_the_data_of_the_participants(packaged):
    plan = _benchmark(packaged).execution_plan               # 2 participants, the 515 images, 60 reliable vertices
    assert plan.data_bytes == 3 * 2 * 515 * 60 * 4 + nsd_benchmark._kept_products(515) and plan.part_copy_bytes == 16
    assert nsd_benchmark._kept_products(515) == 40 * 515 ** 2 * 8            # 40 layers of products in float64
    reading, draws = 3 * 1000 * 4 + 3 * 515 * 4, 4 * 515 * 4 + nsd_benchmark._draw_bytes(515)
    assert plan.data_peak_bytes == plan.data_bytes + 60 * max(reading, draws)


@pytest.mark.parametrize('n_images', [515, 1000])
def test_the_plan_bounds_the_arrays_of_the_image_bootstrap(n_images):
    import tracemalloc
    vertices, rows = 400, np.arange(n_images) < n_images // nsd_benchmark.N_FOLDS       # the images of one fold
    cube = np.random.default_rng(0).standard_normal((n_images, 3, vertices)).astype(np.float32)
    counts = nsd_benchmark._draw_counts(n_images)
    peaks = []
    for step in (lambda: nsd_benchmark._weighted_consistency(counts[:, rows], cube[rows].astype(np.float64)),
                 lambda: nsd_benchmark._weighted_r(counts[:, rows], cube[rows, 0], cube[rows, 1])):
        tracemalloc.start()
        try:
            step()
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    assert max(peaks) <= nsd_benchmark._draw_bytes(n_images) * vertices


def test_the_plan_of_the_map_holds_the_vertices_of_the_map_and_reads_every_vertex(packaged):
    in_map = _without_an_area(packaged)
    benchmark = _benchmark(packaged, all_vertices=True)
    plan = benchmark.execution_plan
    assert plan.n_targets == len(in_map)
    assert plan.data_bytes == 3 * 2 * 515 * len(in_map) * 4 + nsd_benchmark._kept_products(515)
    assert plan.data_peak_bytes >= plan.data_bytes + 3 * 1000 * N_VERTICES * 4          # the repetitions read


def test_the_own_images_plan_states_one_participant_and_the_work_block(packaged_own):
    own = _own(packaged_own).execution_plan                  # one participant at a time, 10,000 images
    assert own.data_bytes == 10_000 * (60 * 4 + nsd_benchmark.COLUMN_BLOCK * 16) + nsd_benchmark._kept_products(10_000)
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


# unit_scale: each unit scaled on the training images of each fit; 'range' is the default, the others are for comparison.

class _UnitsExtractor:
    """A made-up model of named units: ``'<layer>:<kind>'``. Kind ``signal<k>`` is the latent feature k of the image,
    ``loud`` has a variance 10,000 times larger and no signal, ``noise<k>`` has the variance of a latent feature and
    no signal, ``constant`` is the same on every image, ``flat`` differs only by a few float32 roundings, ``rare`` is
    almost silent (SD 1e-3) on every image except the first image of fold 2, where it is 3."""

    identifier = 'made-up-nsd-units'

    def __init__(self, units):
        self.units = units

    def __call__(self, stimuli, layers):
        units = [unit for unit in self.units if unit.split(':')[0] in layers]
        rare = stimuli['stimulus_id'][stimuli['fold'] == 2].iloc[0] if 'fold' in stimuli.columns else None
        rows = []
        for image in stimuli['stimulus_id']:
            noise = np.random.default_rng(zlib.crc32(image.encode())).standard_normal(2 + N_NOISE)
            kinds = {'loud': 100 * noise[0], 'constant': 5.0, 'flat': 5.0 + 2e-6 * noise[1],
                     'rare': 3.0 if image == rare else 1e-3 * noise[1],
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


# A unit almost silent on the training rows of a fit and large on one of its test rows, beside the units of the loud
# case without the loud unit (the case of the models with a fold that breaks with the scale on).
RARE = ('block:signal0', 'block:signal1', 'block:rare') + LOUD[3:]
SCALES = (True, 0.1, 0.5, 'range')      # the scale as built and its two limits (the gain limit at two values)


def _scaled(root, participants=('subj01', 'subj02'), unit_scale=True, **options):
    """The registered benchmark with the scale on: an option of its registration, no other name."""
    return brainscore.load_benchmark('Allen2022-fMRI-nsd-cortex-shared515', participants=participants, root=root,
                                     unit_scale=unit_scale, **options)


def test_the_standard_form_applies_no_scale_and_each_form_states_its_fit(packaged):
    default = brainscore.score(_units_model(), _benchmark(packaged), check_mem=False)
    off = brainscore.score(_units_model(), _benchmark(packaged, unit_scale=False), check_mem=False)
    ranged = brainscore.score(_units_model(), _benchmark(packaged, unit_scale='range'), check_mem=False)
    _equal_bit_for_bit(off, default)
    assert default.attrs['fit'] == nsd_benchmark.STATED['fit'] and default.attrs['unit_scale'] is False
    assert 'range of its unit' in ranged.attrs['fit'] and ranged.attrs['unit_scale'] == 'range'


def test_the_standard_form_keeps_the_value_of_the_release(packaged):
    # The value of this synthetic case with the banded ridge of himalaya (numpy backend, on the Mac, 2026-12-08). The
    # one-band fit of release fd33078c gave 0.9978443691359264. The tolerance only allows the rounding of another
    # machine.
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert float(score) == pytest.approx(0.9975500485049233, rel=1e-9)


@pytest.mark.parametrize('unit_scale, stated', [(False, False), (True, True), (0.1, 0.1), (0.5, 0.5),
                                                 ('range', 'range')])
@pytest.mark.parametrize('form', ('packaged', 'packaged_own'))
def test_each_form_of_the_unit_scale_states_its_own_value(request, form, unit_scale, stated):
    root = request.getfixturevalue(form)
    benchmark = (_benchmark(root, unit_scale=unit_scale) if form == 'packaged'
                 else _own(root, layers_per_pass=None, unit_scale=unit_scale))
    score = brainscore.score(_units_model(), benchmark, check_mem=False)
    assert score.attrs['unit_scale'] == stated and type(score.attrs['unit_scale']) is type(stated)


@pytest.mark.parametrize('unit_scale', SCALES)
def test_the_unit_scale_and_the_plain_fit_keep_the_signal_under_a_loud_unit_and_the_score_states_it(packaged, unit_scale):
    # Every unit in one layer: the band weights of the fit can lower a loud layer, not a loud unit inside a layer.
    one_layer = tuple('block:' + unit.split(':')[1] for unit in LOUD)
    plain = brainscore.score(_units_model(one_layer), _benchmark(packaged, unit_scale=False), check_mem=False)
    scaled = brainscore.score(_units_model(one_layer), _scaled(packaged, unit_scale=unit_scale), check_mem=False)
    # With the one-band fit (release fd33078c) the scale lifted the raw value here by more than 0.1. With the banded
    # ridge, its penalty chosen per vertex down to 1e-4, the plain fit keeps the signal under the loud unit as well
    # (measured 2026-12-08: plain 0.912, scaled 0.893 to 0.900): the scale is not needed in this case.
    assert float(scaled.attrs['raw']) == pytest.approx(float(plain.attrs['raw']), abs=0.05)
    assert 'each unit of each layer scaled to mean 0' in scaled.attrs['fit']
    assert 'each unit' not in plain.attrs['fit']
    # Without the loud unit the scale has little to repair: the two values are near each other.
    quiet = [float(brainscore.score(_units_model(tuple(u for u in one_layer if u != 'block:loud')), benchmark,
                                    check_mem=False).attrs['raw'])
             for benchmark in (_benchmark(packaged, unit_scale=False), _scaled(packaged, unit_scale=unit_scale))]
    assert quiet[1] == pytest.approx(quiet[0], abs=0.02) and float(scaled.attrs['raw']) == pytest.approx(quiet[1], abs=0.02)


@pytest.mark.parametrize('unit_scale', SCALES)
def test_a_constant_unit_and_one_constant_to_rounding_are_zero_with_the_unit_scale(packaged, unit_scale):
    without = brainscore.score(_units_model(LOUD), _scaled(packaged, unit_scale=unit_scale), check_mem=False)
    with_constant = brainscore.score(_units_model(LOUD[:1] + ('block:constant', 'block:flat') + LOUD[1:]),
                                     _scaled(packaged, unit_scale=unit_scale), check_mem=False)
    assert np.isfinite(float(with_constant))
    assert float(with_constant) == pytest.approx(float(without), rel=1e-9)
    assert np.allclose(with_constant.attrs['per_vertex']['subj01']['r'], without.attrs['per_vertex']['subj01']['r'],
                       atol=1e-7)


@pytest.mark.parametrize('unit_scale', (False,) + SCALES)
def test_the_unit_scale_gives_the_same_values_in_parts_and_whole(packaged, unit_scale):
    model = lambda: _model(cortex=('early', 'middle', 'late'))
    parts = brainscore.score(model(), _scaled(packaged, unit_scale=unit_scale, layers_per_pass=1), check_mem=False)
    whole = brainscore.score(model(), _scaled(packaged, unit_scale=unit_scale), check_mem=False)
    _equal_bit_for_bit(parts, whole)
    assert parts.attrs['neuroid_parts'] == 3


@pytest.mark.parametrize('unit_scale', SCALES)
def test_the_unit_scale_of_each_fit_uses_its_training_rows_only(unit_scale):
    rng = np.random.default_rng(1)
    features = rng.standard_normal((20, 5)) * np.array([1.0, 3.0, 0.01, 50.0, 2.0])
    features[:4] += 40 * rng.standard_normal((4, 5))       # the test rows of the second fit are far off
    features[:, 4] = 7.0                                    # a constant unit
    cuts = [np.arange(20) >= 15, np.arange(20) < 4]
    add, finish = nsd_benchmark._band(cuts, unit_scale=unit_scale)
    add(features, np.array(['a'] * 5), np.arange(20))
    products, _ = finish()
    fraction = unit_scale if isinstance(unit_scale, float) else 0.0
    for index, cut in enumerate(cuts):
        train = ~cut
        kernel = nsd_benchmark._scaled_kernels(products[:, index], train)[0]

        def scaled(rows):
            spread = features[rows].std(axis=0)
            varies = spread > 0
            # the gain limit: no SD below fraction x the median SD of the units that vary
            spread = np.where(varies, np.maximum(spread, fraction * np.median(spread[varies])), 1)
            units = (features - features[rows].mean(axis=0)) / spread
            units[:, ~varies] = 0
            if unit_scale == 'range':           # the range limit: the range of each unit on the rows
                units = np.clip(units, units[rows].min(axis=0), units[rows].max(axis=0))
            return units / np.sqrt((units[rows] ** 2).sum() / rows.sum())   # then the layer at total variance 1
        assert np.allclose(kernel, scaled(train) @ scaled(train).T)
        assert not np.allclose(kernel, scaled(np.ones(20, bool)) @ scaled(np.ones(20, bool)).T)


@pytest.mark.parametrize('unit_scale', SCALES)
def test_the_own_images_form_takes_the_unit_scale_in_blocks(packaged_own, monkeypatch, unit_scale):
    whole = brainscore.score(_units_model(), _own(packaged_own, layers_per_pass=None, unit_scale=unit_scale),
                             check_mem=False)
    monkeypatch.setattr(nsd_benchmark, 'COLUMN_BLOCK', 2)
    blocked = brainscore.score(_units_model(), _own(packaged_own, layers_per_pass=None, unit_scale=unit_scale),
                               check_mem=False)
    assert float(blocked) == pytest.approx(float(whole), rel=1e-9)
    assert 'each unit of each layer' in whole.attrs['fit']


@pytest.mark.parametrize('block', (None, 2))
@pytest.mark.parametrize('unit_scale', SCALES)
def test_a_unit_constant_on_the_training_rows_is_zero_on_its_test_rows_too(unit_scale, block):
    features = np.random.default_rng(5).standard_normal((20, 6))
    features[:, 5] = 2.0
    features[1, 5] = 1e6                            # a test row of the fit
    bands = []
    for units in (6, 5):                            # with the unit and without it
        add, finish = nsd_benchmark._band([np.arange(20) < 4], block, unit_scale)
        add(features[:, :units], np.array(['a'] * units), np.arange(20))
        bands.append(finish()[0][:, 0, 0])
    assert np.allclose(bands[0], bands[1], atol=1e-10)


@pytest.mark.parametrize('unit_scale', SCALES)
def test_the_unit_scale_in_blocks_reads_the_median_of_the_whole_layer(unit_scale):
    # Blocks of 3 units: one of loud units, one mixed, one of quiet units and a unit almost silent; the median SD of
    # each block differs from that of the layer, so a gain limit read per block would give another band.
    features = np.random.default_rng(4).standard_normal((30, 9)) * np.array([100.0] * 4 + [1.0] * 4 + [1e-3])
    products = []
    for block in (None, 3):
        add, finish = nsd_benchmark._band([np.arange(30) >= 24], block, unit_scale)
        add(features, np.array(['a'] * 9), np.arange(30))
        products.append(finish()[0][:, 0, 0])
    assert np.allclose(products[0], products[1], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize('block', (None, 2))
@pytest.mark.parametrize('unit_scale', SCALES)
def test_a_layer_constant_on_the_training_rows_adds_nothing_and_alone_is_refused(unit_scale, block):
    features = np.random.default_rng(7).standard_normal((20, 7))
    features[:, 4:] = [1.0, -2.0, 0.0]                  # layer b: three constant units
    features[2, 4:] = 9.0                               # a test row of the fit: still constant on the training rows
    bands = []
    for units, names in ((7, ['a'] * 4 + ['b'] * 3), (4, ['a'] * 4)):
        add, finish = nsd_benchmark._band([np.arange(20) < 4], block, unit_scale)
        add(features[:, :units], np.array(names), np.arange(20))
        bands.append(nsd_benchmark._scaled_kernels(finish()[0][:, 0], np.arange(20) >= 4))
    # The fit leaves the constant layer out: the same one band as the layer a alone.
    assert len(bands[0]) == len(bands[1]) == 1 and np.allclose(bands[0], bands[1], atol=1e-10)
    add, finish = nsd_benchmark._band([np.arange(20) < 4], block, unit_scale)
    add(features[:, 4:], np.array(['b'] * 3), np.arange(20))
    with pytest.raises(ValueError, match='constant'):
        nsd_benchmark._scaled_kernels(finish()[0][:, 0], np.arange(20) >= 4)


def test_the_own_images_form_applies_no_scale_by_default(packaged_own):
    default = brainscore.score(_units_model(), _own(packaged_own, layers_per_pass=None), check_mem=False)
    off = brainscore.score(_units_model(), _own(packaged_own, layers_per_pass=None, unit_scale=False), check_mem=False)
    assert float(default) == float(off) and default.attrs['fit'] == off.attrs['fit'] == nsd_benchmark.STATED['fit']
    assert default.attrs['unit_scale'] is False


def _collapsed(folds) -> bool:
    """A fold below 60 percent of the median of the other four (the per-fold check of the cloud runs)."""
    return any(fold < 0.6 * np.median(np.delete(folds, k)) for k, fold in enumerate(folds))


def test_a_unit_silent_on_the_training_rows_and_large_on_a_test_row_breaks_the_scale_and_the_limits_lift_it(packaged):
    without = brainscore.score(_units_model(tuple(u for u in RARE if u != 'block:rare')), _scaled(packaged),
                               check_mem=False)
    built = brainscore.score(_units_model(RARE), _scaled(packaged), check_mem=False)
    # The fit of fold 2 holds the large row as a test image: with the scale as built that fold breaks.
    assert _collapsed(built.attrs['fold_values']) and not _collapsed(without.attrs['fold_values'])
    limited = {unit_scale: brainscore.score(_units_model(RARE), _scaled(packaged, unit_scale=unit_scale),
                                            check_mem=False) for unit_scale in SCALES[1:]}
    for unit_scale in (0.5, 'range'):       # the strong gain limit and the range limit: no fold breaks
        assert not _collapsed(limited[unit_scale].attrs['fold_values'])
    # The gain limit 0.1 lets this unit (SD 1e-3 of the median of its layer) have 10 times the gain of the median
    # unit, not 1,000 times: the fold rises but is not saved.
    assert limited[0.1].attrs['fold_values'][1] > built.attrs['fold_values'][1] + 0.05
    for score in limited.values():
        assert score.attrs['fit'] != built.attrs['fit'] and 'each unit of each layer scaled' in score.attrs['fit']
    assert 'median SD' in limited[0.1].attrs['fit'] and 'range of its unit' in limited['range'].attrs['fit']


@pytest.mark.parametrize('block', (None, 2))
@pytest.mark.parametrize('row', (0, 19))           # a test row of the first fit and a training row
@pytest.mark.parametrize('value', (np.nan, np.inf, -np.inf))
@pytest.mark.parametrize('unit_scale', SCALES)
def test_the_unit_scale_refuses_a_value_that_is_not_finite(unit_scale, value, row, block):
    features = np.random.default_rng(2).standard_normal((20, 5))
    features[row, 3] = value
    add, _ = nsd_benchmark._band([np.arange(20) < 4, np.arange(20) >= 16], block, unit_scale)
    with pytest.raises(ValueError, match='not finite'):
        add(features, np.array(['a'] * 5), np.arange(20))


@pytest.mark.parametrize('form', (nsd_benchmark.Allen2022Cortex, nsd_benchmark.Allen2022CortexOwnImages))
@pytest.mark.parametrize('unit_scale', (0, 1, 1.5, -0.1, np.nan, np.inf, 'other', 'Range', None, np.float32(2.0),
                                        np.bool_(True)))
def test_a_unit_scale_that_is_not_an_option_is_refused(form, unit_scale):
    with pytest.raises(ValueError, match='unit_scale'):
        form(identifier='made-up', unit_scale=unit_scale)


def test_a_gain_limit_may_be_a_numpy_number(packaged):
    assert nsd_benchmark._unit_scale_value(np.float32(0.5)) == 0.5
    assert type(nsd_benchmark._unit_scale_value(np.float32(0.5))) is float
    _scaled(packaged, unit_scale=np.float64(0.1))


def test_the_band_holds_no_more_memory_than_its_plan_and_the_range_limit_no_more_than_no_limit(packaged):
    import tracemalloc
    rows, units = 100, 20000
    features = np.random.default_rng(3).standard_normal((rows, units)).astype(np.float32)
    cuts, names = [np.arange(rows) % 5 == k for k in range(5)], np.array(['layer'] * units)
    peaks = {}
    for unit_scale in (False,) + SCALES:
        add, _ = nsd_benchmark._band(cuts, unit_scale=unit_scale)
        tracemalloc.start()
        add(features, names, np.arange(rows))
        peaks[unit_scale] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    # The range limit reads the minimum and maximum of the training rows in place: no copy of them.
    assert peaks['range'] <= 1.05 * peaks[True]
    assert peaks['range'] < 1.7 * rows * units * 8          # one layer in float64 and its float32 columns
    copy_bytes = _benchmark(packaged).execution_plan.part_copy_bytes
    assert max(peaks.values()) <= rows * units * copy_bytes      # the plan holds every form, with no scale too

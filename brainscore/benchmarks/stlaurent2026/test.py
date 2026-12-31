"""The THINGS benchmarks on a small made-up packaged folder (no download, no real model)."""
import hashlib
import zlib

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore.benchmarks import across_trial_variance, region_score
from brainscore import BrainScoreModel
from brainscore.benchmarks.stlaurent2026 import benchmark as things_benchmark
from brainscore.benchmarks.stlaurent2026.benchmark import TEST_CATEGORIES, StLaurent2026Things
from brainscore.data.cneuromod import data as things_data
from brainscore.data.cneuromod.data_packaging import shared
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly

pytestmark = pytest.mark.unit

N_LATENT = 6
CATEGORIES = sorted(TEST_CATEGORIES)[:6] + [f'made_up_{i:02d}' for i in range(24)]
IMAGES = [f'{category}_{k:02d}a' for category in CATEGORIES for k in range(6)]
LATENT = dict(zip(IMAGES, np.random.default_rng(0).standard_normal((len(IMAGES), N_LATENT))))


class _Extractor:
    """The made-up model: each layer answers a fixed linear map of the image's latent features."""

    identifier = 'made-up-things-extractor'
    independent_layers = True       # a layer's values do not depend on the other layers asked (the parts tests)

    def __init__(self, units=12):
        self.units = units

    def __call__(self, stimuli, layers):
        latent = np.array([LATENT[i] for i in stimuli['stimulus_id']])
        blocks = [latent @ np.random.default_rng(zlib.crc32(layer.encode())).standard_normal((N_LATENT, self.units))
                  for layer in layers]
        return NeuroidAssembly(np.concatenate(blocks, axis=1), dims=['presentation', 'neuroid'], coords={
            **{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
            'layer': ('neuroid', [layer for layer in layers for _ in range(self.units)]),
            'neuroid_id': ('neuroid', [f'{layer}.{unit}' for layer in layers for unit in range(self.units)])})


def _region(rng, name, atlas, n_voxels, signal=True, test_only=False):
    weights = rng.standard_normal((N_LATENT, n_voxels))
    signal_of = {image: (LATENT[image] @ weights if signal else np.zeros(n_voxels)) for image in IMAGES}
    if test_only:      # signal on the test images only: a selection on the training images must not take it
        signal_of = {image: s * (image.rsplit('_', 1)[0] in TEST_CATEGORIES) for image, s in signal_of.items()}
    return name, atlas, n_voxels, signal_of


def _package(root, participant, regions, seed, images=IMAGES):
    """Two sessions of ``trials.nc``; each image three times, every trial answered."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.repeat(images, 3))
    neuroid = pd.concat([pd.DataFrame({'neuroid_id': [f'{atlas}.{name}.{v}' for v in range(n)], 'region': name,
                                       'atlas': atlas, 'voxel': np.arange(n), 'i': 0, 'j': 0, 'k': 0})
                         for name, atlas, n, _ in regions], ignore_index=True)
    values = np.concatenate([np.array([signal[image] for image in order]) for *_, signal in regions], axis=1)
    values = values + 0.6 * rng.standard_normal(values.shape)
    for session, rows in enumerate(np.array_split(np.arange(len(order)), 2), start=1):
        folder = root / participant / f'ses-{session:02d}'
        presentation = pd.DataFrame({'stimulus_id': order[rows], 'response': 1.0})
        shared.write_assembly(values[rows], presentation, neuroid, folder / 'trials.nc')
        presentation[['stimulus_id']].drop_duplicates().to_csv(folder / 'stimuli.csv', index=False)


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    for image in IMAGES:
        path = tmp_path / 'home' / 'things-images' / image.rsplit('_', 1)[0] / f'{image}.jpg'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(image.encode())
    record = tmp_path / 'sha1.csv'
    pd.DataFrame({'stimulus_id': IMAGES, 'sha1': [hashlib.sha1(i.encode()).hexdigest() for i in IMAGES]}
                 ).to_csv(record, index=False)
    monkeypatch.setattr(things_data, 'IMAGE_CHECKSUMS', record)
    rng = np.random.default_rng(2)
    root = tmp_path / 'packaged'
    _package(root, 'sub-01', [_region(rng, 'V1', 'retinoVisionNpythy', 60), _region(rng, 'hV4', 'retinoVisionNpythy', 60),
                              _region(rng, 'FFA', 'fLocVisionTask', 60),
                              _region(rng, 'EBA', 'fLocVisionTask', 60, signal=False),
                              _region(rng, 'PPA', 'fLocVisionTask', 60, test_only=True),
                              _region(rng, 'cortex', 'aparcaseg', 80)], seed=3)
    _package(root, 'sub-02', [_region(rng, 'V1', 'retinoVisionNpythy', 60), _region(rng, 'hV4', 'retinoVisionNpythy', 60),
                              _region(rng, 'FFA', 'fLocVisionTask', 20), _region(rng, 'EBA', 'fLocVisionTask', 60),
                              _region(rng, 'PPA', 'fLocVisionTask', 60), _region(rng, 'cortex', 'aparcaseg', 80)],
             seed=4)
    return root


def _model(regions=('V1', 'V4', 'FFA', 'EBA', 'PPA'), cortex=('early', 'late'), units=12, extractor=None):
    from brainscore.selection import CompositeSelector
    layers = {region: 'early' for region in regions}
    layers['cortex'] = CompositeSelector(tuple((layer, None) for layer in cortex))
    return BrainScoreModel('made-up-things', region_layer_map=layers, extractor={'vision': extractor or _Extractor(units)})


def _benchmark(region, root, participants=('sub-01', 'sub-02')):
    return StLaurent2026Things(region, participants, identifier=f'StLaurent2026-fMRI-things-{region}', root=root)


def test_a_model_whose_layer_carries_the_signal_scores_near_its_ceiling(packaged):
    score = brainscore.score(_model(), _benchmark('V1', packaged), check_mem=False)
    assert score.attrs['participants'] == ['sub-01', 'sub-02']
    assert 0.8 < float(score) < 1.2 and score.attrs['normalized']
    assert float(score.attrs['raw']) > 0.5 and float(score.attrs['ceiling']) > 0.5
    parts = score.attrs['per_participant'].values()
    assert score.attrs['unit'].startswith('mean over participants of the participant values')
    assert float(score) == pytest.approx(np.mean([part['value'] for part in parts]))
    assert score.attrs['median_of_voxel_values'] == pytest.approx(np.mean([part['median_of_voxel_values'] for part in parts]))
    facts = score.attrs['per_participant']['sub-01']
    assert facts['n_images_scored'] == 36 and facts['n_images_fitted'] == 144
    assert facts['atlas'] == 'retinoVisionNpythy' and facts['n_voxels_selected'] >= 50
    table = score.attrs['unit_scores']               # each selected voxel of each participant, in its own grid
    assert set(table['space'].values) == {'native-T1w'} and set(table['region'].values) == {'V1'}
    for name, part in score.attrs['per_participant'].items():
        rows = table['participant'].values == name
        assert rows.sum() == part['n_voxels_selected'] and table['counted'].values[0, rows].sum() == part['n_voxels_scored']
    assert region_score(score) == float(score)        # the number from the table, to the bit


def test_the_ceiling_is_the_across_trial_variance_of_the_viewings_that_make_the_target(packaged):
    """Three viewings of each test image, scaled as the target scales them; a voxel without a value in a trial, or
    constant, is never selected."""
    trials = brainscore.load_dataset('cneuromod-things', 'sub-01', 'V1', root=packaged)
    part = things_benchmark._data('sub-01', None, region='V1', root=packaged, participants=('sub-01',))
    image, viewing = trials['stimulus_id'].values.astype(str), trials['viewing'].values
    cube = np.stack([trials.values[viewing == place][np.argsort(image[viewing == place])] for place in (1, 2, 3)], axis=1)
    fitted = ~part['test']
    cube = (cube - cube[fitted].mean(axis=0)) / cube[fitted].std(axis=0)
    selected = np.asarray(across_trial_variance(cube[fitted], trials_are='repetition')) >= 0.1
    assert np.array_equal(part['voxel'], trials['voxel'].values[selected])
    np.testing.assert_allclose(part['target'], cube[:, :, selected].mean(axis=1), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(part['ceiling'], across_trial_variance(cube[part['test']][:, :, selected],
                                                                      trials_are='repetition'), rtol=1e-6)
    score = brainscore.score(_model(), _benchmark('V1', packaged), check_mem=False)
    assert score.attrs['ceiling'].attrs == {'status': 'unbiased', 'estimator': 'across_trial_variance',
                                            'trials': 'repetition'} and 'interval' not in score.attrs


def test_a_voxel_without_a_value_or_constant_is_not_selected(packaged, monkeypatch):
    real = brainscore.load_dataset

    def broken(*args, **kwargs):
        trials = real(*args, **kwargs).copy(deep=True)
        trials.values[5, 0], trials.values[:, 1] = np.nan, 2.0
        return trials
    whole = things_benchmark._data('sub-01', None, region='V1', root=packaged, participants=('sub-01',))
    monkeypatch.setattr(things_benchmark, 'load_dataset', broken)
    part = things_benchmark._data('sub-01', None, region='V1', root=packaged, participants=('sub-01',))
    assert {0, 1} <= set(whole['voxel']) and set(part['voxel']) == set(whole['voxel']) - {0, 1}


def test_v4_reads_the_hv4_mask(packaged):
    score = brainscore.score(_model(), _benchmark('V4', packaged), check_mem=False)
    assert score.attrs['per_participant']['sub-02']['n_voxels_in_mask'] == 60
    assert 'hV4' in score.attrs['region_note']


def test_a_participant_with_too_few_selected_voxels_does_not_count_and_is_stated(packaged):
    score = brainscore.score(_model(), _benchmark('FFA', packaged), check_mem=False)
    assert score.attrs['participants'] == ['sub-01']
    assert 'excluded' in score.attrs['per_participant']['sub-02']
    assert set(score.attrs['unit_scores']['participant'].values) == {'sub-01'}       # no row of an excluded one
    assert region_score(score) == float(score)


def test_no_participant_with_enough_voxels_is_an_error_not_a_score(packaged):
    with pytest.raises(ValueError, match='nothing to score'):
        brainscore.score(_model(), _benchmark('EBA', packaged, participants=('sub-01',)), check_mem=False)


def test_the_voxels_are_selected_on_the_training_images_only(packaged):
    """Voxels with signal on the test images only have no noise ceiling on the training images."""
    score = brainscore.score(_model(), _benchmark('PPA', packaged), check_mem=False)
    assert score.attrs['per_participant']['sub-01']['n_voxels_selected'] < 50
    assert score.attrs['participants'] == ['sub-02']


def test_no_test_category_reaches_the_fit(packaged, monkeypatch):
    seen = []
    real = things_benchmark.cross_validated_r

    def spy(features, Y, folds, fit, *, groups=None, **kwargs):
        seen.append((folds, groups))
        return real(features, Y, folds, fit, groups=groups, **kwargs)
    monkeypatch.setattr(things_benchmark, 'cross_validated_r', spy)
    brainscore.score(_model(), _benchmark('V1', packaged), check_mem=False)
    assert seen
    for folds, groups in seen:
        for train, test in folds:
            assert not set(groups[train]) & TEST_CATEGORIES
            assert set(groups[test]) <= TEST_CATEGORIES


def test_an_image_with_other_bytes_than_the_things_database_is_refused_by_name(packaged, tmp_path):
    changed = tmp_path / 'home' / 'things-images' / CATEGORIES[3] / f'{IMAGES[20]}.jpg'
    changed.write_bytes(b'a resized copy')
    with pytest.raises(ValueError, match=IMAGES[20]):
        brainscore.load_stimulus_set('cneuromod-things', root=packaged)


def test_the_recorded_sha1_lists_the_4320_images_of_the_sessions():
    record = pd.read_csv(things_data.IMAGE_CHECKSUMS)
    assert len(record) == 4320 and record['stimulus_id'].is_unique and record['sha1'].str.len().eq(40).all()


def test_the_stored_split_holds_144_of_720_categories():
    assert len(TEST_CATEGORIES) == 144


def test_a_model_without_a_layer_for_the_region_is_not_applicable_before_any_data_is_read(tmp_path):
    benchmark = _benchmark('FFA', tmp_path / 'nothing-packaged-here')
    score = brainscore.score(_model(regions=('V1',)), benchmark, check_mem=False)
    assert np.isnan(float(score))
    assert 'neural:FFA' in str(score.attrs)


def test_the_cortex_form_fits_one_band_per_layer_of_the_cortex_selector(packaged):
    score = brainscore.score(_model(), _benchmark('cortex', packaged), check_mem=False)
    assert score.attrs['bands'] == ['early', 'late'] and 'banded ridge' in score.attrs['fit']
    assert score.attrs['fit_search']['alphas'] == list(things_benchmark.CORTEX_ALPHAS)
    assert 'not stable at 100 draws' in score.attrs['fit_limits']
    facts = score.attrs['per_participant']['sub-01']
    assert list(facts['band_weights']) == ['early', 'late'] and 0 <= facts['penalty_at_highest'] <= 1
    assert float(score) > 0.8 and score.attrs['per_participant']['sub-01']['atlas'] == 'aparcaseg'
    assert region_score(score) == float(score)        # the number from the table, to the bit


THIRTEEN = tuple(f'layer{i}' for i in range(13))


def test_the_cortex_form_takes_every_layer_the_model_names(packaged):
    score = brainscore.score(_model(cortex=THIRTEEN), _benchmark('cortex', packaged), check_mem=False)
    assert score.attrs['bands'] == list(THIRTEEN) and np.isfinite(float(score))     # the model's order


def test_the_cortex_form_in_parts_of_one_layer_gives_the_values_of_one_pass(packaged, monkeypatch):
    import brainscore_core.memory as memory
    benchmark = _benchmark('cortex', packaged)
    assert benchmark.execution_plan.layers_per_pass == 1        # the plan score() judges before the run
    whole = brainscore.score(_model(cortex=THIRTEEN), benchmark, check_mem=True)        # the check passes the plan
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 1)       # the host holds one layer at most
    parts = brainscore.score(_model(cortex=THIRTEEN), benchmark, check_mem=False)
    assert whole.attrs['neuroid_parts'] == 1 and (parts.attrs['layers_per_pass'], parts.attrs['neuroid_parts']) == (1, 13)
    assert float(parts).hex() == float(whole).hex()
    for name in ('sub-01', 'sub-02'):
        assert (float(parts.attrs['per_participant'][name]['median_r']).hex()
                == float(whole.attrs['per_participant'][name]['median_r']).hex())
    assert parts.attrs['unit_scores'].identical(whole.attrs['unit_scores'])


def _feature_form(packaged, participants=('sub-01', 'sub-02')):
    """The cortex form with the fit on each participant's features (the feature form of ``banded_ridge``), the
    whole response and no products: a second path to the same estimator."""
    from functools import partial
    from brainscore import load_stimulus_set
    from brainscore.benchmarks import VoxelBenchmark
    return VoxelBenchmark(
        'StLaurent2026-fMRI-things-cortex', region='cortex', participants=participants, bibtex='',
        stimuli=partial(load_stimulus_set, things_benchmark.DATA, root=packaged), fit=_feature_fit,
        data=partial(things_benchmark._data, region='cortex', root=packaged, participants=participants),
        value=things_benchmark._normalized, stated=lambda layers, fitted: {})


def _feature_fit(features, layers, part):
    from brainscore.metrics.encoding import banded_ridge, held_out_r
    bands = [features[:, layers == layer] for layer in dict.fromkeys(layers)]
    train, test = ~part['test'], part['test']
    held, _ = banded_ridge(bands, part['target'][train], train, test, alphas=things_benchmark.CORTEX_ALPHAS,
                        groups=things_benchmark.category(part['stimulus_id'])[train])
    return held_out_r(part['target'][test], held), {}


def test_the_cortex_form_gives_the_values_of_the_feature_form_on_the_whole_response(packaged, monkeypatch):
    from brainscore.metrics import encoding
    monkeypatch.setattr(encoding, '_KERNEL_BYTES', 0)           # the reference takes the feature form
    model = lambda: _model(cortex=('early', 'middle', 'late', 'last'), units=150)
    score, expected = (brainscore.score(model(), benchmark, check_mem=False)
                       for benchmark in (_benchmark('cortex', packaged), _feature_form(packaged)))
    assert float(score) == pytest.approx(float(expected), rel=1e-6)
    for name in ('sub-01', 'sub-02'):
        for fact in ('value', 'median_r'):
            assert score.attrs['per_participant'][name][fact] == pytest.approx(
                expected.attrs['per_participant'][name][fact], rel=1e-6)


def test_the_cortex_form_keeps_the_value_of_this_case(packaged):
    # The value of this synthetic case with the banded ridge of himalaya (numpy backend, on the Mac), and its two parts.
    # The tolerance only allows the rounding of another machine.
    score = brainscore.score(_model(), _benchmark('cortex', packaged), check_mem=False)
    assert float(score.attrs['raw']) == pytest.approx(0.986816764572422, rel=1e-9)
    assert float(score.attrs['ceiling']) == pytest.approx(0.9742685572209698, rel=1e-9)
    assert float(score) == pytest.approx(0.9995318970524656, rel=1e-9)


def test_no_test_category_reaches_the_cortex_fit_or_its_inner_folds(packaged, monkeypatch):
    seen = []
    real = things_benchmark.banded_ridge

    def spy(bands, Y_train, train, test, *, alphas, groups=None):
        seen.append((np.asarray(train), groups))
        return real(bands, Y_train, train, test, alphas=alphas, groups=groups)
    monkeypatch.setattr(things_benchmark, 'banded_ridge', spy)
    brainscore.score(_model(), _benchmark('cortex', packaged), check_mem=False)
    assert len(seen) == 2                       # one fit per participant
    for train, groups in seen:
        assert len(groups) == train.sum() and not set(groups) & TEST_CATEGORIES


def test_every_region_is_registered_with_its_request():
    for region in ('V1', 'V2', 'V3', 'V4', 'FFA', 'OFA', 'pSTS', 'PPA', 'OPA', 'MPA', 'EBA', 'cortex'):
        benchmark = brainscore.load_benchmark(f'StLaurent2026-fMRI-things-{region}')
        assert benchmark.requested_output_channels == {f'neural:{region}'}
        assert benchmark.required_input_channels == {'vision:image'}


# The outside review of pull request 210.

class _NaNExtractor(_Extractor):
    """The made-up model with one value that is not a number: unit 0 of layer ``early`` on the first image."""

    def __call__(self, stimuli, layers):
        response = super().__call__(stimuli, layers)
        at = np.flatnonzero(np.asarray(stimuli['stimulus_id']) == sorted(IMAGES)[0])
        if len(at) and 'early' in layers:
            response.values[at[0], list(layers).index('early') * self.units] = np.nan
        return response


def test_a_nan_of_the_response_is_an_error_of_the_run_before_any_band(packaged):
    """A response with a value that is not a number is refused before ``add`` (the shared class, Contract Rule
    6.2), so no band is made from it."""
    with pytest.raises(ValueError, match=r"made-up-things: the response on neural:cortex \(layers \['early'\]\) holds 1 "
                                         r'values that are not numbers'):
        brainscore.score(_model(regions=(), extractor=_NaNExtractor()), _benchmark('cortex', packaged), check_mem=False)


def test_participants_with_other_images_take_their_own_rows_of_the_products_in_parts_and_whole(tmp_path, packaged,
                                                                                               monkeypatch):
    """sub-02 saw 90 of the 180 images: its fit takes its own rows and columns of the products of every image."""
    import brainscore_core.memory as memory
    rng = np.random.default_rng(5)
    root = tmp_path / 'ragged'
    _package(root, 'sub-01', [_region(rng, 'cortex', 'aparcaseg', 80)], seed=3)
    _package(root, 'sub-02', [_region(rng, 'cortex', 'aparcaseg', 80)], seed=4, images=IMAGES[:90])
    model = lambda: _model(cortex=('early', 'middle', 'late'), units=150)
    expected = brainscore.score(model(), _feature_form(root), check_mem=False)
    whole = brainscore.score(model(), _benchmark('cortex', root), check_mem=False)
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 1)       # the host holds one layer at most
    parts = brainscore.score(model(), _benchmark('cortex', root), check_mem=False)
    assert parts.attrs['neuroid_parts'] == 3 and whole.attrs['neuroid_parts'] == 1
    assert whole.attrs['per_participant']['sub-02']['n_images'] == 90
    assert float(parts).hex() == float(whole).hex()
    assert float(whole) == pytest.approx(float(expected), rel=1e-6)
    for name in ('sub-01', 'sub-02'):
        assert whole.attrs['per_participant'][name]['median_r'] == pytest.approx(
            expected.attrs['per_participant'][name]['median_r'], rel=1e-6)


def _two_parts_of(layer_names):
    """A subject that answers ``neural:cortex`` in two parts after it read every row; part ``i`` has the layer
    ``layer_names[i]`` (``None``: no layer coordinate)."""
    from brainscore_core import Subject
    from brainscore_core.streaming import StreamEvent

    class TwoParts(Subject):
        identifier = 'two-parts'
        in_channels, out_channels, required_channels = {'vision:image'}, {'neural:cortex'}, set()

        def participate(self, session):
            rows = [event.meta['stimulus_id'] for event in iter(session.next_input, None)
                    if event.channel == 'vision:image']
            values = _Extractor()(pd.DataFrame({'stimulus_id': rows}), ['early']).values
            for index, name in enumerate(layer_names):
                answer = NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords={
                    'stimulus_id': ('presentation', rows),
                    'neuroid_id': ('neuroid', [f'part{index}.{unit}' for unit in range(values.shape[1])]),
                    **({'layer': ('neuroid', [name] * values.shape[1])} if name else {})})
                session.respond(StreamEvent('neural:cortex', answer, None, {'neuroid_part': f'part{index}'}))

        def reset(self):
            pass
    return TwoParts()


@pytest.mark.parametrize('names', [('early', 'early'), (None, None)])
def test_a_layer_given_twice_is_an_error_not_an_overwrite(packaged, names):
    with pytest.raises(ValueError, match='already gave|names no layer'):     # core refuses at respond
        brainscore.score(_two_parts_of(names), _benchmark('cortex', packaged), check_mem=False)


def test_a_participant_named_twice_counts_once(packaged):
    twice = StLaurent2026Things('cortex', ('sub-01', 'sub-01', 'sub-02'), identifier='twice', root=packaged)
    score = brainscore.score(_model(), twice, check_mem=False)
    assert float(score).hex() == float(brainscore.score(_model(), _benchmark('cortex', packaged), check_mem=False)).hex()


def test_the_memory_plan_counts_the_arrays_of_himalaya_on_the_host(packaged, monkeypatch):
    from brainscore.metrics import encoding
    plan = lambda: _benchmark('cortex', packaged).execution_plan.data_bytes
    of_himalaya = lambda: encoding.banded_ridge_bytes(144, 37, 40, len(things_benchmark.CORTEX_ALPHAS), 80)  # 180 images
    counted = {}
    for backend in ('torch_cuda', 'numpy'):
        monkeypatch.setattr(encoding, '_himalaya_backend', lambda backend=backend: backend)
        counted[backend] = plan(), of_himalaya()
    assert counted['numpy'][0] - counted['torch_cuda'][0] == counted['numpy'][1] - counted['torch_cuda'][1]
    assert counted['numpy'][1] > counted['torch_cuda'][1] > 0      # with CUDA, the arrays it keeps on the host


def test_the_memory_plan_counts_the_target_and_the_data_it_reads(tmp_path, packaged):
    """2000 cortex voxels (at 80 a fixed cost of the reading, about 0.14 MB, is a large part of the peak)."""
    import tracemalloc
    rng = np.random.default_rng(5)
    root = tmp_path / 'wide'
    for name, seed in (('sub-01', 3), ('sub-02', 4)):
        _package(root, name, [_region(rng, 'V1', 'retinoVisionNpythy', 60), _region(rng, 'cortex', 'aparcaseg', 2000)],
                 seed=seed)
    benchmark = _benchmark('cortex', root)
    plan = benchmark.execution_plan
    assert benchmark.execution_plan.n_targets == 2000                       # the cortex voxels of the made-up participants
    tracemalloc.start()
    kept = [things_benchmark._data(name, None, region='cortex', root=root, participants=('sub-01', 'sub-02'))
            for name in ('sub-01', 'sub-02')]
    held, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(kept) == 2 and held <= plan.data_bytes and peak <= plan.data_peak_bytes

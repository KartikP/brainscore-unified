"""The THINGS-fMRI whole-brain benchmark on a small made-up packaged folder (no download, no real model)."""
import hashlib
import json
import zlib

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore import BrainScoreModel
from brainscore.benchmarks import across_trial_variance, region_score
from brainscore.benchmarks.hebart2023 import benchmark as things_benchmark
from brainscore.benchmarks.hebart2023.benchmark import Hebart2023Things
from brainscore.data.hebart2023 import data as things_data
from brainscore.data.hebart2023.data_packaging.package import session_assembly
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly

pytestmark = pytest.mark.unit

N_LATENT, SESSIONS, REPEATS = 6, 12, 12
CONCEPTS = [f'concept{c:02d}' for c in range(10)]
FIT = [f'{concept}_{k:02d}a' for concept in CONCEPTS for k in range(1, 7)]           # 60 images, each shown once
TEST = [f'{concept}_13s' for concept in CONCEPTS]                                   # 10 images, once per session
IMAGES = sorted(FIT + TEST)
LATENT = dict(zip(IMAGES, np.random.default_rng(0).standard_normal((len(IMAGES), N_LATENT))))
# The voxels of a participant: their released nc_testset (read by no step) and region. Voxels 0 and 1 have a signal in
# the odd or in the even sessions only: each counts in the other half only. Voxels 2 and 3 have
# almost only noise in the test images: a reliability of 0; voxel 4 is constant over the fit rows and voxel 5 has a trial that is not a number
# (both not fitted).
NC = np.array([0.0, 0.0, 99.0, np.nan, 50.0, 50.0] + list(np.linspace(12, 80, 18)))
REGION = ['other', 'V1', 'V1', 'other', 'other', 'lFFA'] + ['V1'] * 6 + ['lFFA'] * 6 + ['other'] * 6


class _Extractor:
    """The made-up model: each layer answers a fixed linear map of the image's latent features."""

    identifier = 'made-up-things-fmri-extractor'
    independent_layers = True

    def __call__(self, stimuli, layers):
        latent = np.array([LATENT[i] for i in stimuli['stimulus_id']])
        blocks = [latent @ np.random.default_rng(zlib.crc32(layer.encode())).standard_normal((N_LATENT, 8))
                  for layer in layers]
        return NeuroidAssembly(np.concatenate(blocks, axis=1), dims=['presentation', 'neuroid'], coords={
            **{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
            'layer': ('neuroid', [layer for layer in layers for _ in range(8)]),
            'neuroid_id': ('neuroid', [f'{layer}.{unit}' for layer in layers for unit in range(8)])})


def _model():
    from brainscore.selection import CompositeSelector
    return BrainScoreModel('made-up-things-fmri', region_layer_map={
        'cortex': CompositeSelector((('early', None), ('late', None)))}, extractor={'vision': _Extractor()})


def _sessions(seed: int, change=None) -> list:
    """The trials of each session: 5 fit images and the 10 test images, in a shuffled order; a voxel's response is a
    fixed map of the image's latent features plus noise."""
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal((N_LATENT, len(NC)))
    trials, fit = [], rng.permutation(FIT)
    for session in range(1, SESSIONS + 1):
        shown = [(image, 'train') for image in fit[(session - 1) * 5:session * 5]] + [(image, 'test') for image in TEST]
        for place in rng.permutation(len(shown)):
            image, kind = shown[place]
            image = str(image)      # numpy's permutation gives np.str_, a trial table gives str
            trials.append({'stimulus_id': image, 'concept': image.rsplit('_', 1)[0], 'trial_type': kind,
                           'split': 'fit' if kind == 'train' else 'test', 'session': session, 'run': 1,
                           'repetition': session if kind == 'test' else 1, 'trial_id': len(trials)})
    table = pd.DataFrame(trials)
    values = np.array([LATENT[image] @ weights for image in table['stimulus_id']])
    odd, test = (table['session'] % 2 == 1).to_numpy(), (table['split'] == 'test').to_numpy()
    values[test & ~odd, 0] = values[test & odd, 1] = 0
    values = values + 0.5 * rng.standard_normal(values.shape)
    # Almost no signal in the test images: the large part of the trials of an image in a half adds to 0.
    sign = np.where((table['session'] - 1) // 2 % 2 == 0, 1.0, -1.0)
    size = table['stimulus_id'].map({image: 1.0 + place for place, image in enumerate(IMAGES)}).to_numpy()
    values[np.ix_(test, [2, 3])] = 0.1 * values[np.ix_(test, [2, 3])] + (sign * size)[test, None]
    values[:, 4] = np.where(table['split'] == 'fit', 3.0, values[:, 4])     # constant over the fit rows
    values[7, 5] = np.nan                                                    # one trial that is not a number
    if change is not None:
        change(table, values)
    return [(table[table['session'] == s], values[(table['session'] == s).to_numpy()]) for s in range(1, 13)]


def _write(root, participant: str, seed: int, change=None) -> list:
    folder = root / participant
    sessions = _sessions(seed, change)
    for session, (rows, values) in enumerate(sessions, start=1):
        path = folder / f'ses-{session:02d}' / 'trials.nc'
        path.parent.mkdir(parents=True, exist_ok=True)
        session_assembly(values, rows, np.arange(len(NC)), participant,
                         {'file': 'made-up.h5', 'checksum': 'md5:0'}).to_netcdf(path)
    pd.DataFrame({'voxel_id': np.arange(len(NC)), 'nc_testset': NC, 'region': REGION}).to_csv(
        folder / 'voxels.csv', index=False)
    (folder / 'layout.json').write_text(json.dumps({'voxels': len(NC)}))
    return sessions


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
    monkeypatch.setattr(things_data, 'IMAGE_CHECKSUMS', (record,))
    root = tmp_path / 'packaged'
    root.mkdir()
    pd.DataFrame({'stimulus_id': IMAGES, 'concept': [i.rsplit('_', 1)[0] for i in IMAGES],
                  'split': ['test' if i in TEST else 'fit' for i in IMAGES]}).to_csv(root / 'stimuli.csv', index=False)
    for seed, participant in enumerate(('sub-01', 'sub-02'), start=1):
        _write(root, participant, seed)
    return root


def _benchmark(root, participants=('sub-01', 'sub-02')):
    return Hebart2023Things(participants, identifier='Hebart2023-fMRI-things-cortex', root=root)


def _score(root, participants=('sub-01', 'sub-02')):
    return brainscore.score(_model(), _benchmark(root, participants), check_mem=False)


def _halves(seed):
    """The test trials of the made-up participant ``seed`` in each half: test images x 6 sessions x voxels."""
    cube = np.stack([values[[list(rows['stimulus_id']).index(image) for image in TEST]]
                     for rows, values in _sessions(seed)], axis=1).astype(np.float32)
    return cube[:, 0::2], cube[:, 1::2]


def test_every_voxel_is_a_row_and_counts_in_a_half_by_the_reliability_in_the_other_half(packaged):
    score = _score(packaged)
    table = score.attrs['unit_scores']
    assert score.attrs['participants'] == ['sub-01', 'sub-02'] and score.attrs['normalized']
    assert list(table['fold'].values) == ['odd sessions', 'even sessions']
    for seed, participant in enumerate(('sub-01', 'sub-02'), start=1):
        rows = table['participant'].values == participant
        assert np.array_equal(table['index'].values[rows], np.arange(len(NC)))       # every voxel, by voxel_id
        assert list(table['region'].values[rows]) == REGION and set(table['space'].values) == {'native-T1w'}
        counted, r, ceiling = (table[name].values[:, rows] for name in ('counted', 'r', 'ceiling'))
        measured = np.arange(len(NC)) != 5                     # voxel 5 has a trial that is not a number
        reliability = np.stack([across_trial_variance(half[:, :, measured], trials_are='repetition')
                                for half in _halves(seed)])
        np.testing.assert_allclose(ceiling[:, measured], reliability, rtol=1e-5, atol=1e-7)
        assert np.isnan(ceiling[:, 5]).all() and np.isnan(r[:, [4, 5]]).all()
        assert np.array_equal(counted[:, measured], (reliability[::-1] > 0.1) & np.isfinite(r[:, measured]))
        assert counted[:, 0].tolist() == [False, True] and counted[:, 1].tolist() == [True, False]
        assert not counted[:, 2:6].any() and counted[:, 6:].all() and np.isfinite(r[:, 6:]).all()
        facts = score.attrs['per_participant'][participant]
        assert facts['n_voxels'] == len(NC) and facts['n_voxels_above_limit'] == [20, 20]
        assert facts['n_voxels_not_fitted'] == 2 and facts['n_voxels_scored'] == [19, 19]
        assert facts['n_images_fitted'] == 60 and facts['n_images_scored'] == 10
        assert facts['value'] == pytest.approx(np.mean(facts['fold_values']), rel=1e-12)
    assert region_score(score) == float(score)                  # the number from the table, to the bit
    assert float(score) > 0 and float(score.attrs['raw']) > 0.5      # a model with the signal
    assert score.attrs['ceiling'].attrs == {'status': 'unbiased', 'estimator': 'across_trial_variance',
                                            'trials': 'repetition'}


@pytest.mark.parametrize('changed', [0, 1])
def test_no_trial_both_selects_a_voxel_and_scores_it(packaged, changed):
    """Other test trials in one half of the sessions move the selection of the other half, and the r and the ceiling of
    their own half, and nothing else."""
    stimuli = brainscore.load_stimulus_set('hebart2023-things-fmri', root=packaged)
    before = things_benchmark._data('sub-01', stimuli, root=packaged)

    def other_trials(table, values):
        rows = ((table['split'] == 'test') & (table['session'] % 2 == 1 - changed)).to_numpy()
        values[np.ix_(rows, np.arange(len(NC)) != 5)] = np.random.default_rng(9).standard_normal((rows.sum(), len(NC) - 1))
    _write(packaged, 'sub-01', 1, other_trials)
    after = things_benchmark._data('sub-01', stimuli, root=packaged)
    same, scored = 1 - changed, changed
    for name in ('half_targets', 'ceiling'):
        assert np.array_equal(np.asarray(before[name])[same], np.asarray(after[name])[same], equal_nan=True)
        assert not np.array_equal(np.asarray(before[name])[scored], np.asarray(after[name])[scored], equal_nan=True)
    assert np.array_equal(before['selected'][scored], after['selected'][scored])      # selected by the half not changed
    assert not np.array_equal(before['selected'][same], after['selected'][same])
    assert np.array_equal(before['target'], after['target'], equal_nan=True)
    assert np.isnan(before['target'][before['test']]).all()        # no test row in the target of the fit


def test_a_mask_on_region_or_on_rows_is_the_same_rule_on_fewer_voxels(packaged):
    score = _score(packaged)
    table = score.attrs['unit_scores']
    r, ceiling, counted = (table[name].values for name in ('r', 'ceiling', 'counted'))
    participants = table['participant'].values

    def by_hand(selected):
        values = []
        for participant in ('sub-01', 'sub-02'):
            of_halves = []
            for half in (0, 1):
                rows = selected & counted[half] & (participants == participant)
                m, c = np.median(r[half][rows]), np.median(ceiling[half][rows])
                of_halves.append(float(np.sign(m) * m * m / c))
            values.append(float(np.mean(of_halves)))
        return float(np.mean(values))
    assert region_score(score, {'region': 'V1'}) == by_hand(table['region'].values == 'V1')
    stricter = np.arange(len(participants)) % 2 == 0            # any mask of the rows
    assert region_score(score, stricter) == by_hand(stricter)
    assert region_score(score, stricter) != float(score)


def test_a_mask_of_only_rows_that_do_not_count_is_a_clear_error(packaged):
    score = _score(packaged)
    table = score.attrs['unit_scores']
    only = np.isin(table['index'].values, [2, 3])             # no signal
    assert not table['counted'].values[:, only].any() and np.isfinite(table['r'].values[:, only]).all()
    with pytest.raises(ValueError, match='none counts'):
        region_score(score, only)
    mixed = np.isin(table['index'].values, [2, 3, 10, 11])     # the counted rows decide
    assert np.isfinite(region_score(score, mixed))


def test_the_test_rows_of_a_half_are_the_mean_of_its_6_trials_scaled_with_the_fit_rows(packaged):
    stimuli = brainscore.load_stimulus_set('hebart2023-things-fmri', root=packaged)
    part = things_benchmark._data('sub-01', stimuli, root=packaged)
    sessions = _sessions(1)
    table = pd.concat([rows for rows, _ in sessions])
    values = np.concatenate([v for _, v in sessions])
    fit_ids = set(table.loc[table['split'] == 'fit', 'stimulus_id'])
    assert not fit_ids & set(part['stimulus_id'][part['test']])          # no test image is a fit row
    assert set(part['stimulus_id'][~part['test']]) == fit_ids
    voxel = 9
    raw = {image: values[(table['stimulus_id'] == image).to_numpy(), voxel] for image in IMAGES}
    fit = np.array([raw[image][0] for image in part['stimulus_id'][~part['test']]], dtype=np.float32)
    mean, spread = fit.astype(float).mean(), fit.astype(float).std()
    for image, row in zip(part['stimulus_id'], part['target'][:, voxel]):
        assert len(raw[image]) == (REPEATS if image in TEST else 1)
        assert np.isnan(row) if image in TEST else row == pytest.approx((raw[image][0] - mean) / spread, rel=1e-5, abs=1e-6)
    for half in (0, 1):                             # the trials of ``raw`` are in the order of the sessions
        for image, row in zip(part['stimulus_id'][part['test']], part['half_targets'][half][:, voxel]):
            assert row == pytest.approx((raw[image][half::2].mean() - mean) / spread, rel=1e-5, abs=1e-6)
    assert list(part['fitted'][:6]) == [True, True, True, True, False, False]


def test_an_absent_repeat_or_a_test_image_among_the_fit_trials_stops_the_reading(packaged):
    stimuli = brainscore.load_stimulus_set('hebart2023-things-fmri', root=packaged)

    def one_fit(table, values):          # a test image's trial marked as a fit trial
        table.loc[table.index[table['split'] == 'test'][0], 'split'] = 'fit'
    _write(packaged, 'sub-02', 2, one_fit)
    with pytest.raises(ValueError, match='a trial of a test image is a fit trial'):
        things_benchmark._data('sub-02', stimuli, root=packaged)

    def absent(table, values):           # the trial of session 12 of one test image shows a fit image instead
        rows = table.index[(table['stimulus_id'] == TEST[0]) & (table['session'] == 12)]
        table.loc[rows, ['stimulus_id', 'split', 'trial_type']] = [FIT[0], 'fit', 'train']
    _write(packaged, 'sub-02', 2, absent)
    with pytest.raises(ValueError, match=f'one in each session; for example ({FIT[0]}|{TEST[0]})'):
        things_benchmark._data('sub-02', stimuli, root=packaged)


def test_another_block_size_changes_r_only_by_float32_rounding(monkeypatch):
    """The value is defined with ``VOXEL_BLOCK``: each block is its own search, and in float32 another block size can
    round differently. A case where it does (seed 4, 22 voxels, himalaya's batch 7, one call against blocks of 14):
    the chosen penalty and band weights must be the same for every voxel, and r may differ only by rounding. Tolerance
    1e-5 on r: measured here 2.1e-7 (voxel 19); over 200 such cases at most 6.9e-5 at a penalty of 0.003 (a small
    penalty makes the solve sensitive to rounding), median 6e-8, the choice the same in all; in float64 below 2e-15."""
    from brainscore.metrics import encoding
    assert things_benchmark.VOXEL_BLOCK == 131_072                     # the block size that defines the value
    chosen = []
    real = encoding._chosen
    monkeypatch.setattr(encoding, '_chosen', lambda deltas, best, *rest: chosen.append(
        (np.asarray(deltas, np.float64), np.asarray(best, np.float64))) or real(deltas, best, *rest))
    monkeypatch.setattr(encoding, '_TARGET_BATCH', 7)
    rng = np.random.default_rng(4)
    x = rng.standard_normal((3, 60, 9)).astype(np.float32)
    products = np.einsum('bij,bkj->ibk', x, x)
    target = rng.standard_normal((60, 22)).astype(np.float32)
    part = {'target': target, 'half_targets': np.stack([target[45:]] * 2), 'test': np.arange(60) >= 45,
            'fitted': np.ones(22, bool), 'concept': np.arange(60), 'response_layers': ['a', 'b', 'c']}
    results = {}
    for block in (10 ** 6, 14):
        monkeypatch.setattr(things_benchmark, 'VOXEL_BLOCK', block)
        chosen.clear()
        r, stated = things_benchmark._fit(products, np.array(['a', 'b', 'c']), part)
        results[block] = (r, stated['voxel_blocks'], np.concatenate([d for d, _ in chosen], axis=1),
                          np.concatenate([b for _, b in chosen]))
    (r_one, n_one, deltas_one, best_one), (r_blocks, n_blocks, deltas_blocks, best_blocks) = results.values()
    assert (n_one, n_blocks) == (1, 2)
    np.testing.assert_array_equal(best_blocks, best_one)               # the same penalty for every voxel
    np.testing.assert_array_equal(deltas_blocks, deltas_one)           # the same band weights
    assert np.all(np.isfinite(r_one)) and np.max(np.abs(r_blocks - r_one)) <= 1e-5


def test_the_images_are_read_only_at_the_things_images_place_and_no_path_is_on_the_score(packaged, tmp_path):
    from brainscore.data import local
    stimuli = brainscore.load_stimulus_set('hebart2023-things-fmri', root=packaged)
    place = local.path('things-images').resolve()
    assert all(place in __import__('pathlib').Path(path).resolve().parents for path in stimuli['image_path'])
    score = _score(packaged, ('sub-01',))
    assert str(tmp_path) not in repr(score.attrs) and 'things-images' not in repr(score.attrs)

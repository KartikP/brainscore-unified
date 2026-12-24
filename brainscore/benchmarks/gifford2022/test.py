"""The THINGS EEG2 benchmark on a small made-up packaged folder (no download, no real model)."""
import hashlib
import zlib

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import brainscore
from brainscore import BrainScoreModel
from brainscore.benchmarks import across_trial_variance, restated
from brainscore.benchmarks.gifford2022 import benchmark as eeg_benchmark
from brainscore.benchmarks.gifford2022.benchmark import Gifford2022Things
from brainscore.data.things_eeg2.data_packaging.package import assembly
from brainscore_core.contract import Subject
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly

pytestmark = pytest.mark.unit

N_LATENT, SENSORS, TIMES = 5, 3, np.arange(-200, 800, 10)
CONCEPTS = [f'made_up_{i:02d}' for i in range(14)]          # 10 training concepts, 4 test concepts
TRAINING = [f'{concept}_{k:02d}b' for concept in CONCEPTS[:10] for k in range(4)]
TEST = [f'{concept}_{k:02d}s' for concept in CONCEPTS[10:] for k in (1, 2)]
LATENT = dict(zip(TRAINING + TEST, np.random.default_rng(0).standard_normal((len(TRAINING + TEST), N_LATENT))))
REPETITIONS = {'training': 4, 'test': 8}
QUIET = 0           # a sensor with no signal: no point of it counts on the training ceiling


class _Extractor:
    """The made-up model: each layer answers a fixed linear map of the image's latent features."""

    identifier = 'made-up-eeg-extractor'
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
    return BrainScoreModel('made-up-eeg', region_layer_map={'cortex': CompositeSelector((('early', None),
                                                                                          ('late', None)))},
                           extractor={'vision': _Extractor()})


def _trials(images, repetitions, rng, weights):
    """images x repetitions x sensors x times: the latent features through each sensor's weights, from 60 ms on,
    largest at 110 ms, and noise; sensor QUIET is noise only."""
    gain = (0.5 + np.exp(-((TIMES - 110) / 80.0) ** 2)) * (TIMES >= 60)
    clean = np.einsum('il,ls,t->ist', np.array([LATENT[i] for i in images]), weights, gain)
    clean[:, QUIET] = 0
    return clean[:, None] + 0.5 * rng.standard_normal((len(images), repetitions, SENSORS, len(TIMES)))


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    return _package(tmp_path, TRAINING)


def _package(tmp_path, training):
    """The made-up packaged folder, with the training images in the order ``training``."""
    rows = []
    for split, images in (('training', training), ('test', TEST)):
        for index, image in enumerate(images):
            concept = image.rsplit('_', 1)[0]
            path = tmp_path / 'home' / 'things-images' / concept / f'{image}.jpg'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(image.encode())
            rows.append({'split': split, 'image_index': index, 'stimulus_id': image, 'concept': f'{index:05d}_{concept}',
                         'things_concept': concept, 'file': f'{concept}/{image}.jpg', 'bytes': len(image),
                         'sha256': hashlib.sha256(image.encode()).hexdigest()})
    root = tmp_path / 'packaged'
    root.mkdir()
    pd.DataFrame(rows).to_csv(root / 'stimuli.csv', index=False)
    for seed, participant in enumerate(('sub-01', 'sub-02')):
        rng = np.random.default_rng(seed + 1)
        weights = rng.standard_normal((N_LATENT, SENSORS))
        for split, images in (('training', training), ('test', TEST)):
            eeg = {'preprocessed_eeg_data': _trials(images, REPETITIONS[split], rng, weights),
                   'ch_names': [f'O{i}' for i in range(SENSORS)], 'times': TIMES / 1000}
            assembly(eeg, [row for row in rows if row['split'] == split], participant, 'made-up', '0'
                     ).to_netcdf(root / f'{participant}_{split}.nc')
    return root


def _benchmark(root, participants=('sub-01', 'sub-02'), **options):
    return Gifford2022Things(participants, identifier='Gifford2022-EEG-things', root=root, **options)


def test_a_model_whose_layers_carry_the_signal_scores_near_its_ceiling_and_states_the_time_points(packaged):
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert score.attrs['participants'] == ['sub-01', 'sub-02'] and score.attrs['normalized']
    assert 0.6 < float(score) < 1.3         # a point of the quiet sensor that counts by chance stays in both medians
    assert score.attrs['n_time_bins'] == 44 and score.attrs['window_ms'] == [60, 500]
    facts = score.attrs['per_participant']['sub-01']
    assert facts['n_points'] == SENSORS * 44 and facts['n_time_bins_scored'] <= 44
    assert facts['n_images_fitted'] == len(TRAINING) and facts['n_images_scored'] == len(TEST)
    assert score.attrs['time_course_ms'][0] >= 60 and score.attrs['peak_time_ms'] in score.attrs['time_course_ms']
    assert set(score.attrs['window_means']) == {'60-150', '150-300', '300-500'}
    assert score.attrs['bands'] == ['early', 'late'] and set(score.attrs['fit_chosen']['band_weights']) == {
        'early', 'late'}
    assert score.attrs['fit_search']['memory']['Ks_in_cpu'] and score.attrs['fit_search']['memory']['n_alphas_batch'] == 1


def test_a_point_counts_only_with_a_training_ceiling_above_zero(packaged):
    """The quiet sensor has no signal: its points have no training ceiling above 0 (most of them; a noise estimate
    can be above 0 by chance), and the points it leaves are stated."""
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    for name in ('sub-01', 'sub-02'):
        facts = score.attrs['per_participant'][name]
        assert facts['n_points_counted'] < facts['n_points']
    assert score.attrs['n_points_counted'] == sum(score.attrs['per_participant'][name]['n_points_counted']
                                                  for name in ('sub-01', 'sub-02'))


def test_the_ceilings_are_the_across_trial_variance_of_the_repetitions_that_make_the_target(packaged):
    part = eeg_benchmark._data('sub-01', None, root=packaged)
    window = (TIMES >= 60) & (TIMES < 500)
    for split, rows in (('training', ~part['test']), ('test', part['test'])):
        trials = brainscore.load_dataset('things-eeg2', 'sub-01', split, root=packaged).load()
        cube = trials.values[:, :, window].reshape(-1, REPETITIONS[split], SENSORS * window.sum())
        np.testing.assert_allclose(part['target'][rows], cube.mean(axis=1))
        reliability = np.asarray(across_trial_variance(cube, trials_are='repetition'))
        if split == 'training':
            assert np.array_equal(part['counts'], reliability > 0)
        else:
            np.testing.assert_allclose(part['ceiling'], reliability)
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert score.attrs['ceiling'].attrs == {'status': 'unbiased', 'estimator': 'across_trial_variance',
                                            'trials': 'repetition'}


def _part(ceilings):
    """A made-up part: 3 points that count at each time point (ms) of ``ceilings``, with these reliabilities."""
    ceiling = across_trial_variance(np.random.default_rng(0).standard_normal((9, 4, 3 * len(ceilings))),
                                    trials_are='repetition')
    return {'time_ms': np.repeat(list(ceilings), 3), 'counts': np.ones(3 * len(ceilings), dtype=bool), 'n_time_bins': 2,
            'ceiling': restated(ceiling, np.concatenate(list(ceilings.values()))),
            'facts': {'n_points_counted': 3 * len(ceilings), 'n_points': 3 * len(ceilings)}}


@pytest.mark.filterwarnings('error')
def test_a_participant_with_no_time_point_above_a_ceiling_of_0_is_refused_with_the_reason(packaged):
    with pytest.raises(ValueError, match='no time point of the window has a median reliability above 0'):
        eeg_benchmark._value(_benchmark(packaged), np.full(3, 0.5), _part({100: [1.0, 0.0, 0.0]}))
    with pytest.raises(ValueError, match='no sensor-time point that counts has an r'):
        eeg_benchmark._value(_benchmark(packaged), np.full(3, np.nan), _part({100: [1.0, 0.5, 0.5]}))


@pytest.mark.filterwarnings('error')
def test_participants_with_no_time_point_in_common_keep_their_values_and_state_no_shared_course(packaged):
    benchmark, fitted = _benchmark(packaged), {}
    for name, time in (('sub-01', 100), ('sub-02', 200)):
        part, r = _part({time: [0.5, 0.5, 0.5], 300 - time: [1.0, 0.0, 0.0]}), np.full(6, 0.5)
        value, raw, ceiling, facts = eeg_benchmark._value(benchmark, r, part)
        assert (value, raw, float(ceiling)) == (0.5, 0.5, 0.5) and facts['time_course_ms'] == [time]
        assert facts['peak_time_ms'] == time and np.isnan(facts['window_means']['300-500'])
        fitted[name] = part, r
    stated = eeg_benchmark._stated(['early'], fitted, run={'chosen': {}})
    assert stated['time_course_ms'] == [] and 'no time point' in stated['time_course_note']
    assert 'peak_time_ms' not in stated and 'window_means' not in stated


@pytest.mark.parametrize('lowest, tolerance', [(0, None), (0.1, eeg_benchmark.ONE_FIT_TOLERANCE)])
def test_one_fit_for_every_participant_gives_each_the_value_of_its_own_fit(packaged, monkeypatch, lowest, tolerance):
    """The search chooses the same band weights and penalty for each point (equal bit for bit), with every penalty of
    the benchmark. The refit of the weights multiplies by another count of points and rounds otherwise in float32, as
    the matrix library of numpy does it. These made-up kernels have rank 8, so with a penalty near 0 the refit is
    almost singular and makes that rounding large (1e-5 to 1e-4 of the value; 6e-11 of a prediction in float64). So the
    values are compared with the penalties from 0.1 up, within the tolerance that the benchmark states (measured there:
    2e-8 or less with OpenBLAS and with Accelerate)."""
    from himalaya.kernel_ridge import MultipleKernelRidgeCV
    models, fit = [], MultipleKernelRidgeCV.fit

    def keep(self, *arguments, **options):
        models.append(self)
        return fit(self, *arguments, **options)
    monkeypatch.setattr(MultipleKernelRidgeCV, 'fit', keep)
    monkeypatch.setattr(eeg_benchmark, 'ALPHAS', tuple(alpha for alpha in eeg_benchmark.ALPHAS if alpha >= lowest))
    both = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    for place, name in enumerate(('sub-01', 'sub-02')):
        alone = brainscore.score(_model(), _benchmark(packaged, (name,)), check_mem=False)
        width = models[-1].best_alphas_.shape[0]
        for fact in ('best_alphas_', 'cv_scores_', 'deltas_'):
            joint = np.asarray(getattr(models[0], fact))
            joint = joint[place * width:(place + 1) * width] if joint.ndim == 1 else joint[:, place * width:(place + 1) * width]
            assert np.array_equal(joint, np.asarray(getattr(models[-1], fact))), fact
        if tolerance is not None:
            assert both.attrs['per_participant'][name]['value'] == pytest.approx(float(alone), rel=0, abs=tolerance)


def test_the_fit_folds_keep_a_concept_on_one_side_and_never_see_a_test_image(packaged, monkeypatch):
    seen = []
    real = eeg_benchmark.banded_ridge

    def spy(bands, Y_train, train, test, **options):
        seen.append((np.asarray(train), options['groups'], Y_train.shape[1]))
        return real(bands, Y_train, train, test, **options)
    monkeypatch.setattr(eeg_benchmark, 'banded_ridge', spy)
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    (train, groups, targets), = seen                                       # one fit for both participants
    assert train.sum() == len(TRAINING) == len(groups) and targets == score.attrs['n_points']   # every point
    assert not set(groups) & {concept for concept in CONCEPTS[10:]}


class _TextOnly(Subject):
    identifier, in_channels, out_channels = 'text-only', frozenset({'text'}), frozenset({'neural:cortex'})
    calls = 0

    def participate(self, session):
        self.calls += 1

    def reset(self):
        pass


def test_a_text_only_subject_is_not_applicable_before_any_call(packaged):
    subject = _TextOnly()
    score = brainscore.score(subject, _benchmark(packaged))
    assert np.isnan(float(score)) and subject.calls == 0 and score.attrs['status'] == 'N/A'


@pytest.mark.parametrize('identifier', ['Gifford2022-EEG-things', 'Gifford2022-EEG-things-3000'])
def test_the_registered_benchmark_asks_cortex_on_images(identifier):
    benchmark = brainscore.load_benchmark(identifier)
    assert benchmark.identifier == identifier
    assert benchmark.requested_output_channels == {'neural:cortex'}
    assert benchmark.required_input_channels == {'vision:image'} and benchmark.version == 1
    # The benchmark measures a ceiling: its reference text says where it comes from, not "No ceiling".
    assert 'Ceiling: the reliability of each target' in benchmark.ceiling.attrs['reference']


def test_the_memory_plan_counts_the_points_of_every_participant(packaged):
    plan = _benchmark(packaged).execution_plan
    assert plan.n_targets == 2 * SENSORS * 44 and plan.metric_feature_width == len(TRAINING + TEST)


def test_a_fit_the_host_cannot_hold_is_refused_before_it_starts(packaged, monkeypatch):
    from brainscore_core import memory
    called = []
    monkeypatch.setattr(eeg_benchmark, 'banded_ridge', lambda *arguments, **options: called.append(1))
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 1000)
    with pytest.raises(memory.MemoryError, match='2 bands'):
        brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert not called


def test_the_memory_refusal_names_the_benchmark_that_runs(packaged, monkeypatch):
    from brainscore_core import memory
    monkeypatch.setattr(eeg_benchmark, 'banded_ridge', lambda *arguments, **options: None)
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 1000)
    small = Gifford2022Things(('sub-01', 'sub-02'), identifier='Gifford2022-EEG-things-3000', root=packaged,
                              training_concepts=SMALL)
    with pytest.raises(memory.MemoryError, match=r'^Gifford2022-EEG-things-3000: the fit of 2 bands'):
        brainscore.score(_model(), small, check_mem=False)


SMALL = 5                       # training concepts of the small form: the first 5 of the 10, 4 images each here
SMALL_TRAINING = [image for image in TRAINING if image.rsplit('_', 1)[0] in CONCEPTS[:SMALL]]


def test_a_small_form_fits_on_the_first_concepts_and_scores_the_same_test_images(packaged, monkeypatch):
    seen = []
    real = eeg_benchmark.banded_ridge

    def spy(bands, Y_train, train, test, **options):
        seen.append((np.asarray(train), options['groups']))
        return real(bands, Y_train, train, test, **options)
    monkeypatch.setattr(eeg_benchmark, 'banded_ridge', spy)
    benchmark = _benchmark(packaged, training_concepts=SMALL)
    stimuli = benchmark.stimulus_set
    assert list(stimuli['stimulus_id']) == SMALL_TRAINING + TEST and len(SMALL_TRAINING) == SMALL * 4
    assert stimuli.identifier == f'things-eeg2-{SMALL}-concepts'
    assert set(stimuli.stimulus_paths) == set(SMALL_TRAINING + TEST)
    score = brainscore.score(_model(), benchmark, check_mem=False)
    (train, groups), = seen
    assert train.sum() == len(SMALL_TRAINING) and set(groups) == set(CONCEPTS[:SMALL])
    facts = score.attrs['per_participant']['sub-01']
    assert facts['n_images_fitted'] == len(SMALL_TRAINING) and facts['n_images_scored'] == len(TEST)
    assert np.isfinite(float(score)) and score.attrs['training_concepts'] == SMALL
    assert f'first {SMALL} training concepts' in score.attrs['split']
    assert f'first {SMALL} training concepts' in score.attrs['point_selection']


def test_the_test_split_and_its_targets_do_not_change_with_the_count(packaged):
    full = Gifford2022Things(identifier='x', root=packaged).stimulus_set
    small = Gifford2022Things(identifier='x', root=packaged, training_concepts=SMALL).stimulus_set
    for participant in ('sub-01', 'sub-02'):
        whole = eeg_benchmark._data(participant, full, root=packaged)
        part = eeg_benchmark._data(participant, small, root=packaged, concepts=SMALL)
        assert np.array_equal(whole['stimulus_id'][whole['test']], part['stimulus_id'][part['test']])
        assert np.array_equal(whole['target'][whole['test']], part['target'][part['test']])
        assert np.array_equal(whole['ceiling'], part['ceiling'])
        fitted = ~part['test']
        assert np.array_equal(part['stimulus_id'][fitted], SMALL_TRAINING)
        assert np.array_equal(part['target'][fitted], whole['target'][:len(SMALL_TRAINING)])


def test_the_full_form_is_every_concept_and_states_no_count(packaged):
    benchmark = _benchmark(packaged)
    assert list(benchmark.stimulus_set['stimulus_id']) == TRAINING + TEST
    assert benchmark.stimulus_set.identifier == 'things-eeg2'
    assert 'training_concepts' not in eeg_benchmark._stated_text(None) and eeg_benchmark._stated_text(
        None) is eeg_benchmark.STATED


@pytest.mark.parametrize('count', [4, 0, -1, 4.0, 5.0, True, '300'])
def test_a_count_below_five_concepts_or_not_a_whole_number_is_refused_with_its_reason(count):
    with pytest.raises(ValueError, match='at least 5, because the fit chooses its penalties on 5 inner folds'):
        Gifford2022Things(identifier='x', training_concepts=count)


def test_a_count_above_the_concepts_of_the_data_is_refused(packaged):
    with pytest.raises(ValueError, match='training_concepts: 11, but the training images have 10 concepts'):
        _benchmark(packaged, training_concepts=11).stimulus_set


def test_the_memory_plan_of_a_small_form_counts_its_images(packaged):
    full, small = _benchmark(packaged).execution_plan, _benchmark(packaged, training_concepts=SMALL).execution_plan
    assert small.n_extraction_presentations == small.metric_feature_width == len(SMALL_TRAINING + TEST)
    assert small.n_targets == full.n_targets == 2 * SENSORS * 44
    assert small.data_bytes < full.data_bytes and small.data_peak_bytes < full.data_peak_bytes
    counts = eeg_benchmark._sizes('sub-01', packaged, SMALL)
    assert counts['training'] == len(SMALL_TRAINING) and counts['images'] == len(SMALL_TRAINING + TEST)
    assert counts['trial_values'] == (len(SMALL_TRAINING) * 4 + len(TEST) * 8) * SENSORS * len(TIMES)


def _drop_image(root, split: str, index: int):
    """Remove one image of a split from the stimulus table and all its trials from the EEG of each participant; the
    other images keep their indices, so the images of the data are still those of the stimulus set."""
    table = pd.read_csv(root / 'stimuli.csv')
    table[~((table['split'] == split) & (table['image_index'] == index))].to_csv(root / 'stimuli.csv', index=False)
    for participant in ('sub-01', 'sub-02'):
        path = root / f'{participant}_{split}.nc'
        with xr.open_dataarray(path) as opened:
            trials = opened.load()
        trials.isel(presentation=trials['image_index'].values != index).to_netcdf(path)


@pytest.mark.parametrize('split, index, concepts', [
    ('training', 5, None), ('test', 3, None), ('test', 3, SMALL), ('training', 5, SMALL)])
def test_a_missing_interior_image_is_refused_when_the_stimulus_table_lacks_it_too(packaged, split, index, concepts):
    """Training image 5 is of the second concept, one of the concepts of the small form."""
    _drop_image(packaged, split, index)
    stimuli = eeg_benchmark._stimuli(packaged, concepts)
    assert index not in stimuli['image_index'][stimuli['split'] == split].values
    with pytest.raises(ValueError, match=f'^sub-01 {split}: an image without {REPETITIONS[split]} repetitions'):
        eeg_benchmark._data('sub-01', stimuli, root=packaged, concepts=concepts)


ORDER = [CONCEPTS[i] for i in (7, 2, 9, 0, 5, 1, 8, 3, 6, 4)]     # not sorted
INTERLEAVED = [f'{concept}_{k:02d}b' for k in range(4) for concept in ORDER]   # one image of each concept in turn


def test_a_small_form_selects_the_first_concepts_in_the_order_of_the_stimulus_set(tmp_path, monkeypatch):
    monkeypatch.setenv('BRAINSCORE_DATA_HOME', str(tmp_path / 'home'))
    root = _package(tmp_path, INTERLEAVED)
    selected = [image for image in INTERLEAVED if image.rsplit('_', 1)[0] in ORDER[:SMALL]]
    full, small = eeg_benchmark._stimuli(root, None), eeg_benchmark._stimuli(root, SMALL)
    assert list(small['stimulus_id']) == selected + TEST
    whole = eeg_benchmark._data('sub-01', full, root=root)
    part = eeg_benchmark._data('sub-01', small, root=root, concepts=SMALL)
    fitted, rows = ~part['test'], np.isin(whole['stimulus_id'], selected)
    assert np.array_equal(part['stimulus_id'][fitted], selected)
    assert np.array_equal(part['target'][fitted], whole['target'][rows])
    assert np.array_equal(part['target'][part['test']], whole['target'][whole['test']])


def test_the_small_form_states_that_its_floors_are_not_measured():
    assert eeg_benchmark._stated_text(SMALL)['floors'].startswith('not measured yet for this small form')
    assert eeg_benchmark._stated_text(None)['floors'] == eeg_benchmark.STATED['floors']

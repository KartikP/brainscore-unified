"""The THINGS EEG2 benchmark on a small made-up packaged folder (no download, no real model)."""
import hashlib
import zlib

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore import BrainScoreModel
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
    rows = []
    for split, images in (('training', TRAINING), ('test', TEST)):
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
        for split, images in (('training', TRAINING), ('test', TEST)):
            eeg = {'preprocessed_eeg_data': _trials(images, REPETITIONS[split], rng, weights),
                   'ch_names': [f'O{i}' for i in range(SENSORS)], 'times': TIMES / 1000}
            assembly(eeg, [row for row in rows if row['split'] == split], participant, 'made-up', '0'
                     ).to_netcdf(root / f'{participant}_{split}.nc')
    return root


def _benchmark(root, participants=('sub-01', 'sub-02')):
    return Gifford2022Things(participants, identifier='Gifford2022-EEG-things', root=root)


def test_a_model_whose_layers_carry_the_signal_scores_near_its_ceiling_and_states_the_time_points(packaged):
    score = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    assert score.attrs['participants'] == ['sub-01', 'sub-02'] and score.attrs['normalized']
    assert 0.7 < float(score) < 1.3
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


def test_one_fit_for_every_participant_gives_each_the_value_of_its_own_fit(packaged, monkeypatch):
    """The search chooses the same band weights and penalty for each point (equal bit for bit); the refit of the
    weights multiplies by another count of points and rounds otherwise in float32. On these made-up kernels of
    rank 8 a small penalty makes that rounding large: about 1e-5 of the value (the report states the measured
    difference on real data)."""
    from himalaya.kernel_ridge import MultipleKernelRidgeCV
    models, fit = [], MultipleKernelRidgeCV.fit

    def keep(self, *arguments, **options):
        models.append(self)
        return fit(self, *arguments, **options)
    monkeypatch.setattr(MultipleKernelRidgeCV, 'fit', keep)
    both = brainscore.score(_model(), _benchmark(packaged), check_mem=False)
    for place, name in enumerate(('sub-01', 'sub-02')):
        alone = brainscore.score(_model(), _benchmark(packaged, (name,)), check_mem=False)
        assert both.attrs['per_participant'][name]['value'] == pytest.approx(float(alone), rel=1e-4)
        width = models[-1].best_alphas_.shape[0]
        for fact in ('best_alphas_', 'cv_scores_'):
            joint = np.asarray(getattr(models[0], fact))
            joint = joint[place * width:(place + 1) * width] if joint.ndim == 1 else joint[:, place * width:(place + 1) * width]
            assert np.array_equal(joint, np.asarray(getattr(models[-1], fact)))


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


def test_the_registered_benchmark_asks_cortex_on_images():
    benchmark = brainscore.load_benchmark('Gifford2022-EEG-things')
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

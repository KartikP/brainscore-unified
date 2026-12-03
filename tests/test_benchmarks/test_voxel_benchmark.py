"""The voxel benchmark class through one made-up benchmark: made-up data, a made-up model, ``score()``."""
import zlib

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore import BrainScoreModel
from brainscore.benchmarks import VoxelBenchmark, voxel_score
from brainscore.metrics.encoding import NormalEquations, cross_validated_r, grid_search, group_kfold, ridge
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

pytestmark = pytest.mark.unit

IMAGES = [f'image_{i:02d}' for i in range(40)]
LATENT = dict(zip(IMAGES, np.random.default_rng(0).standard_normal((40, 4))))


class _Extractor:
    identifier = 'made-up-voxel-extractor'

    def __call__(self, stimuli, layers):
        latent = np.array([LATENT[i] for i in stimuli['stimulus_id']])
        blocks = [latent @ np.random.default_rng(zlib.crc32(layer.encode())).standard_normal((4, 8)) for layer in layers]
        return NeuroidAssembly(np.concatenate(blocks, axis=1), dims=['presentation', 'neuroid'], coords={
            **{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
            'layer': ('neuroid', [layer for layer in layers for _ in range(8)]),
            'neuroid_id': ('neuroid', [f'{layer}.{unit}' for layer in layers for unit in range(8)])})


def _stimuli():
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': IMAGES[::-1], 'image_path': [f'{i}.png' for i in IMAGES[::-1]]}))
    stimuli.identifier = 'made-up-voxel-images'
    stimuli.stimulus_paths = dict(zip(stimuli['stimulus_id'], stimuli['image_path']))
    return stimuli


def _data(participant, stimuli):
    """A participant's 30 voxels on its own images (the first 36, in another order than the stimulus set)."""
    if participant == 'p3':
        return {'facts': {'n_voxels': 0}, 'excluded': 'no voxel'}
    rng = np.random.default_rng(int(participant[1:]))
    images = IMAGES[:36]
    target = np.array([LATENT[i] for i in images]) @ rng.standard_normal((4, 30))
    return {'stimulus_id': images, 'target': target + 0.3 * rng.standard_normal(target.shape),
            'test': np.arange(36) >= 27, 'ceiling': np.full(30, 0.9), 'facts': {'n_voxels': 30}}


def _fit(features, layers, part):
    fit = ridge(grid_search([(1.0,), (10.0,)], group_kfold), NormalEquations())
    train, test = ~part['test'], part['test']
    return cross_validated_r(features, part['target'], [(train, test)], fit, groups=np.arange(36))[0], {}


def _value(benchmark, r, part):
    score = voxel_score(benchmark, r, part['ceiling'])
    return float(score), float(score.attrs['raw']), float(score.attrs['ceiling']), {}


def _benchmark(participants=('p1', 'p2', 'p3'), data=_data):
    return VoxelBenchmark('made-up-voxel', region='IT', participants=participants, stimuli=_stimuli, data=data,
                          fit=_fit, value=_value, stated=lambda layers, fitted: {'layers': layers}, bibtex='')


def _model(region='IT'):
    return BrainScoreModel('made-up-voxel', region_layer_map={region: 'early'}, extractor={'vision': _Extractor()})


def test_the_value_is_the_mean_over_the_participants_that_count_and_each_is_stated():
    score = brainscore.score(_model(), _benchmark(), check_mem=False)
    facts = score.attrs['per_participant']
    assert score.attrs['participants'] == ['p1', 'p2'] and facts['p3']['excluded'] == 'no voxel'
    assert float(score) == pytest.approx(np.mean([facts['p1']['value'], facts['p2']['value']]))
    assert float(score) > 0.8 and score.attrs['region'] == 'IT' and score.attrs['layers'] == ['early']


def test_no_participant_that_counts_is_an_error_not_a_score():
    with pytest.raises(ValueError, match='nothing to score'):
        brainscore.score(_model(), _benchmark(participants=('p3',)), check_mem=False)


def test_a_model_without_a_layer_for_the_region_is_not_applicable_before_any_data_is_read():
    def unread(participant, stimuli):
        raise AssertionError('data read for a pair that does not fit')
    score = brainscore.score(_model(region='V1'), _benchmark(data=unread), check_mem=False)
    assert np.isnan(float(score)) and 'neural:IT' in str(score.attrs)

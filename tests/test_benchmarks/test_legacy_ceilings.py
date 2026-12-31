"""The statement on the ceiling of a Brain-Score 2.0 benchmark: attributes only, from one table."""
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from brainscore_core.legacy_facade import mark_legacy_benchmark
from brainscore_core.metrics import Score
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

import brainscore
from brainscore import BrainScoreModel
from brainscore.benchmarks import reference_ceiling
from brainscore.benchmarks._legacy_ceilings import legacy_statement, state_legacy_ceiling

ESTIMATORS = {'internal_consistency': 'split_half', 'ExtrapolationCeiling': 'leave_one_out_prediction'}
# The plugin folders that name an estimator and do not make the ceiling with it (or not of this benchmark).
OTHER_CEILING = {'laion_fmri', 'li2026'}


def _registered(package):
    """(folder, identifiers, source text) of each benchmark plugin, read as text: nothing of the peer is imported."""
    root = Path(importlib.util.find_spec(package).submodule_search_locations[0]) / 'benchmarks'
    for init in sorted(root.glob('*/__init__.py')):
        names = re.findall(r'''^benchmark_registry\[['"]([^'"]+)['"]\]''', init.read_text(), flags=re.M)
        source = '\n'.join(path.read_text() for path in init.parent.rglob('*.py') if 'test' not in path.name)
        yield init.parent.name, names, source


@pytest.mark.parametrize('package', ['brainscore_vision', 'brainscore_language'])
def test_the_table_has_each_benchmark_that_calls_one_of_the_three_estimators_and_no_other(package):
    for folder, names, source in _registered(package):
        named = [estimator for text, estimator in ESTIMATORS.items() if text in source]
        for name in names:
            statement = legacy_statement(name)
            stated = statement.get('estimator')
            if name.endswith('-rdm') and 'RSABenchmark(' in source:
                assert statement['status'] == 'reference' and set(statement) == {'status', 'reference'}, name
            elif named and folder not in OTHER_CEILING and not name.endswith('-accuracy'):
                assert [stated] == named, name
            else:
                assert stated is None, name


@pytest.mark.parametrize('identifier', [
    'Allen2022_fmri.V1-rdm', 'Allen2022_fmri_surface.IT-rdm', 'Allen2022_fmri_surface_4subj.V4-rdm', 'Li2026.IT-rdm'])
def test_the_ceiling_of_an_rdm_benchmark_is_stated_as_a_reference(identifier):
    """The fields of ``reference_ceiling``, but the mark ``bound_to``: a number that is no reliability has no estimator."""
    statement = legacy_statement(identifier)
    own = reference_ceiling(0.4, statement['reference']).attrs
    assert statement == {key: own[key] for key in own if key != 'bound_to'}
    assert 'that participant included' in statement['reference']


@pytest.mark.parametrize('identifier', [
    'Marques2020_FreemanZiemba2013-max_noise', 'Futrell2018-pearsonr', 'Li2026.IT-ridgecv', 'Rajalingham2018-i2n',
    'Hebart2023-fMRI-things-cortex', 'MajajHong2015public.IT-pls-mine', 'Zerbe2026_fmri.V1-rdm-pearson'])
def test_another_benchmark_has_no_statement(identifier):
    assert legacy_statement(identifier) == {}


class _Old:
    """A benchmark in the 2.0 form: it calls the old methods and states no channels."""
    parent = 'IT'
    version = 1
    stimulus_set = StimulusSet({'stimulus_id': ['s0', 's1'], 'sentence': ['one', 'two']})

    def __init__(self, identifier, ceiling):
        self.identifier, self.ceiling = identifier, ceiling

    def __call__(self, candidate):
        from brainscore_core.contract import TaskContext
        from brainscore_core.responses import Choice
        candidate.start_task(TaskContext(response=Choice(['a', 'b'])))
        candidate.look_at(self.stimulus_set)
        score = Score(0.25 / float(self.ceiling))
        score.attrs.update(raw=Score(0.5), ceiling=self.ceiling)
        return score


def _subject():
    return BrainScoreModel(
        'old-words', in_channels={'text'},
        likelihood=lambda prompt, candidates: {c: float(place) for place, c in enumerate(candidates)},
        behavior_map={'behavior:choice': ('likelihood', 'softmax_argmax'),
                      'behavior:probabilities': ('likelihood', 'softmax')})


def test_score_states_the_ceiling_of_an_old_benchmark_and_changes_no_value():
    own = Score(0.8)
    own.attrs['raw'] = Score(xr.DataArray(np.array([0.7, 0.9]), dims=['neuroid']))
    result = brainscore.score(_subject(), mark_legacy_benchmark(_Old('MajajHong2015public.IT-pls', own)),
                              check_mem=False)
    ceiling = result.attrs['ceiling']
    assert float(result) == 0.25 / 0.8 and float(ceiling) == 0.8
    assert {key: ceiling.attrs[key] for key in ('status', 'estimator', 'trials')} == {
        'status': 'unbiased', 'estimator': 'split_half', 'trials': 'repetition'}
    np.testing.assert_array_equal(ceiling.attrs['raw'], own.attrs['raw'])
    assert 'interval' not in result.attrs and set(own.attrs) == {'raw'}      # the benchmark's own object as before


def test_no_statement_for_an_unknown_benchmark_a_plain_number_or_no_ceiling():
    result = brainscore.score(_subject(), mark_legacy_benchmark(_Old('Futrell2018-pearsonr', Score(0.8))),
                              check_mem=False)
    assert result.attrs['ceiling'].attrs == {}
    for attrs in ({}, {'ceiling': None}, {'ceiling': 1}):
        score = Score(0.5)
        score.attrs.update(attrs)
        state_legacy_ceiling(score, 'Blank2014-ridge')
        assert score.attrs == attrs

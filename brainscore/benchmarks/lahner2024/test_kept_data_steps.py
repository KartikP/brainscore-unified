"""The split-half reliability and the participant mean of Lahner2024 are kept in the result store: a second call
reads the same bits, changed data, ids or settings give another key, and with the store off nothing is written."""
import numpy as np
import pytest

from brainscore.benchmarks.lahner2024 import benchmark
from tests.lahner_synthetic import CLIPS, GLM_CLIPS, TEST_CLIPS, glm_assembly, glm_values


@pytest.fixture
def stored(monkeypatch, tmp_path):
    """The store on, in ``tmp_path``; counts the calls of the steps themselves."""
    monkeypatch.setenv('RESULTCACHING_HOME', str(tmp_path))
    monkeypatch.setenv('RESULTCACHING_DISABLE', '0')
    calls = []
    reliability_of = benchmark._reliability_of

    def counted(*args):
        calls.append('reliability')
        return reliability_of(*args)
    monkeypatch.setattr(benchmark, '_reliability_of', counted)
    return calls


def _entries(tmp_path):
    return sorted(path.name for path in tmp_path.rglob('*.pkl'))


def _same(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def test_a_second_reliability_reads_the_same_bits(stored, tmp_path):
    assembly = glm_assembly()
    first = benchmark._split_half_reliability(assembly, stimuli=TEST_CLIPS)
    second = benchmark._split_half_reliability(glm_assembly(), stimuli=TEST_CLIPS)
    _same(second, first)
    assert stored == ['reliability'] and len(_entries(tmp_path)) == 1
    _same(first, benchmark._reliability_of(assembly.squeeze('time_bin', drop=True)
                                           .isel(presentation=np.isin(assembly['stimulus_id'], TEST_CLIPS)).values,
                                           np.asarray(assembly['stimulus_id'].values)[
                                               np.isin(assembly['stimulus_id'], TEST_CLIPS)], 20, 0))


@pytest.mark.parametrize('change', ['a value', 'the stimuli', 'the splits', 'the seed', 'the order'])
def test_a_change_of_an_input_gives_another_reliability_key(stored, tmp_path, change):
    benchmark._split_half_reliability(glm_assembly(), stimuli=TEST_CLIPS)
    values, kwargs, stimuli = glm_values(), {}, TEST_CLIPS
    if change == 'a value':
        values[len(GLM_CLIPS) - 1, 0] += 1.0                  # a presentation of a test-set clip
    elif change == 'the stimuli':
        stimuli = TEST_CLIPS[:-1]
    elif change == 'the splits':
        kwargs = {'n_splits': 3}
    elif change == 'the seed':
        kwargs = {'random_state': 1}
    assembly = glm_assembly(values)
    if change == 'the order':                                 # the same presentations in another order
        assembly = assembly.isel(presentation=slice(None, None, -1))
    benchmark._split_half_reliability(assembly, stimuli=stimuli, **kwargs)
    assert stored == ['reliability'] * 2 and len(_entries(tmp_path)) == 2


def test_the_participant_mean_is_kept(stored, tmp_path):
    ids = CLIPS + TEST_CLIPS
    first = benchmark._participant_mean(glm_assembly(), ids)
    assert len(_entries(tmp_path)) == 1
    _same(benchmark._participant_mean(glm_assembly(), ids), first)
    assert len(_entries(tmp_path)) == 1
    values = glm_values()
    values[0, 3] += 1.0
    changed = benchmark._participant_mean(glm_assembly(values), ids)
    assert len(_entries(tmp_path)) == 2 and changed[0, 3] != first[0, 3]
    benchmark._participant_mean(glm_assembly(), ids[::-1])
    assert len(_entries(tmp_path)) == 3


def test_with_the_store_off_nothing_is_written_and_the_bits_are_equal(stored, tmp_path, monkeypatch):
    on = benchmark._split_half_reliability(glm_assembly(), stimuli=TEST_CLIPS)
    mean_on = benchmark._participant_mean(glm_assembly(), CLIPS)
    for path in tmp_path.rglob('*.pkl'):
        path.unlink()
    monkeypatch.setenv('RESULTCACHING_DISABLE', 'brainscore.benchmarks.lahner2024')
    _same(benchmark._split_half_reliability(glm_assembly(), stimuli=TEST_CLIPS), on)
    _same(benchmark._participant_mean(glm_assembly(), CLIPS), mean_on)
    assert _entries(tmp_path) == [] and stored == ['reliability'] * 2


def test_stored_results_only_still_computes_a_missing_entry(stored, tmp_path, monkeypatch):
    monkeypatch.setenv('RESULTCACHING_CACHEDONLY', '1')
    benchmark._split_half_reliability(glm_assembly(), stimuli=TEST_CLIPS)
    assert stored == ['reliability'] and len(_entries(tmp_path)) == 1


def test_data_whose_bytes_are_not_its_values_is_not_kept(stored, tmp_path):
    """An object array holds pointers, and its text is cut short: a changed element must not read the old mean."""
    import xarray
    values = np.ones((1, 10, 110), dtype=object)
    data = xarray.DataArray(values, dims=('time_bin', 'neuroid', 'presentation'),
                            coords={'stimulus_id': ('presentation', ['a'] * 110)})
    assert benchmark._participant_mean(data, ['a'])[0, 5] == 1
    data.values[0, 5, 55] = 111
    assert benchmark._participant_mean(data, ['a'])[0, 5] == 2
    assert _entries(tmp_path) == []

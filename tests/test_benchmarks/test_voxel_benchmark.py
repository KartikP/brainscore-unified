"""The voxel benchmark class through one made-up benchmark: made-up data, a made-up model, ``score()``."""
import types
import zlib

import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore import BrainScoreModel, CompositeSelector
from brainscore.benchmarks import VoxelBenchmark, across_trial_variance, reference_ceiling, restated, voxel_score
from brainscore.benchmarks._ceilings import digest
from brainscore.metrics.encoding import NormalEquations, cross_validated_r, grid_search, group_kfold, ridge
from brainscore_core.metrics import Score
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from tests.benchmark_stand_in import stated, with_labels_of_a_table

pytestmark = pytest.mark.unit

IMAGES = [f'image_{i:02d}' for i in range(40)]
LATENT = dict(zip(IMAGES, np.random.default_rng(0).standard_normal((40, 4))))


class _Extractor:
    identifier = 'made-up-voxel-extractor'
    independent_layers = True        # each layer has the same values recorded alone (a fixed projection)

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
            'test': np.arange(36) >= 27, 'ceiling': stated(np.full(30, 0.9)), 'facts': {'n_voxels': 30}}


def _fit(features, layers, part):
    fit = ridge(grid_search([(1.0,), (10.0,)], group_kfold), NormalEquations())
    train, test = ~part['test'], part['test']
    return cross_validated_r(features, part['target'], [(train, test)], fit, groups=np.arange(36))[0], {}


def _value(benchmark, r, part):
    score = voxel_score(benchmark, r, part['ceiling'])
    return float(score), float(score.attrs['raw']), score.attrs['ceiling'], {}


def _to_the_last_bit(value):
    """One unit in the last place, for two runs that give ``_Extractor`` its rows in other groups: the matrix product
    of a linear algebra library can depend, in the last bit, on the number of rows. Equal groups give equal bits."""
    return pytest.approx(value, rel=0, abs=np.spacing(value))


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


class _TableExtractor(_Extractor):
    """Gives its labels as an extractor of vision does: columns of a table."""

    def __call__(self, stimuli, layers):
        return with_labels_of_a_table(super().__call__(stimuli, layers))


@pytest.mark.parametrize('region_layers', ['early', CompositeSelector((('early', None),))], ids=['layer', 'composite'])
@pytest.mark.parametrize('layers_per_pass', [None, 1])
def test_a_stimulus_table_with_the_text_column_of_pandas_3_gives_the_same_score(region_layers, layers_per_pass):
    """pandas 2.3 has the text dtype of pandas 3 behind an option. With pandas 3 and numpy 2 the labels of the response
    have the text type of numpy 2, which has no cast to a fixed width."""
    def scored(extractor):
        model = BrainScoreModel('made-up-voxel', region_layer_map={'IT': region_layers}, extractor={'vision': extractor})
        options = {} if layers_per_pass is None else {'consume': _joined_consumer, 'layers_per_pass': layers_per_pass}
        benchmark = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data,
                                   fit=_fit, value=_value, stated=lambda layers, fitted: {'layers': layers}, bibtex='',
                                   **options)
        return brainscore.score(model, benchmark, check_mem=False)
    with pd.option_context('future.infer_string', False):
        expected = scored(_Extractor())
    with pd.option_context('future.infer_string', True):
        assert isinstance(_stimuli()['stimulus_id'].dtype, pd.StringDtype)
        score = scored(_TableExtractor())
    assert float(score) == float(expected) and score.attrs['layers'] == expected.attrs['layers'] == ['early']
    assert score.attrs['per_participant'] == expected.attrs['per_participant']


def test_the_reference_text_says_no_ceiling_only_for_a_rule_that_reads_none():
    made = lambda **rule: VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli,
                                         data=_data, fit=_fit, value=_value, stated=lambda layers, fitted: {},
                                         bibtex='', **rule)
    rows = lambda r, part: {'r': r, 'ceiling': part['ceiling'], 'counted': np.isfinite(r), 'space': 's',
                            'index': np.arange(30)}
    assert 'No ceiling' in made(units=rows, unit_rule={'unit_value': 'median'}).ceiling.attrs['reference']
    measured = made(units=rows, unit_rule={'unit_value': 'median', 'ceiling': 'median of the counted units',
                                           'normalization': 'sign(m) * m * m / C'})
    assert 'No ceiling' not in measured.ceiling.attrs['reference']
    assert 'Ceiling: the reliability of each target' in measured.ceiling.attrs['reference']
    # The text enters no value: the score carries the measured ceiling.
    score = brainscore.score(_model(), measured, check_mem=False)
    assert score.attrs['normalized'] and 'reference' not in score.attrs['ceiling'].attrs


def _with_trials(trials_are, value=None):
    """``_benchmark`` with a ceiling from made-up trials; ``trials_are`` can name one kind for each participant."""
    def data(participant, stimuli):
        part = _data(participant, stimuli)
        if 'excluded' in part:
            return part
        rng = np.random.default_rng(int(participant[1:]) + 10)
        trials = part['target'][part['test']][:, None] + rng.standard_normal((9, 4, 30))
        kind = trials_are if isinstance(trials_are, str) else trials_are[participant]
        return {**part, 'ceiling': across_trial_variance(trials, trials_are=kind)}

    def of_voxels(benchmark, r, part):
        score = voxel_score(benchmark, r, part['ceiling'])
        return float(score), float(score.attrs['raw']), score.attrs['ceiling'], {}
    return VoxelBenchmark('made-up-voxel', region='IT', participants=('p1', 'p2', 'p3'), stimuli=_stimuli, data=data,
                          fit=_fit, value=value or of_voxels, stated=lambda layers, fitted: {}, bibtex='')


def test_the_score_states_what_its_ceiling_is_and_an_interval_only_for_a_lower_bound():
    repeated = brainscore.score(_model(), _with_trials('repetition'), check_mem=False)
    assert repeated.attrs['ceiling'].attrs == {'status': 'unbiased', 'estimator': 'across_trial_variance',
                                               'trials': 'repetition'}
    assert 'interval' not in repeated.attrs
    people = brainscore.score(_model(), _with_trials('participant'), check_mem=False)
    assert people.attrs['ceiling'].attrs['status'] == 'lower_bound' and float(people) == float(repeated)
    facts = [people.attrs['per_participant'][name] for name in ('p1', 'p2')]
    u = [np.sign(f['median_r']) * f['median_r'] ** 2 for f in facts]
    low, high = people.attrs['interval']            # the same mean over the participants as the value
    assert low == pytest.approx(np.mean(u)) and high == pytest.approx(np.mean([min(1, f['value']) for f in facts]))
    assert low < high <= float(people)              # the value itself is not clipped


def test_a_mean_of_folds_gives_its_own_interval_or_is_refused():
    def folds(interval):
        def value(benchmark, r, part):
            score = voxel_score(benchmark, r, part['ceiling'])
            return float(score) / 2, float(score.attrs['raw']), score.attrs['ceiling'], interval
        return value
    with pytest.raises(ValueError, match='pass interval too'):
        brainscore.score(_model(), _with_trials('participant', folds({})), check_mem=False)
    score = brainscore.score(_model(), _with_trials('participant', folds({'interval': (0.1, 0.4)})), check_mem=False)
    assert score.attrs['interval'] == pytest.approx((0.1, 0.4))


def test_participants_whose_ceilings_state_different_things_are_refused():
    with pytest.raises(ValueError, match='state different things'):
        brainscore.score(_model(), _with_trials({'p1': 'participant', 'p2': 'repetition'}), check_mem=False)


def _with_ceilings(change, made=lambda number: reference_ceiling(number, 'the accuracy of 12 people')):
    """Two participants with a raw value of 0.3 and the ceilings 0.6 and 0.8; ``change`` gives the ceiling that the
    value part returns."""
    def value(benchmark, r, part):
        ceiling = change(made(part['number']))
        return 0.3 ** 2 / float(ceiling), 0.3, ceiling, {}
    return VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, fit=_fit, value=value, bibtex='',
        data=lambda participant, stimuli: {**_data(participant, stimuli), 'number': {'p1': 0.6, 'p2': 0.8}[participant]},
        stated=lambda layers, fitted: {})


@pytest.mark.parametrize('change', [
    lambda c: c.copy(data=np.asarray(c) * 0.5), lambda c: c * 0.5, lambda c: Score(float(c) * 0.5, attrs=c.attrs),
    lambda c: float(c) * 0.5], ids=['copy', 'arithmetic', 'attrs', 'plain'])
def test_a_participant_ceiling_that_changed_after_its_statement_is_refused(change):
    """The mean over the participants gets a new mark, so each participant's ceiling is checked first."""
    score = brainscore.score(_model(), _with_ceilings(lambda ceiling: ceiling), check_mem=False)
    assert float(score) == pytest.approx(0.13125) and float(score.attrs['ceiling']) == pytest.approx(0.7)
    assert score.attrs['ceiling'].attrs == {'status': 'reference', 'reference': 'the accuracy of 12 people'}
    with pytest.raises(ValueError, match=r'restated\(ceiling, value\)'):
        brainscore.score(_model(), _with_ceilings(change), check_mem=False)
    of_purpose = _with_ceilings(lambda ceiling: restated(ceiling, change(ceiling)))
    assert float(brainscore.score(_model(), of_purpose, check_mem=False).attrs['ceiling']) == pytest.approx(0.35)


def test_the_ceiling_of_a_participant_from_voxel_score_keeps_a_mark_that_is_checked():
    seen = []

    def value(change):
        def of_voxels(benchmark, r, part):
            score = voxel_score(benchmark, r, part['ceiling'])
            seen.append(score.attrs['ceiling'])
            return float(score), float(score.attrs['raw']), change(score.attrs['ceiling']), {}
        return of_voxels
    score = brainscore.score(_model(), _with_trials('repetition', value(lambda ceiling: ceiling)), check_mem=False)
    assert len(seen) == 2 and all(ceiling.attrs['bound_to'] == digest(ceiling) for ceiling in seen)
    assert 'bound_to' not in score.attrs['ceiling'].attrs
    with pytest.raises(ValueError, match='is not made for its number'):
        brainscore.score(_model(), _with_trials('repetition', value(
            lambda ceiling: ceiling.copy(data=np.asarray(ceiling) * 0.5))), check_mem=False)


@pytest.mark.parametrize('when', ['value', 'units'])
def test_a_later_step_of_the_benchmark_cannot_change_a_checked_participant_ceiling(when):
    """The class keeps its own copy of the ceiling it checked: what the parts do to their object later reaches neither
    the number nor what it says."""
    seen = []

    def spoil():
        for ceiling in seen:
            ceiling.values[...] = 0.2
            ceiling.attrs.update(reference='changed')

    def value(benchmark, r, part):
        score = voxel_score(benchmark, [0.3, 0.3], restated(reference_ceiling(0.8, 'people'), [0.8, 0.8]))
        if when == 'value':
            spoil()
        seen.append(score.attrs['ceiling'])
        return float(score), float(score.attrs['raw']), seen[-1], {}

    def units(r, part):
        if when == 'units':         # after the value of the same participant
            spoil()
        return {'r': r, 'counted': np.isfinite(r), 'space': 's', 'index': np.arange(len(r))}
    score = brainscore.score(_model(), VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data, fit=_fit, value=value,
        stated=lambda layers, fitted: {}, bibtex='', units=units, unit_rule={'unit_value': 'median'}), check_mem=False)
    assert float(seen[0]) == 0.2                    # the object of the benchmark did change
    assert float(score) == pytest.approx(0.1125) and float(score.attrs['ceiling']) == 0.8
    assert score.attrs['ceiling'].attrs == {'status': 'reference', 'reference': 'people'}


def test_no_participant_that_counts_is_an_error_not_a_score():
    with pytest.raises(ValueError, match='nothing to score'):
        brainscore.score(_model(), _benchmark(participants=('p3',)), check_mem=False)


def test_a_model_without_a_layer_for_the_region_is_not_applicable_before_any_data_is_read():
    def unread(participant, stimuli):
        raise AssertionError('data read for a pair that does not fit')
    score = brainscore.score(_model(region='V1'), _benchmark(data=unread), check_mem=False)
    assert np.isnan(float(score)) and 'neural:IT' in str(score.attrs)


def _counting_model(calls):
    class Counting(_Extractor):
        def __call__(self, stimuli, layers):
            calls.append(len(stimuli))
            return super().__call__(stimuli, layers)
    return BrainScoreModel('made-up-voxel', region_layer_map={'IT': 'early'}, extractor={'vision': Counting()})


def test_inputs_version_and_metric_are_stated_by_the_plugin():
    benchmark = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data,
                               fit=_fit, value=_value, stated=lambda layers, fitted: {}, bibtex='',
                               inputs=('vision:image', 'vision:video'), version=3, metric='made-up-metric')
    assert benchmark.required_input_channels == {'vision:image', 'vision:video'}
    assert benchmark.version == 3 and benchmark.requested_output_channels == {'neural:IT'}
    score = brainscore.score(_model(), benchmark, check_mem=False)
    assert score.attrs['metric'] == 'made-up-metric' and score.attrs['benchmark_version'] == 3


def test_sessions_of_fewer_rows_give_the_same_values_and_shared_data_is_read_once():
    whole = brainscore.score(_model(), _benchmark(), check_mem=False)
    reads, calls = [], []

    def counted(participant, stimuli):
        reads.append(participant)
        return _data(participant, stimuli)
    benchmark = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1', 'p2', 'p3'), stimuli=_stimuli,
                               data=counted, fit=_fit, value=_value, stated=lambda layers, fitted: {'layers': layers},
                               bibtex='', rows_per_session=15)
    for _ in range(2):
        assert float(brainscore.score(_counting_model(calls), benchmark, check_mem=False)) == pytest.approx(
            float(whole), abs=1e-12)
    assert reads == ['p1', 'p2', 'p3'] and calls == [15, 15, 10] * 2


def test_a_fit_that_writes_on_its_part_leaves_the_kept_part_unchanged():
    def writing(features, layers, part):
        part['prediction'] = 'written'
        return _fit(features, layers, part)
    benchmark = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data,
                               fit=writing, value=_value, stated=lambda layers, fitted: {}, bibtex='')
    brainscore.score(_model(), benchmark, check_mem=False)
    brainscore.score(_model(), benchmark, check_mem=False)
    assert all('prediction' not in part for part in benchmark._parts.values())


@pytest.mark.parametrize('stated', [(0.5, 0.5, None), (None, 0.5, 0.8)])
def test_a_value_without_its_ceiling_or_a_ceiling_without_its_value_is_refused(stated):
    benchmark = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data,
                               fit=_fit, value=lambda benchmark, r, part: (*stated, {}),
                               stated=lambda layers, fitted: {}, bibtex='')
    with pytest.raises(ValueError, match='value and a ceiling'):
        brainscore.score(_model(), benchmark, check_mem=False)


def test_no_ceiling_gives_the_raw_score():
    benchmark = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data,
                               fit=_fit, value=lambda benchmark, r, part: (None, float(np.nanmedian(r)), None, {}),
                               stated=lambda layers, fitted: {}, bibtex='')
    score = brainscore.score(_model(), benchmark, check_mem=False)
    assert not score.attrs['normalized'] and float(score) == pytest.approx(
        np.mean([score.attrs['per_participant'][p]['median_r'] for p in ('p1', 'p2')]))
    assert 'value' not in score.attrs['per_participant']['p1']


def test_own_stimuli_are_recorded_one_participant_at_a_time_into_what_consume_builds():
    events = []

    def own(participant):
        events.append(f'stimuli {participant}')
        return _stimuli()

    def data(participant, stimuli):
        events.append(f'data {participant}')
        return _data(participant, stimuli)

    def consume(part):
        built = {}

        def add(values, layers, positions):
            events.append(f'add {len(positions)}')
            built.setdefault('rows', []).append(values[:, :4])
            built['layers'] = layers[:4]
        return add, lambda: (np.concatenate(built['rows']), built['layers'])

    def fit(features, layers, part):
        order = {stimulus_id: row for row, stimulus_id in enumerate(_stimuli()['stimulus_id'])}
        return _fit(features[[order[i] for i in part['stimulus_id']]], layers, part)
    benchmark = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1', 'p2'), participant_stimuli=own,
                               data=data, consume=consume, rows_per_session=25, fit=fit, value=_value,
                               stated=lambda layers, fitted: {'layers': layers}, bibtex='')
    score = brainscore.score(_model(), benchmark, check_mem=False)
    assert events[-8:] == ['stimuli p1', 'data p1', 'add 25', 'add 15', 'stimuli p2', 'data p2', 'add 25', 'add 15']
    assert score.attrs['layers'] == ['early'] and benchmark._parts is None
    assert benchmark.execution_plan.n_extraction_presentations == 25


class _Part(dict):
    """A participant part that a weak reference can follow."""


def _own_benchmark(data, consume=None, **arguments):
    def fit(features, layers, part):
        order = {stimulus_id: row for row, stimulus_id in enumerate(_stimuli()['stimulus_id'])}
        return _fit(features[[order[i] for i in part['stimulus_id']]], layers, part)
    return VoxelBenchmark('made-up-voxel', region='IT', participants=('p1', 'p2'), participant_stimuli=lambda p: _stimuli(),
                          data=data, fit=fit, value=_value, stated=arguments.pop('stated', lambda layers, fitted: {}),
                          bibtex='', consume=consume, **arguments)


def test_with_own_stimuli_a_participant_is_freed_before_the_next_is_read():
    import gc
    import weakref
    earlier = []

    def data(participant, stimuli):
        gc.collect()
        assert all(reference() is None for reference in earlier), 'a scored participant is still held'
        part = _Part(_data(participant, stimuli))
        earlier.append(weakref.ref(part))
        return part
    stated = {}
    benchmark = _own_benchmark(data, stated=lambda layers, fitted: stated.update(fitted) or {})
    brainscore.score(_model(), benchmark, check_mem=False)
    assert set(stated) == {'p1', 'p2'} and all(part is None for part, r in stated.values())   # the r stays


def test_a_response_in_table_order_reaches_consume_without_a_copy(monkeypatch):
    from brainscore_core import streaming_helpers
    answered, shared = [], []
    real = streaming_helpers.neural_response

    def recorded(*args, **kwargs):
        answered.append(real(*args, **kwargs))
        return answered[-1]
    monkeypatch.setattr(streaming_helpers, 'neural_response', recorded)

    def consume(part):
        built = {}

        def add(values, layers, positions):
            shared.append(np.shares_memory(values, np.asarray(answered[-1].transpose('presentation', 'neuroid').values)))
            built['values'], built['layers'] = values, layers
        return add, lambda: (built['values'], built['layers'])
    stimuli = _stimuli().sort_values('stimulus_id').reset_index(drop=True)       # the order the extractor answers
    benchmark = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), participant_stimuli=lambda p: stimuli,
                               data=_data, consume=consume, bibtex='', value=_value,
                               fit=lambda features, layers, part: _fit(features[:36], layers, part),
                               stated=lambda layers, fitted: {})
    brainscore.score(_model(), benchmark, check_mem=False)
    assert shared == [True]


def test_the_execution_plan_keeps_no_participant_table():
    import gc
    import weakref
    tables = []

    def own(participant):
        table = _stimuli()
        tables.append(weakref.ref(table))
        return table
    benchmark = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), participant_stimuli=own,
                               data=_data, fit=_fit, value=_value, stated=lambda layers, fitted: {}, bibtex='')
    assert benchmark.execution_plan.n_extraction_presentations == 40
    gc.collect()
    assert tables and all(reference() is None for reference in tables)


def test_parts_without_consume_are_refused():
    with pytest.raises(ValueError, match='layers_per_pass gives each part'):
        VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), participant_stimuli=lambda p: _stimuli(),
                       data=_data, fit=_fit, value=_value, stated=lambda layers, fitted: {}, bibtex='',
                       layers_per_pass=1)


def test_parts_go_to_consume_one_at_a_time_with_shared_stimuli():
    from brainscore.selection import CompositeSelector
    given = []

    def consume(stimuli, parts):
        blocks = {}

        def add(values, layers, positions):
            given.append((sorted(set(layers)), len(positions)))
            for name in dict.fromkeys(layers):
                blocks[name] = values[:, layers == name]
        return add, lambda: (np.concatenate(list(blocks.values()), axis=1), np.repeat(list(blocks), 8))
    fitted_on = []
    joined = dict(stimuli=_stimuli, data=_data, value=_value, bibtex='',
                  stated=lambda layers, fitted: {'layers': layers},
                  fit=lambda features, layers, part: fitted_on.append(features) or _fit(features, layers, part))
    model = lambda: BrainScoreModel('made-up-voxel', extractor={'vision': _Extractor()},
                                    region_layer_map={'IT': CompositeSelector((('early', None), ('late', None)))})
    parts = brainscore.score(model(), VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), consume=consume,
                                                     layers_per_pass=1, **joined), check_mem=False)
    assert given == [(['early'], 40), (['late'], 40)] and parts.attrs['neuroid_parts'] == 2
    whole = brainscore.score(model(), VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), **joined),
                             check_mem=False)
    of_parts, of_whole = fitted_on
    assert of_parts.dtype == of_whole.dtype and np.array_equal(of_parts, of_whole)      # the fit gets equal features
    assert float(parts).hex() == float(whole).hex()
    assert parts.attrs['layers'] == whole.attrs['layers'] == ['early', 'late']


# Repairs of the outside review of stage 1 (F5, F6, F15).

def _row_subject(raw=False, silent=False):
    from brainscore_core import Subject
    from brainscore_core.streaming import StreamEvent

    class RowByRow(Subject):
        identifier = 'row-by-row'
        in_channels, out_channels, required_channels = {'vision:image'}, {'neural:IT'}, set()

        def participate(self, session):
            while (event := session.next_input()) is not None:
                if event.channel != 'vision:image' or silent:
                    continue
                row = _stimuli().set_index('stimulus_id', drop=False).loc[[event.meta['stimulus_id']]]
                answer = _Extractor()(row, ['early'])
                payload = np.asarray(answer.values[0]) if raw else answer
                session.respond(StreamEvent('neural:IT', payload, None, dict(event.meta)))

        def reset(self):
            pass
    return RowByRow()


def _consumer():
    def consume(stimuli, parts):
        kept = {}
        return (lambda values, layers, positions: kept.update(values=values, layers=layers),
                lambda: (kept['values'], kept['layers']))
    return consume


def _row_benchmark(**options):
    return VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data,
                          fit=_fit, value=_value, stated=lambda layers, fitted: {'layers': layers}, bibtex='',
                          consume=_consumer(), **options)


@pytest.mark.parametrize('raw', [False, True])
def test_a_subject_that_answers_one_row_per_event_is_joined_as_without_parts(raw):
    parts = brainscore.score(_row_subject(raw), _row_benchmark(layers_per_pass=1), check_mem=False)
    whole = brainscore.score(_row_subject(raw), _row_benchmark(), check_mem=False)
    assert float(parts).hex() == float(whole).hex()


def test_no_answer_with_parts_asked_is_an_error():
    with pytest.raises(ValueError, match="No emitted events for channel 'neural:IT'"):
        brainscore.score(_row_subject(silent=True), _row_benchmark(layers_per_pass=1), check_mem=False)


@pytest.mark.parametrize('wrong', [0, -1, 1.5, True, '1'])
def test_layers_per_pass_of_a_voxel_benchmark_is_a_positive_int(wrong):
    with pytest.raises(ValueError, match='positive int'):
        _row_benchmark(layers_per_pass=wrong)


# Follow-ups of the second review (NF2, NF3, the plan fields).

def test_the_target_count_is_stated_by_the_plugin_also_with_own_stimuli():
    own = VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), participant_stimuli=lambda p: _stimuli(),
                         data=_data, fit=_fit, value=_value, stated=lambda layers, fitted: {}, bibtex='',
                         execution_plan={'n_targets': lambda: 30})
    assert own.execution_plan.n_targets == 30 and _row_benchmark().execution_plan.n_targets is None


@pytest.mark.parametrize('fields', [{'layers_per_pass': 1}, {'probe_stimuli': None}, {'metric_width': 3}])
def test_plan_fields_the_class_sets_or_does_not_know_are_refused_at_construction(fields):
    with pytest.raises(ValueError, match='execution_plan takes'):
        _row_benchmark(execution_plan=fields)


def test_a_raw_answer_of_several_rows_is_refused_as_without_parts():
    from brainscore_core import Subject
    from brainscore_core.streaming import StreamEvent

    class Table(Subject):
        identifier = 'table'
        in_channels, out_channels, required_channels = {'vision:image'}, {'neural:IT'}, set()

        def participate(self, session):
            while session.next_input() is not None:
                pass
            session.respond(StreamEvent('neural:IT', np.zeros((40, 8)), None, None))

        def reset(self):
            pass
    for options in ({}, {'layers_per_pass': 1}):
        with pytest.raises(ValueError, match='payload ndim 2 not in expected'):     # the channel catalog
            brainscore.score(Table(), _row_benchmark(**options), check_mem=False)


def test_rows_of_one_part_with_other_neuroids_are_refused():
    from brainscore_core import Subject
    from brainscore_core.streaming import StreamEvent

    class Changing(Subject):
        identifier = 'changing'
        in_channels, out_channels, required_channels = {'vision:image'}, {'neural:IT'}, set()

        def participate(self, session):
            for position, event in enumerate(e for e in iter(session.next_input, None) if e.channel == 'vision:image'):
                row = _stimuli().set_index('stimulus_id', drop=False).loc[[event.meta['stimulus_id']]]
                answer = _Extractor()(row, ['early' if position else 'late'])
                session.respond(StreamEvent('neural:IT', answer, None, dict(event.meta)))

        def reset(self):
            pass
    # The exact join of the rows refuses the other neuroid index; each xarray words it in its own order.
    with pytest.raises(ValueError, match="'neuroid' .*not equal|not equal.*'neuroid'"):
        brainscore.score(Changing(), _row_benchmark(layers_per_pass=1), check_mem=False)


def test_layers_per_pass_from_the_host_memory(monkeypatch):
    import brainscore_core.memory as memory
    from brainscore.selection import CompositeSelector
    model = lambda: BrainScoreModel('made-up-voxel', extractor={'vision': _Extractor()},
                                    region_layer_map={'IT': CompositeSelector((('early', None), ('late', None)))})
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 1)
    monkeypatch.setattr(memory, 'check_memory', lambda subject, benchmark, feature_dim=None: 'estimated')
    small = brainscore.score(model(), _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert small.attrs['layers_per_pass'] == 1 and small.attrs['neuroid_parts'] == 2
    assert _row_benchmark(layers_per_pass='memory').execution_plan.layers_per_pass == 1


# Follow-ups of the fourth review (NF5, NF6, NF7).

def _two_layer_model(extractor=None):
    from brainscore.selection import CompositeSelector
    return BrainScoreModel('made-up-voxel', extractor={'vision': extractor or _Extractor()},
                           region_layer_map={'IT': CompositeSelector((('early', None), ('late', None)))})


def _counts(monkeypatch, refuse=False):
    import brainscore_core.memory as memory
    judged = []

    def check(subject, benchmark, feature_dim=None):
        judged.append(benchmark.execution_plan.layers_per_pass)
        if refuse:
            raise memory.MemoryError('made-up refusal')     # the error class of core
        return 'estimated'
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 10 ** 12)
    monkeypatch.setattr(memory, 'check_memory', check)
    return judged


def test_a_benchmark_used_again_plans_one_layer_per_pass_before_its_run(monkeypatch):
    judged = _counts(monkeypatch)
    benchmark = _row_benchmark(layers_per_pass='memory')
    assert brainscore.score(_two_layer_model(), benchmark, check_mem=False).attrs['layers_per_pass'] == 2
    assert judged == [2] and benchmark.execution_plan.layers_per_pass == 1


def test_a_benchmark_scored_twice_gives_the_same_score_and_keeps_no_state_of_a_run(monkeypatch):
    _counts(monkeypatch)
    benchmark = _row_benchmark(layers_per_pass='memory')
    empty = type(benchmark._run_state)()
    first = brainscore.score(_two_layer_model(), benchmark, check_mem=False)
    assert benchmark._run_state == empty
    second = brainscore.score(_two_layer_model(), benchmark, check_mem=False)
    assert benchmark._run_state == empty
    assert float(second) == float(first)
    kept = ('layers_per_pass', 'activation_store', 'per_participant')
    assert {key: second.attrs.get(key) for key in kept} == {key: first.attrs.get(key) for key in kept}


def test_a_refused_count_falls_to_one_layer_which_check_mem_false_overrides(monkeypatch):
    judged = _counts(monkeypatch, refuse=True)
    score = brainscore.score(_two_layer_model(), _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert judged == [2] and score.attrs['layers_per_pass'] == 1


def test_the_width_probe_keeps_the_context_of_the_caller(monkeypatch):
    import contextvars
    _counts(monkeypatch)
    setting = contextvars.ContextVar('made-up-setting', default='unset')
    seen = []

    class Reading(_Extractor):
        def __call__(self, stimuli, layers):
            seen.append((len(stimuli), setting.get()))
            return super().__call__(stimuli, layers)
    setting.set('set by the caller')
    brainscore.score(_two_layer_model(Reading()), _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert (1, 'set by the caller') in seen and (1, 'unset') not in seen


@pytest.mark.parametrize('dtype, held', [('float32', 4), ('float64', 8)])
def test_the_count_from_memory_holds_the_item_size_of_the_probed_layer(monkeypatch, dtype, held):
    import brainscore_core.memory as memory
    judged = []

    class Typed(_Extractor):
        def __call__(self, stimuli, layers):
            return NeuroidAssembly(super().__call__(stimuli, layers).astype(dtype))
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 10 ** 12)
    monkeypatch.setattr(memory, 'check_memory', lambda subject, benchmark, feature_dim=None: judged.append(
        benchmark.execution_plan.activation_dtype_bytes) or 'estimated')
    brainscore.score(_two_layer_model(Typed()), _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert judged == [held]


def _frames(stimuli):
    """Each image shown as two frames (``clip_id``: the image), in the order of the stimulus set."""
    rows = [(f'{image}-f{frame}', image, f'{image}.png') for image in stimuli['stimulus_id'] for frame in (0, 1)]
    frames = StimulusSet(pd.DataFrame(rows, columns=['stimulus_id', 'clip_id', 'image_path']))
    frames.identifier = f'{stimuli.identifier}-frames'
    frames.stimulus_paths = dict(zip(frames['stimulus_id'], frames['image_path']))
    return frames


class _FrameExtractor(_Extractor):
    """The latent of a frame is the latent of its image; ``seen`` counts the rows extracted."""

    def __init__(self, seen):
        self.seen = seen

    def __call__(self, stimuli, layers):
        self.seen.append(list(stimuli['stimulus_id']))
        images = super().__call__(_stimuli().set_index('stimulus_id', drop=False).loc[list(stimuli['clip_id'])], layers)
        return NeuroidAssembly(images.values, dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', list(stimuli['stimulus_id'])),
            **{name: ('neuroid', images[name].values) for name in ('layer', 'neuroid_id')}})


def _per_image(frames, parts):
    """``consume`` of the frame table: the mean of the frames of each image, in the order of the stimulus set."""
    kept = {}

    def finish():
        images = np.asarray(frames['clip_id'])
        return (np.stack([kept['values'][images == image].mean(axis=0) for image in dict.fromkeys(images)]),
                kept['layers'])
    return (lambda values, layers, positions: kept.update(values=values, layers=layers)), finish


def _form_benchmark(inputs=None, **options):
    return VoxelBenchmark('made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data,
                          fit=_fit, value=_value, stated=lambda layers, fitted: {}, bibtex='', consume=_per_image,
                          inputs={'vision:image': (_frames, 'two frames of each image')} if inputs is None else inputs,
                          **options)


def test_a_form_of_the_input_is_shown_probed_counted_and_stated():
    seen = []
    model = BrainScoreModel('made-up-voxel', region_layer_map={'IT': 'early'},
                            extractor={'vision': _FrameExtractor(seen)})
    benchmark = _form_benchmark(execution_plan={'n_extraction_presentations': 80})
    plan = benchmark.execution_plan
    assert plan.n_extraction_presentations == 80 and _form_benchmark().execution_plan.n_extraction_presentations == 40
    assert list(plan.probe_stimuli(model)['stimulus_id']) == ['image_39-f0']     # the first row of the shown table
    score = brainscore.score(model, benchmark, check_mem=False)
    assert seen == [list(_frames(_stimuli())['stimulus_id'])]                     # the frames, once for both
    assert score.attrs['scored_inputs'] == ['vision:image']
    assert score.attrs['input_adaptation'] == 'two frames of each image'
    plain = brainscore.score(_model(), _benchmark(participants=('p1', 'p2')), check_mem=False)
    assert float(score) == float(plain)          # two equal frames average to their image


def test_a_benchmark_shows_one_form_of_its_input():
    """Contract Rule 5.1: one input format per benchmark; a form needs the shared stimuli."""
    with pytest.raises(ValueError, match='one input'):
        _form_benchmark(inputs={'vision:video': (_stimuli, None), 'vision:image': (_frames, 'frames')})
    with pytest.raises(ValueError, match='one input'):
        _form_benchmark(inputs={})
    with pytest.raises(ValueError, match='stimuli every participant saw'):
        VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), participant_stimuli=lambda p: _stimuli(),
                       data=_data, fit=_fit, value=_value, stated=lambda layers, fitted: {}, bibtex='',
                       inputs={'vision:image': (_frames, 'frames')})


def _answering(stimulus_id):
    """A subject whose answer to each image names the stimulus ``stimulus_id(shown)``."""
    from brainscore_core import Subject
    from brainscore_core.streaming import StreamEvent

    class Answering(Subject):
        identifier = 'answering'
        in_channels, out_channels, required_channels = {'vision:image'}, {'neural:IT'}, set()

        def participate(self, session):
            while (event := session.next_input()) is not None:
                if event.channel != 'vision:image':
                    continue
                shown = event.meta['stimulus_id']
                row = _stimuli().set_index('stimulus_id', drop=False).loc[[shown]]
                session.respond(StreamEvent('neural:IT', np.asarray(_Extractor()(row, ['early']).values[0]), None,
                                            dict(event.meta, stimulus_id=stimulus_id(shown))))

        def reset(self):
            pass
    return Answering()


def test_a_response_that_does_not_answer_each_stimulus_once_is_refused():
    with pytest.raises(ValueError, match='exactly once'):
        brainscore.score(_answering(lambda shown: IMAGES[0]), _benchmark(), check_mem=False)
    answered = brainscore.score(_answering(lambda shown: shown), _benchmark(), check_mem=False)
    assert float(answered) == _to_the_last_bit(float(brainscore.score(_model(), _benchmark(), check_mem=False)))



# A response with a value that is not a number is an error of the run (Contract Rule 6.2).

def _binned_model(time_bins=None, spoil=None, times=True, starts=None):
    """The made-up model; ``time_bins=2`` answers with two equal time bins (their mean is the answer without a
    time axis, bit for bit), ``time_bins=0`` with an empty time axis; ``spoil(values)`` writes on the answer of the
    layer 'late'; ``times=False`` gives the bins no start and end; ``starts`` replaces their starts."""
    from brainscore.selection import CompositeSelector

    class Binned(_Extractor):
        def __call__(self, stimuli, layers):
            answer = super().__call__(stimuli, layers)
            coords = {**{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
                      'layer': ('neuroid', list(answer['layer'].values)),
                      'neuroid_id': ('neuroid', list(answer['neuroid_id'].values))}
            values, dims = answer.values.astype(float), ['presentation', 'neuroid']
            if time_bins is not None:
                values, dims = np.repeat(values[:, :, None], time_bins, axis=2), dims + ['time_bin']
            if time_bins is not None and times:
                coords.update(time_bin_start=('time_bin', starts or [70 + 50 * i for i in range(time_bins)]),
                              time_bin_end=('time_bin', [120 + 50 * i for i in range(time_bins)]))
            if spoil is not None and 'late' in layers:
                spoil(values)
            return NeuroidAssembly(values, dims=dims, coords=coords)
    return BrainScoreModel('made-up-voxel', extractor={'vision': Binned()},
                           region_layer_map={'IT': CompositeSelector((('early', None), ('late', None)))})


def _by_layer(stimuli, parts):
    """A consume (shared stimuli: the stimulus set and the kept parts) that keeps each layer's block, in the
    layers' order."""
    blocks = {}

    def add(values, layers, positions):
        for name in dict.fromkeys(layers):
            blocks[name] = values[:, layers == name]
    return add, lambda: (np.concatenate(list(blocks.values()), axis=1),
                         np.concatenate([[name] * block.shape[1] for name, block in blocks.items()]))


def _parts_benchmark(layers_per_pass):
    return VoxelBenchmark('made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data,
                          fit=_fit, value=_value, stated=lambda layers, fitted: {}, bibtex='', consume=_by_layer,
                          layers_per_pass=layers_per_pass)


@pytest.mark.parametrize('layers_per_pass', [None, 1])
@pytest.mark.parametrize('time_bins', [None, 2])
def test_a_finite_response_gives_the_same_value_in_one_event_and_in_parts_with_and_without_time_bins(
        time_bins, layers_per_pass):
    plain = brainscore.score(_binned_model(), _parts_benchmark(None), check_mem=False)
    score = brainscore.score(_binned_model(time_bins), _parts_benchmark(layers_per_pass), check_mem=False)
    assert float(score).hex() == float(plain).hex() and float(plain) > 0.5


@pytest.mark.parametrize('layers_per_pass', [None, 1])
@pytest.mark.parametrize('time_bins, bad_value, bins', [(2, np.nan, 'in 1 of 2 time bins'), (None, np.inf, ''),
                                                        (None, -np.inf, '')])
def test_a_value_that_is_not_a_number_is_an_error_of_the_run_not_a_score(time_bins, bad_value, bins,
                                                                         layers_per_pass):
    def spoil(values):          # the last unit (of 'late') for one stimulus (and in the second time bin)
        values[(3, -1, 1) if time_bins else (3, -1)] = bad_value
    with pytest.raises(ValueError) as error:
        brainscore.score(_binned_model(time_bins, spoil), _parts_benchmark(layers_per_pass), check_mem=False)
    message = str(error.value)
    assert 'made-up-voxel' in message and 'neural:IT' in message and "['late']" in message
    assert 'holds 1 values that are not numbers' in message and bins in message and "['image_36']" in message


@pytest.mark.parametrize('layers_per_pass', [None, 1])
def test_a_response_with_an_empty_time_axis_is_an_error_of_the_run_not_a_score(layers_per_pass):
    with pytest.raises(ValueError, match=r'made-up-voxel: the response on neural:IT has no time bin'):
        brainscore.score(_binned_model(0), _parts_benchmark(layers_per_pass), check_mem=False)


# The outside review of pull request 210.

def test_parts_go_to_consume_in_the_order_of_their_first_answer():
    """``late`` gets every row before ``early``; ``early`` answered first, so it is the first band."""
    from brainscore_core import Subject
    from brainscore_core.streaming import StreamEvent

    class LateFirst(Subject):
        identifier = 'late-first'
        in_channels, out_channels, required_channels = {'vision:image'}, {'neural:IT'}, set()

        def participate(self, session):
            rows = [event.meta['stimulus_id'] for event in iter(session.next_input, None)
                    if event.channel == 'vision:image']
            table = _stimuli().set_index('stimulus_id', drop=False)

            def answer(layer, at):
                session.respond(StreamEvent('neural:IT', _Extractor()(table.loc[at], [layer]), None,
                                            {'neuroid_part': layer}))
            answer('early', rows[:-1])
            answer('late', rows)
            answer('early', rows[-1:])

        def reset(self):
            pass
    given = []

    def consume(stimuli, parts):
        add, finish = _joined_consumer()
        return (lambda values, layers, positions: given.append(layers[0]) or add(values, layers, positions)), finish
    benchmark = lambda **options: VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data, fit=_fit, value=_value,
        stated=lambda layers, fitted: {'layers': layers}, bibtex='', **options)
    score = brainscore.score(LateFirst(), benchmark(layers_per_pass=1, consume=consume), check_mem=False)
    whole = brainscore.score(_two_layer_model(), benchmark(consume=_joined_consumer), check_mem=False)
    assert given == ['early', 'late'] and score.attrs['layers'] == ['early', 'late']
    assert float(score) == _to_the_last_bit(float(whole))           # ``early`` came as 39 rows and 1 row


def _joined_consumer(stimuli=None, parts=None):
    blocks = []

    def add(values, layers, positions):
        blocks.append((values, layers))
    return add, lambda: (np.concatenate([v for v, _ in blocks], axis=1), np.concatenate([l for _, l in blocks]))


def test_the_layer_width_of_the_memory_plan_counts_the_time_bins(monkeypatch):
    import brainscore_core.memory as memory

    class Timed(_Extractor):
        def __call__(self, stimuli, layers):
            response = super().__call__(stimuli, layers)
            return response.expand_dims(time_bin=5).transpose('presentation', 'time_bin', 'neuroid')
    judged = []
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 10 ** 12)
    monkeypatch.setattr(memory, 'check_memory', lambda subject, benchmark, feature_dim=None: judged.append(feature_dim))
    brainscore.score(_two_layer_model(Timed()), _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert judged == [2 * 8 * 5]            # two layers of 8 neuroids and 5 time bins


@pytest.mark.parametrize('layers_per_pass, one_bin', [(None, 12.8), (1, 6.4)])
def test_the_memory_estimate_holds_the_time_bins_of_each_neuroid(monkeypatch, caplog, layers_per_pass, one_bin):
    """The memory check of core counts the held response with its time bins: 5 time bins hold 5 times the response
    of one (10^8 rows; two layers of 8 float64 neuroids, the widest part one layer)."""
    import logging
    import re
    import brainscore_core.memory as memory

    class Timed(_Extractor):
        def __init__(self, bins):
            self.bins = bins

        def __call__(self, stimuli, layers):
            response = super().__call__(stimuli, layers)
            return response.expand_dims(time_bin=self.bins).transpose('presentation', 'time_bin', 'neuroid')
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 10 ** 15)
    held = []
    for bins in (1, 5):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger='brainscore_core.memory'):
            memory.check_memory(_two_layer_model(Timed(bins)), _row_benchmark(
                layers_per_pass=layers_per_pass, execution_plan={'n_extraction_presentations': 10 ** 8}))
        line = next(record.getMessage() for record in caplog.records
                    if record.getMessage().startswith('Memory estimate'))
        held.append(float(re.search(r'held activations: ([\d.]+) GB', line).group(1)))
    assert held == [one_bin, 5 * one_bin]


def test_the_layers_per_pass_are_sized_for_the_largest_session(monkeypatch):
    """A participant shows 40 rows; a session can hold up to 1000 rows (``rows_per_session``). The made-up
    layers are float64: 8 bytes a value (the item size of the probed layer)."""
    import brainscore_core.memory as memory
    judged = _counts(monkeypatch)
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: int(1000 * 2 * 8 * 8 * 2 / 0.7) + 1)
    small = _own_benchmark(_data, consume=lambda part: _joined_consumer(), rows_per_session=1000,
                           layers_per_pass='memory')
    assert brainscore.score(_two_layer_model(), small, check_mem=False).attrs['layers_per_pass'] == 2
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: int(1000 * 2 * 8 * 8 * 2 / 0.7) - 1)
    assert brainscore.score(_two_layer_model(), small, check_mem=False).attrs['layers_per_pass'] == 1
    assert judged == [2]


# A run in parts turns the activation store off (module docstring, step 3).

class _StoreReading(_Extractor):
    """Notes the store state of each call: (rows, layers, RESULTCACHING_DISABLE)."""
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, stimuli, layers):
        import os
        self.calls.append((len(stimuli), tuple(layers), os.environ.get('RESULTCACHING_DISABLE')))
        if self.fail and len(stimuli) > 1:
            raise RuntimeError('made-up failure of a session')
        return super().__call__(stimuli, layers)


def _store_user(monkeypatch, disable=None, cached_only=None):
    for variable, value in (('RESULTCACHING_DISABLE', disable), ('RESULTCACHING_CACHEDONLY', cached_only)):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)


def _room(monkeypatch, copies):
    """Available memory for ``copies`` of one layer of the response (40 rows of 8 float64 values) in 70 percent."""
    import brainscore_core.memory as memory
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: int(40 * 8 * 8 * copies / 0.7) + 1)


@pytest.mark.parametrize('layers_per_pass', [1, 'memory'])
def test_the_sessions_of_a_run_in_parts_record_with_the_store_off(monkeypatch, layers_per_pass):
    import os
    _counts(monkeypatch)
    _store_user(monkeypatch)
    _room(monkeypatch, 2)          # room for one part of one layer: 2 copies of one layer, not 5 of two
    extractor = _StoreReading()
    score = brainscore.score(_two_layer_model(extractor), _row_benchmark(layers_per_pass=layers_per_pass),
                             check_mem=False)
    assert score.attrs['activation_store'] == 'off: the response came in parts'
    assert score.attrs['layers_per_pass'] == 1 and score.attrs['neuroid_parts'] == 2
    assert {call for call in extractor.calls if call[0] == 40} == {(40, ('early',), '1'), (40, ('late',), '1')}
    assert {call[2] for call in extractor.calls if call[0] == 1} == {None}     # the probe: the store as it is
    assert 'RESULTCACHING_DISABLE' not in os.environ          # restored after the sessions


def test_the_store_variable_is_restored_after_an_error_of_a_session(monkeypatch):
    import os
    _store_user(monkeypatch, cached_only=None)
    monkeypatch.setenv('RESULTCACHING_DISABLE', '0')
    extractor = _StoreReading(fail=True)
    with pytest.raises(RuntimeError, match='made-up failure'):
        brainscore.score(_two_layer_model(extractor), _row_benchmark(layers_per_pass=1), check_mem=False)
    assert extractor.calls[-1][2] == '1' and os.environ['RESULTCACHING_DISABLE'] == '0'


def test_one_part_with_room_for_the_store_keeps_it_on(monkeypatch):
    judged = _counts(monkeypatch)
    _store_user(monkeypatch)
    _room(monkeypatch, 2 * 5)      # 5 copies of the two layers
    extractor = _StoreReading()
    score = brainscore.score(_two_layer_model(extractor), _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert score.attrs['activation_store'] == 'not changed by this run'
    assert score.attrs['layers_per_pass'] == 2 and judged == [2]
    assert [call for call in extractor.calls if call[0] == 40] == [(40, ('early', 'late'), None)]


def test_one_part_with_no_room_for_the_store_is_lowered_to_parts_with_the_store_off(monkeypatch):
    judged = _counts(monkeypatch)
    _store_user(monkeypatch)
    _room(monkeypatch, 2 * 5 - 1)  # two layers fit twice, not 5 times
    extractor = _StoreReading()
    score = brainscore.score(_two_layer_model(extractor), _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert score.attrs['activation_store'] == 'off: the response came in parts'
    assert score.attrs['layers_per_pass'] == 1 and judged == []
    assert {call[2] for call in extractor.calls if call[0] == 40} == {'1'}


def test_an_integer_that_gives_one_part_keeps_the_store_on(monkeypatch):
    _store_user(monkeypatch)
    extractor = _StoreReading()
    score = brainscore.score(_two_layer_model(extractor), _row_benchmark(layers_per_pass=2), check_mem=False)
    assert score.attrs['activation_store'] == 'not changed by this run'
    assert [call for call in extractor.calls if call[0] == 40] == [(40, ('early', 'late'), None)]


def test_every_store_off_by_the_user_changes_nothing(monkeypatch):
    disable = '1'
    _counts(monkeypatch)
    _store_user(monkeypatch, disable=disable)
    _room(monkeypatch, 2)
    extractor = _StoreReading()
    score = brainscore.score(_two_layer_model(extractor), _row_benchmark(layers_per_pass=1), check_mem=False)
    assert score.attrs['activation_store'] == 'not changed by this run'
    assert {call[2] for call in extractor.calls} == {disable} and len(extractor.calls) == 2     # no probe
    score = brainscore.score(_two_layer_model(), _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert score.attrs['activation_store'] == 'not changed by this run' and score.attrs['layers_per_pass'] == 1


def test_stored_results_only_keeps_the_store_as_set_also_in_parts(monkeypatch):
    _counts(monkeypatch)
    _store_user(monkeypatch, cached_only='1')
    _room(monkeypatch, 2)
    extractor = _StoreReading()
    score = brainscore.score(_two_layer_model(extractor), _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert score.attrs['activation_store'] == 'not changed by this run'
    assert score.attrs['layers_per_pass'] == 1
    assert {call[2] for call in extractor.calls} == {None}


def test_a_run_without_parts_states_no_store(monkeypatch):
    _store_user(monkeypatch)
    assert 'activation_store' not in brainscore.score(_two_layer_model(), _row_benchmark(), check_mem=False).attrs


class _Storing(_Extractor):
    """A made-up activation store, keyed as the vision wrapper keys it (by the stimuli identifier), that follows
    the user's settings: it serves the stored layers, and computes and stores the others; with stored results
    only, a layer it does not hold is an error. ``computed`` notes each compute: (rows, layers)."""
    def __init__(self, stored=()):
        self.stored, self.computed = set(stored), []

    def __call__(self, stimuli, layers):
        from result_caching import NotCachedError, cached_only
        from brainscore_core.extraction_cache import store_enabled
        name = f'{self.identifier}.{stimuli.identifier}'
        missing = [layer for layer in layers if not store_enabled(name) or (stimuli.identifier, layer) not in self.stored]
        if missing and store_enabled(name) and cached_only(name):
            raise NotCachedError(f'{name}: {missing}')
        if missing:
            self.computed.append((len(stimuli), tuple(missing)))
            if store_enabled(name):
                self.stored.update((stimuli.identifier, layer) for layer in missing)
        return super().__call__(stimuli, layers)        # the values do not depend on the store


@pytest.mark.parametrize('layers_per_pass', [2, 'memory'])
def test_a_run_with_stored_results_only_reads_what_a_run_in_one_part_stored(monkeypatch, layers_per_pass):
    _counts(monkeypatch)
    _store_user(monkeypatch)
    first = _Storing()
    value = float(brainscore.score(_two_layer_model(first), _row_benchmark(layers_per_pass=layers_per_pass),
                                   check_mem=False))
    assert ('made-up-voxel-images-layer-width', 'early') in first.stored and first.computed
    _store_user(monkeypatch, cached_only='1')
    second = _Storing(first.stored)         # holds only what the first run stored
    score = brainscore.score(_two_layer_model(second), _row_benchmark(layers_per_pass=layers_per_pass),
                             check_mem=False)
    assert float(score) == value and second.computed == []
    assert score.attrs['activation_store'] == 'not changed by this run'


def test_one_layer_with_no_room_for_the_store_records_with_the_store_off(monkeypatch):
    from brainscore.selection import CompositeSelector
    import brainscore_core.memory as memory
    judged = _counts(monkeypatch)
    _store_user(monkeypatch)
    monkeypatch.setattr(memory, 'get_host_available_memory', lambda: 8000)    # 2 copies of the layer fit, not 5
    extractor = _StoreReading()
    model = BrainScoreModel('made-up-voxel', extractor={'vision': extractor},
                            region_layer_map={'IT': CompositeSelector((('early', None),))})
    score = brainscore.score(model, _row_benchmark(layers_per_pass='memory'), check_mem=False)
    assert score.attrs['activation_store'] == 'off: the copies of the store do not fit'
    assert score.attrs['layers_per_pass'] == 1 and judged == []
    assert [call for call in extractor.calls if call[0] == 40] == [(40, ('early',), '1')]


class _Seeing(_Extractor):
    """Notes the two store variables at each call: (rows, RESULTCACHING_DISABLE, RESULTCACHING_CACHEDONLY)."""
    def __init__(self):
        self.calls = []

    def __call__(self, stimuli, layers):
        import os
        self.calls.append((len(stimuli), os.environ.get('RESULTCACHING_DISABLE'),
                           os.environ.get('RESULTCACHING_CACHEDONLY')))
        return super().__call__(stimuli, layers)


_PREFIXES = f'{_Extractor.identifier},made-up-other'      # a list of name prefixes that matches the extractor


@pytest.mark.parametrize('disable, cached_only', [
    (None, _PREFIXES), (_PREFIXES, _PREFIXES), ('1', _PREFIXES), ('1', None)])
@pytest.mark.parametrize('layers_per_pass', [1, 'memory'])
def test_every_store_off_or_stored_results_only_of_the_user_win_whole(monkeypatch, disable, cached_only,
                                                                      layers_per_pass):
    _counts(monkeypatch)
    _store_user(monkeypatch, disable=disable, cached_only=cached_only)
    _room(monkeypatch, 2)          # without the user's setting, a run in parts with the store off
    extractor = _Seeing()
    score = brainscore.score(_two_layer_model(extractor), _row_benchmark(layers_per_pass=layers_per_pass),
                             check_mem=False)
    assert score.attrs['activation_store'] == 'not changed by this run' and score.attrs['layers_per_pass'] == 1
    assert {call[1:] for call in extractor.calls} == {(disable, cached_only)}   # never changed by the class
    assert [call[0] for call in extractor.calls if call[0] == 40] == [40, 40]
    assert len(extractor.calls) == (2 if layers_per_pass == 1 else 4)       # a probe only for 'memory'


@pytest.mark.parametrize('layers_per_pass', [1, 'memory'])
def test_a_list_of_prefixes_to_turn_off_is_as_not_set_and_is_given_back_exactly(monkeypatch, layers_per_pass):
    import os
    _counts(monkeypatch)
    _store_user(monkeypatch, disable=_PREFIXES)
    _room(monkeypatch, 2)          # a run in parts with the store off
    extractor = _Seeing()
    score = brainscore.score(_two_layer_model(extractor), _row_benchmark(layers_per_pass=layers_per_pass),
                             check_mem=False)
    assert score.attrs['activation_store'] == 'off: the response came in parts'
    assert {call[1] for call in extractor.calls if call[0] == 40} == {'1'}     # every store off in the sessions
    assert {call[1] for call in extractor.calls if call[0] == 1} == {_PREFIXES}     # the probe: as the user set it
    assert os.environ['RESULTCACHING_DISABLE'] == _PREFIXES                         # given back exactly


# The six optional additions for a benchmark of several tables per participant (Algonauts 2027).

def _table(rows, name):
    table = StimulusSet(_stimuli().iloc[rows].reset_index(drop=True))
    table.identifier, table.stimulus_paths = name, _stimuli().stimulus_paths
    return table


def _buffer(part):
    """``consume`` of own stimuli: the rows of every table of the participant, in their positions."""
    held = {}

    def add(values, layers, positions):
        held.setdefault('values', np.zeros((40, values.shape[1])))[positions] = values
        held['layers'] = layers
    return add, lambda: (held['values'], held['layers'])


def _tables_benchmark(own, **options):
    def fit(features, layers, part):
        order = {stimulus_id: row for row, stimulus_id in enumerate(_stimuli()['stimulus_id'])}
        return _fit(features[[order[i] for i in part['stimulus_id']]], layers, part)
    return VoxelBenchmark('made-up-voxel', region='IT', participants=('p1', 'p2'), participant_stimuli=own,
                          data=options.pop('data', _data), fit=fit, value=_value, bibtex='',
                          consume=options.pop('consume', _buffer),
                          stated=options.pop('stated', lambda layers, fitted: {}), **options)


def test_the_tables_of_a_participant_are_recorded_apart_in_the_positions_that_follow_each_other():
    calls, given = [], []
    tables = lambda participant: [_table(range(25), 'first'), _table(range(25, 40), 'second')]

    def data(participant, stimuli):
        given.append([table.identifier for table in stimuli])
        return _data(participant, _stimuli())
    benchmark = _tables_benchmark(tables, data=data, rows_per_session=20)
    score = brainscore.score(_counting_model(calls), benchmark, check_mem=False)
    assert calls == [20, 5, 15] * 2 and given == [['first', 'second']] * 2      # no session holds rows of two tables
    assert float(score) == float(brainscore.score(_model(), _tables_benchmark(lambda p: _stimuli()), check_mem=False))
    assert benchmark.execution_plan.n_extraction_presentations == 20 and len(benchmark.stimulus_set) == 25


def test_the_asked_time_bins_go_to_each_session_and_the_memory_probe_and_bound_the_response(monkeypatch):
    from brainscore_core import streaming_helpers
    asked, real = [], streaming_helpers.neural_response
    monkeypatch.setattr(streaming_helpers, 'neural_response',
                        lambda *args, **kwargs: asked.append(kwargs['time_bins']) or real(*args, **kwargs))
    plain = brainscore.score(_binned_model(), _parts_benchmark(None), check_mem=False)
    benchmark = lambda time_bins, **options: VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data, fit=_fit, value=_value,
        stated=lambda layers, fitted: {}, bibtex='', consume=_by_layer, time_bins=time_bins, **options)
    for layers_per_pass in (None, 1):
        score = brainscore.score(_binned_model(2), benchmark([(70, 170)], layers_per_pass=layers_per_pass),
                                 check_mem=False)
        assert float(score).hex() == float(plain).hex() and score.attrs['time_bins_averaged'] == 2
        with pytest.raises(ValueError, match=r'outside the asked time bins \(0 to 150 ms\)'):
            brainscore.score(_binned_model(2), benchmark([(0, 150)], layers_per_pass=layers_per_pass),
                             check_mem=False)
    assert asked[0] is None and asked[1] == [(70, 170)]
    assert benchmark([(70, 170)]).timebins == [(70, 170)] and not hasattr(_parts_benchmark(None), 'timebins')


def test_a_response_bin_must_lie_inside_the_union_of_the_asked_bins():
    benchmark = lambda time_bins: VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data, fit=_fit, value=_value,
        stated=lambda layers, fitted: {}, bibtex='', consume=_by_layer, time_bins=time_bins)
    plain = brainscore.score(_binned_model(), _parts_benchmark(None), check_mem=False)
    # The answer's bins (70 to 120 and 120 to 170 ms) lie in the gap between two asked bins: an error.
    with pytest.raises(ValueError, match=r'outside the asked time bins \(0 to 50, 200 to 250 ms\)'):
        brainscore.score(_binned_model(2), benchmark([(0, 50), (200, 250)]), check_mem=False)
    # Asked bins that touch or overlap are one span: the bin 70 to 120 ms crosses the edge at 100 ms.
    for asked in ([(100, 170), (70, 100)], [(70, 130), (110, 170)]):
        score = brainscore.score(_binned_model(2), benchmark(asked), check_mem=False)
        assert float(score).hex() == float(plain).hex()
    with pytest.raises(ValueError, match=r'outside the asked time bins \(70 to 100, 101 to 170 ms\)'):
        brainscore.score(_binned_model(2), benchmark([(70, 100), (101, 170)]), check_mem=False)
    # A reversed bin (start after end) with its start past the asked span: an error, as in the class of 4bc2f97f.
    with pytest.raises(ValueError, match=r'outside the asked time bins \(70 to 170 ms\)'):
        brainscore.score(_binned_model(2, starts=[200, 120]), benchmark([(70, 170)]), check_mem=False)
    # Reversed with both edges inside one span: accepted.
    score = brainscore.score(_binned_model(2, starts=[120, 170]), benchmark([(70, 170)]), check_mem=False)
    assert float(score).hex() == float(plain).hex()


def test_a_response_whose_bins_state_no_times_is_not_bounded():
    benchmark = VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data, fit=_fit, value=_value,
        stated=lambda layers, fitted: {}, bibtex='', consume=_by_layer, time_bins=[(0, 50)])
    plain = brainscore.score(_binned_model(), _parts_benchmark(None), check_mem=False)
    score = brainscore.score(_binned_model(2, times=False), benchmark, check_mem=False)
    assert float(score).hex() == float(plain).hex() and score.attrs['time_bins_averaged'] == 2


# Each input class of the bin edges, with the result of the Algonauts 2027 class of 4bc2f97f (its scan, 0 to 1490 ms,
# is the one asked span here): each edge must lie in the span; a NaN or infinite edge is outside it.
_NAN, _INF = float('nan'), float('inf')


@pytest.mark.parametrize('starts, ends, accepted', [
    (None, None, True),                                 # no stated times
    ([0, 745], None, True), ([0, 1500], None, False),   # one edge only: inside, outside
    (None, [745, 1490], True), (None, [745, 1491], False),
    ([0, 745], [745, 1490], True),                      # both edges inside
    ([745, 1490], [0, 745], True),                      # reversed, inside
    ([1500, 745], [745, 1490], False), ([0, 745], [-5, 0], False),     # reversed, one edge outside
    ([_NAN, 745], [745, 1490], False), ([0, 745], [745, _NAN], False), ([_NAN, 745], [_NAN, 1490], False),
    ([0, 745], [745, _INF], False), ([-_INF, 745], [745, 1490], False),
    ([1500, 1600], [1600, 1700], False), ([-1, 745], [745, 1490], False),     # outside
    ([0, 1490], [0, 1490], True),                       # on the limits
])
def test_each_class_of_bin_edges_is_bounded_as_by_the_algonauts_class_before_the_move(starts, ends, accepted):
    import xarray as xr
    benchmark = VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data, fit=_fit, value=_value,
        stated=lambda layers, fitted: {}, bibtex='', consume=_by_layer, time_bins=[(0, 1490)])
    coords = {'stimulus_id': ('presentation', ['a', 'b']), 'neuroid_id': ('neuroid', ['u0', 'u1', 'u2'])}
    coords.update({name: ('time_bin', np.asarray(times, float)) for name, times in
                   (('time_bin_start', starts), ('time_bin_end', ends)) if times is not None})
    response = xr.DataArray(np.ones((2, 3, 2)), dims=('presentation', 'neuroid', 'time_bin'), coords=coords)
    check = lambda: benchmark._check(response, types.SimpleNamespace(identifier='made-up'), None)  # noqa: E731
    if accepted:
        check()
    else:
        with pytest.raises(ValueError, match=r'outside the asked time bins \(0 to 1490 ms\)'):
            check()


def test_an_empty_time_axis_with_asked_bins_is_an_error_of_the_run():
    benchmark = VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1', 'p2'), stimuli=_stimuli, data=_data, fit=_fit, value=_value,
        stated=lambda layers, fitted: {}, bibtex='', consume=_by_layer, time_bins=[(0, 1490)])
    with pytest.raises(ValueError, match=r'has no time bin'):
        brainscore.score(_binned_model(0), benchmark, check_mem=False)


def test_a_form_for_the_subject_is_shown_for_each_table_probed_and_stated():
    seen, subjects = [], []

    def form(subject):
        subjects.append(subject)
        return _frames, ['vision:image'], {'kind': 'two frames of each image'}

    def per_image(part):
        add, finish = _buffer(part)
        return (lambda values, layers, positions: add(values[::2] / 2 + values[1::2] / 2, layers, positions[::2] // 2),
                finish)
    model = BrainScoreModel('made-up-voxel', region_layer_map={'IT': 'early'},
                            extractor={'vision': _FrameExtractor(seen)})
    benchmark = _tables_benchmark(lambda p: [_table(range(25), 'first'), _table(range(25, 40), 'second')],
                                  form=form, inputs=('vision:image', 'vision:video'), consume=per_image)
    assert list(benchmark.execution_plan.probe_stimuli(model)['stimulus_id']) == ['image_39-f0']
    score = brainscore.score(model, benchmark, check_mem=False)
    assert subjects[-1] is model and [len(rows) for rows in seen] == [50, 30, 50, 30]
    assert score.attrs['scored_inputs'] == ['vision:image']
    assert score.attrs['input_adaptation'] == {'kind': 'two frames of each image'}
    assert benchmark.required_input_channels == {'vision:image', 'vision:video'}
    with pytest.raises(ValueError, match='not both'):
        _form_benchmark(form=form)


def test_the_plan_counts_the_width_that_the_fit_sees_only_when_stated():
    from brainscore_core.execution_plan import ExecutionPlan
    wide = _own_benchmark(_data, execution_plan={'metric_width_factor': 4}).execution_plan
    plain = _own_benchmark(_data).execution_plan
    assert wide.resolved_metric_feature_width(300) == 1200 and type(plain) is ExecutionPlan
    assert plain.resolved_metric_feature_width(300) == 300


def test_the_raw_value_of_a_participant_takes_the_name_the_benchmark_gives():
    facts = brainscore.score(_model(), _own_benchmark(_data, raw_name='mean_r'), check_mem=False).attrs[
        'per_participant']
    assert {'mean_r', 'value'} <= set(facts['p1']) and 'median_r' not in facts['p1']


def _naming(rename=None, names=True):
    """The made-up model; ``rename(call, names)`` changes the unit names of a later call; ``names=False`` answers
    with no unit names."""
    calls = []

    class Naming(_Extractor):
        def __call__(self, stimuli, layers):
            answer = super().__call__(stimuli, layers)
            calls.append(len(stimuli))
            unit_names = list(answer['neuroid_id'].values)
            if rename is not None and len(calls) > 1:
                unit_names = rename(unit_names)
            coords = {'stimulus_id': ('presentation', list(stimuli['stimulus_id']))}
            if names:
                coords['neuroid_id'] = ('neuroid', unit_names)
            return NeuroidAssembly(answer.values[:, :len(unit_names)], dims=['presentation', 'neuroid'],
                                   coords=coords)
    return BrainScoreModel('made-up-voxel', region_layer_map={'IT': 'early'}, extractor={'vision': Naming()})


@pytest.mark.parametrize('rename', [lambda names: names[::-1], lambda names: names[:-1],
                                    lambda names: [f'{name}x' for name in names]])
def test_a_session_whose_units_differ_from_the_first_is_refused(rename):
    with pytest.raises(ValueError, match='differ in identity, order or count'):
        brainscore.score(_naming(rename), _tables_benchmark(lambda p: _stimuli(), rows_per_session=20),
                         check_mem=False)


def test_units_without_names_are_not_refused():
    """The parts of a response, each with other units, are not refused either (the tests of parts above)."""
    plain = brainscore.score(_model(), _tables_benchmark(lambda p: _stimuli()), check_mem=False)
    unnamed = brainscore.score(_naming(names=False), _tables_benchmark(lambda p: _stimuli(), rows_per_session=20),
                               check_mem=False)
    assert float(unnamed) == float(plain)


def _guide_units(r, part):
    """The ``units`` part of the author guide (docs/guides/whole_brain.md), in plain values."""
    ceiling = np.asarray(part['ceiling'], dtype=float)
    return {'r': r, 'ceiling': ceiling, 'counted': np.isfinite(r) & np.isfinite(ceiling),
            'space': 'fsaverage5', 'index': np.arange(len(r))}


def _float32_ceiling(participant, stimuli):
    part = _data(participant, stimuli)
    if 'ceiling' in part:            # a reliability of float32, one of them at 0: the guide reads it in float64
        part['ceiling'] = stated(np.linspace(0.0, 0.9, 30).astype(np.float32))
    return part


def test_the_guide_form_states_the_table_with_plain_values_and_gives_the_value_to_the_bit():
    from brainscore.benchmarks import region_score
    benchmark = VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1', 'p2', 'p3'), stimuli=_stimuli, data=_float32_ceiling,
        fit=_fit, value=_value, stated=lambda layers, fitted: {}, bibtex='', units=_guide_units,
        unit_rule={'unit_value': 'median', 'ceiling': 'median of the counted units',
                   'normalization': 'sign(m) * m * m / C'})
    score = brainscore.score(_model(), benchmark, check_mem=False)
    assert score.attrs['unit_rule']['folds'] == 'mean of the fold values'          # completed by the class
    assert set(score.attrs['unit_scores']['participant'].values) == {'p1', 'p2'}    # no row of the excluded one
    assert region_score(score) == float(score)


def test_the_lesson_form_without_a_ceiling_gives_the_value_to_the_bit():
    from brainscore.benchmarks import region_score

    def value(benchmark, r, part):
        return None, float(np.nanmedian(r)), None, {}

    benchmark = VoxelBenchmark(
        'made-up-voxel', region='IT', participants=('p1', 'p2', 'p3'), stimuli=_stimuli, data=_data, fit=_fit,
        value=value, stated=lambda layers, fitted: {}, bibtex='', unit_rule={'unit_value': 'median'},
        units=lambda r, part: {'r': r, 'counted': np.isfinite(r), 'space': 'fsaverage5', 'index': np.arange(len(r))})
    score = brainscore.score(_model(), benchmark, check_mem=False)
    assert region_score(score) == float(score)


@pytest.mark.parametrize('rule', [{'unit_value': 'mode'}, {'ceiling': 'none'}, {'unit_value': 'median', 'extra': 1},
                                  {'unit_value': 'median', 'folds': 'median of the fold values'},
                                  {'unit_value': 'median', 'ceiling': 'median of the counted units'}])
def test_a_plain_rule_that_is_not_a_rule_of_the_table_is_refused(rule):
    with pytest.raises(ValueError):
        VoxelBenchmark('made-up-voxel', region='IT', participants=('p1',), stimuli=_stimuli, data=_data, fit=_fit,
                       value=_value, stated=lambda layers, fitted: {}, bibtex='', unit_rule=rule,
                       units=lambda r, part: {})

"""The direct path of the voxel benchmark class: a made-up subject that predicts the target units itself, made-up
data, no fit. The path is chosen from ``subject.traits`` alone; a fitted subject gets the same bits and attributes
from a benchmark built with and without a direct step."""
import numpy as np
import pandas as pd
import pytest

import brainscore
from brainscore import BrainScoreModel
from brainscore.benchmarks import VoxelBenchmark, region_score, voxel_score
from brainscore.metrics.encoding import held_out_r
from brainscore_core.compatibility import ExecutionNotFeasibleError
from brainscore_core.contract import Subject
from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import drain_session_inputs
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from tests.benchmark_stand_in import stated, with_labels_of_a_table

pytestmark = pytest.mark.unit

IMAGES = [f'image_{i:02d}' for i in range(40)]
UNITS = 50                      # the units of the made-up space
TRUTH = np.random.default_rng(0).standard_normal((len(IMAGES), UNITS))
# The target units of each participant: their place in the space, in an order of the data.
PLACES = {'p1': np.random.default_rng(1).permutation(30), 'p2': np.arange(49, 19, -1)}


def _stimuli():
    stimuli = StimulusSet(pd.DataFrame({'stimulus_id': IMAGES[::-1], 'image_path': [f'{i}.png' for i in IMAGES[::-1]]}))
    stimuli.identifier = 'made-up-direct-images'
    stimuli.stimulus_paths = dict(zip(stimuli['stimulus_id'], stimuli['image_path']))
    return stimuli


def _data(participant, stimuli):
    rows = [IMAGES.index(image) for image in IMAGES[:36]]
    noise = np.random.default_rng(int(participant[1:])).standard_normal((36, len(PLACES[participant])))
    return {'stimulus_id': IMAGES[:36], 'target': TRUTH[rows][:, PLACES[participant]] + noise,
            'test': np.arange(36) >= 20, 'ceiling': stated(np.full(len(PLACES[participant]), 0.9)),
            'index': PLACES[participant], 'facts': {'n_units': len(PLACES[participant])}}


def _fit(features, layers, part):
    raise AssertionError('the direct path never fits')


def _direct(prediction, part):
    part['seen'] = prediction           # the run's own copy of the part
    return held_out_r(part['target'][part['test']], prediction[part['test']]), {}


def _value(benchmark, r, part):
    score = voxel_score(benchmark, r, part['ceiling'])
    return float(score), float(score.attrs['raw']), score.attrs['ceiling'], {}


def _units(r, part):
    return {'r': r, 'counted': np.isfinite(r), 'ceiling': part['ceiling'], 'space': 'made-up', 'index': part['index']}


def _seen(layers, fitted):
    return {'seen': {participant: part['seen'] for participant, (part, _) in fitted.items()}}


def _benchmark(space='made-up', direct=_direct, fit=_fit, data=_data, participants=('p1', 'p2'), stated=_seen):
    return VoxelBenchmark('made-up-direct', region='IT', participants=participants, stimuli=_stimuli, data=data,
                          fit=fit, value=_value, stated=stated, bibtex='', direct=direct, space=None if direct is None else space,
                          units=_units, unit_rule={'unit_value': 'median', 'ceiling': 'median of the counted units',
                                                   'normalization': 'sign(m) * m * m / C'})


class _Direct(Subject):
    """Predicts every unit of its space from ``TRUTH``; ``order`` shuffles the units, ``heads`` gives one head for
    each named participant (a head for ``p2`` is the truth plus 1, so a head given to the wrong participant shows)."""

    def __init__(self, space='made-up', units=UNITS, order=None, heads=None, time_bins=None, index=None,
                 misplaced=None, labelled=None, finish=lambda response: response):
        self.space, self.units, self.heads, self.time_bins = space, units, heads, time_bins
        self.labelled = labelled or space   # the space that the units name
        self.finish = finish                # what is done to the response before it is given
        self.misplaced = misplaced          # a label of the units put on the presentation axis instead
        self.order = np.arange(units) if order is None else np.asarray(order)
        self.index = self.order if index is None else np.asarray(index)
        self.calls = 0

    identifier = 'made-up-direct-subject'
    in_channels = {'vision:image'}
    out_channels = {'neural:IT'}

    @property
    def traits(self):
        return {f'units:{self.space}'}

    def values(self, ids):
        rows = [IMAGES.index(i) for i in ids]
        return np.random.default_rng(3).standard_normal((len(IMAGES), self.units))[rows] if self.units != UNITS \
            else TRUTH[rows]

    def participate(self, session):
        self.calls += 1
        ids = list(dict.fromkeys(event.meta['stimulus_id'] for event in drain_session_inputs(session)))
        values, participant = self.values(ids)[:, self.order], None
        index = self.index
        if self.heads:
            values = np.concatenate([values + (head == 'p2') for head in self.heads], axis=1)
            participant = ('neuroid', [head for head in self.heads for _ in index])
            index = np.tile(index, len(self.heads))
        dims, coords = ['presentation', 'neuroid'], {
            'stimulus_id': ('presentation', ids), 'stimulus_index': ('presentation', np.arange(len(ids))),
            'neuroid_id': ('neuroid', [f'unit-{i}' for i in range(len(index))]),
            'space': ('neuroid', [self.labelled] * len(index)), 'index': ('neuroid', index)}
        if participant:
            coords['participant'] = participant
        if self.misplaced:
            coords[self.misplaced] = ('presentation', {'index': np.arange(len(ids)), 'participant': ['p1'] * len(ids),
                                                       'space': [self.space] * len(ids)}[self.misplaced])
        if self.time_bins:
            values = np.repeat(values[None], self.time_bins, axis=0)
            dims = ['time_bin'] + dims
            coords.update(time_bin_start=('time_bin', [0] * self.time_bins),
                          time_bin_end=('time_bin', [10] * self.time_bins))
        response = NeuroidAssembly(values.astype(np.float32), dims=dims, coords=coords)
        response.attrs['provenance'] = {'time': 'one value for each image', 'training_data': 'none'}
        session.respond(StreamEvent('neural:IT', self.finish(response), None, {}))


def _pearson(target, prediction):
    return np.array([np.corrcoef(target[:, unit], prediction[:, unit])[0, 1] for unit in range(target.shape[1])])


def test_a_direct_subject_with_shuffled_units_is_scored_by_unit_name_and_equals_numpy_pearson():
    subject = _Direct(order=np.random.default_rng(7).permutation(UNITS))
    score = _benchmark()(subject)
    assert subject.calls == 1
    table = score.attrs['unit_scores']
    for participant in ('p1', 'p2'):
        part = _data(participant, None)
        rows = [IMAGES.index(i) for i in IMAGES[:36]]
        expected = _pearson(part['target'][20:], TRUTH[rows][20:, PLACES[participant]].astype(np.float32))
        mine = table.isel(unit=table['participant'].values == participant)
        assert list(mine['index'].values) == list(PLACES[participant])
        np.testing.assert_allclose(mine['r'].values[0], expected, rtol=1e-5)
    assert region_score(score) == float(score)
    record = score.attrs['neural_response']
    assert record == {'format': 'neural:IT', 'method': 'direct', 'space': 'made-up', 'index_map': None,
                      'participant_heads': 'group', 'time': 'one value for each image', 'training_data': 'none',
                      'null_raw': record['null_raw'], 'null_raw_reason': None}
    assert abs(record['null_raw']) < 0.3 < float(score.attrs['raw'])


def _numpy_null(truth, participants):
    """null_raw without the benchmark: the 16 test rows of each prediction permuted among themselves (seed 0), the
    Pearson r of each unit, the median r of each participant, the mean over participants."""
    rows, order = [IMAGES.index(i) for i in IMAGES[:36]], np.random.default_rng(0).permutation(16)
    medians = []
    for participant in participants:
        prediction = truth[rows][20:, PLACES[participant]].astype(np.float32)[order]
        medians.append(np.median(_pearson(_data(participant, None)['target'][20:], prediction)))
    return float(np.mean(medians))


class _Zeroed(_Direct):
    """The case of the review: the rows that the old null (all 36 rows permuted) put on the test rows are zero."""

    def values(self, ids):
        truth = TRUTH.copy()
        truth[np.random.default_rng(0).permutation(36)[20:]] = 0
        return truth[[IMAGES.index(i) for i in ids]]


def test_the_null_permutes_the_test_rows_among_themselves_with_seed_0():
    record = _benchmark()(_Direct()).attrs['neural_response']
    assert record['null_raw'] == pytest.approx(_numpy_null(TRUTH, ('p1', 'p2')), rel=1e-5)


def test_the_null_takes_no_fit_row_so_a_valid_score_has_a_null():
    truth = TRUTH.copy()
    truth[np.random.default_rng(0).permutation(36)[20:]] = 0
    score = _benchmark(participants=('p1',))(_Zeroed())
    assert np.isfinite(score.attrs['unit_scores']['r'].values).all()
    record = score.attrs['neural_response']
    assert record['null_raw'] == pytest.approx(_numpy_null(truth, ('p1',)), rel=1e-5)
    assert record['null_raw_reason'] is None


def test_a_null_that_cannot_be_computed_is_stated_and_the_score_stands():
    calls = []

    def direct(prediction, part):               # the second call of each participant is its null
        calls.append(1)
        r, facts = _direct(prediction, part)
        return (np.full_like(r, np.nan) if len(calls) % 2 == 0 else r), facts
    score = _benchmark(direct=direct)(_Direct())
    reference = _benchmark()(_Direct())
    assert float(score) == float(reference) and float(score.attrs['raw']) == float(reference.attrs['raw'])
    record = score.attrs['neural_response']
    assert record['null_raw'] is None
    reason = record['null_raw_reason']
    assert reason.startswith('p1: ValueError: no voxel counts') and '; p2: ValueError: no voxel counts' in reason


def test_a_slice_of_test_rows_gives_the_score_and_the_null_of_the_mask():
    def data(*args):
        return dict(_data(*args), test=slice(20, None))         # the same rows as the mask of the fixture
    score = _benchmark(data=data, participants=('p1',))(_Direct())
    reference = _benchmark(participants=('p1',))(_Direct())
    # a slice is a view and a mask a copy: the sums of the r differ in the last bits only
    assert float(score.attrs['raw']) == pytest.approx(float(reference.attrs['raw']), rel=1e-7)
    null = score.attrs['neural_response']['null_raw']
    assert null == pytest.approx(reference.attrs['neural_response']['null_raw'], rel=1e-7)
    assert null == pytest.approx(_numpy_null(TRUTH, ('p1',)), rel=1e-5)


def test_a_numerical_error_of_the_null_neither_stops_nor_changes_the_score():
    calls = []

    def direct(prediction, part):               # the null spoils its part in place, then fails
        calls.append(1)
        if len(calls) % 2 == 0:
            part['target'][...] = 0
            raise FloatingPointError('overflow in the null')
        return _direct(prediction, part)
    score = _benchmark(direct=direct)(_Direct())
    reference = _benchmark()(_Direct())
    assert float(score) == float(reference) and float(score.attrs['raw']) == float(reference.attrs['raw'])
    record = score.attrs['neural_response']
    assert record['null_raw'] is None
    assert record['null_raw_reason'] == ('p1: FloatingPointError: overflow in the null; '
                                         'p2: FloatingPointError: overflow in the null')


def test_an_error_of_the_actual_comparison_stops_the_score():
    def direct(prediction, part):
        raise FloatingPointError('overflow in the comparison')
    with pytest.raises(FloatingPointError, match='overflow in the comparison'):
        _benchmark(direct=direct)(_Direct())


def test_own_heads_are_matched_by_the_participant_name_of_the_data():
    score = _benchmark()(_Direct(heads=['p2', 'p1']))
    seen = score.attrs['seen']
    rows = [IMAGES.index(i) for i in IMAGES[:36]]
    np.testing.assert_array_equal(seen['p1'], TRUTH[rows][:, PLACES['p1']].astype(np.float32))
    np.testing.assert_array_equal(seen['p2'], (TRUTH[rows][:, PLACES['p2']] + 1).astype(np.float32))
    assert score.attrs['neural_response']['participant_heads'] == 'own'


def test_unit_labels_from_a_text_column_of_pandas_3_give_the_same_score():
    """pandas 2.3 has the text dtype of pandas 3 behind an option; with pandas 3 and numpy 2 the labels of the
    response have the text type of numpy 2."""
    expected = _benchmark()(_Direct(heads=['p2', 'p1']))
    with pd.option_context('future.infer_string', True):
        score = _benchmark()(_Direct(heads=['p2', 'p1'], finish=with_labels_of_a_table))
        with pytest.raises(ValueError, match="are in \\['other'\\]"):
            _benchmark()(_Direct(labelled='other', finish=with_labels_of_a_table))
    assert float(score) == float(expected)
    assert score.attrs['neural_response'] == expected.attrs['neural_response']
    assert score.attrs['unit_scores'].identical(expected.attrs['unit_scores'])


def test_the_index_map_puts_each_fsaverage5_vertex_on_its_fsaverage_vertex():
    places = np.array([163842 + 10241, 0, 5, 10241, 163842, 163842 + 7])      # all on fsaverage5, in another order
    expected = np.array([20483, 0, 5, 10241, 10242, 10249])                  # their fsaverage5 index

    def data(participant, stimuli):
        part = _data('p1', stimuli)
        return dict(part, index=places, target=part['target'][:, :6], ceiling=stated(np.full(6, 0.9)))
    subject = _Direct(space='fsaverage5', units=20484)
    score = _benchmark(space='fsaverage', data=data, participants=('p1',))(subject)
    rows = [IMAGES.index(i) for i in IMAGES[:36]]
    np.testing.assert_array_equal(score.attrs['seen']['p1'], subject.values(IMAGES)[rows][:, expected].astype(np.float32))
    assert score.attrs['neural_response']['space'] == 'fsaverage5'
    assert score.attrs['neural_response']['index_map'].startswith('fsaverage5 vertex i of a hemisphere')
    assert _benchmark(space='fsaverage').direct_spaces == {'fsaverage', 'fsaverage5'}


REFUSED = [
    (lambda: _benchmark(direct=None, fit=_fit), _Direct()),             # no direct step
    (lambda: _benchmark(space='fsaverage'), _Direct()),                 # another space, no index map
    (lambda: _benchmark(space='fsaverage5'), _Direct(space='fsaverage'))]  # a map only the other way


@pytest.mark.parametrize('benchmark, subject', REFUSED)
def test_another_space_or_no_direct_step_is_refused_before_any_session(benchmark, subject):
    with pytest.raises(ExecutionNotFeasibleError, match='no direct step'):
        benchmark()(subject)
    assert subject.calls == 0


@pytest.mark.parametrize('benchmark, subject', REFUSED)
def test_a_direct_call_is_refused_with_the_text_of_the_core_check(benchmark, subject):
    """``score()`` gives N/A with the text of core's ``check_compatibility``; a direct call of the benchmark raises
    with the same text, from the same check."""
    from brainscore_core.compatibility import CompatibilityError, check_compatibility
    benchmark = benchmark()
    with pytest.raises(CompatibilityError) as refused:
        check_compatibility(subject, benchmark)
    assert refused.value.channels == frozenset()
    with pytest.raises(ExecutionNotFeasibleError) as direct:
        benchmark(subject)
    assert str(direct.value) == str(refused.value)


@pytest.mark.parametrize('subject, match', [
    (_Direct(order=np.arange(UNITS - 1)), 'gives no unit for 1 of the 30 target units'),
    (_Direct(heads=['p1', 'p3']), r"no head for the participant 'p2' \(its heads: \['p1', 'p3'\]\)"),
    (_Direct(labelled='other'), r"the units of the response are in \['other'\]; the subject declares units:made-up"),
    (_Direct(order=np.arange(UNITS), index=np.r_[np.arange(UNITS - 1), 3]), 'gives the unit 3 of made-up twice'),
    (_Direct(time_bins=2), 'has 2 time bins')])
def test_a_missing_unit_or_head_a_double_unit_another_space_or_a_time_axis_is_refused_after_one_session(subject, match):
    with pytest.raises(ValueError, match=match):
        _benchmark()(subject)
    assert subject.calls == 1


@pytest.mark.parametrize('label', ['index', 'participant', 'space'])
def test_a_unit_label_on_another_axis_is_refused_also_when_the_lengths_are_equal(label):
    subject = _Direct(order=np.arange(len(IMAGES))[::-1], misplaced=label)     # 40 units, 40 presentations
    with pytest.raises(ValueError, match=f'{label} names the place of each unit, on the neuroid axis only'):
        _benchmark()(subject)


def test_direct_and_space_are_given_together():
    with pytest.raises(ValueError, match='both or neither'):
        VoxelBenchmark('made-up-direct', region='IT', participants=('p1',), stimuli=_stimuli, data=_data, fit=_fit,
                       value=_value, stated=lambda layers, fitted: {}, bibtex='', direct=_direct)


class _Extractor:
    identifier = 'made-up-direct-extractor'
    independent_layers = True

    def __call__(self, stimuli, layers):
        latent = TRUTH[[IMAGES.index(i) for i in stimuli['stimulus_id']]][:, :8]
        return NeuroidAssembly(latent, dims=['presentation', 'neuroid'], coords={
            **{column: ('presentation', list(stimuli[column])) for column in stimuli.columns},
            'layer': ('neuroid', ['early'] * 8), 'neuroid_id': ('neuroid', [f'early.{unit}' for unit in range(8)])})


def _ridge(features, layers, part):
    from brainscore.metrics.encoding import NormalEquations, cross_validated_r, ridge
    return cross_validated_r(features, part['target'], [(~part['test'], part['test'])],
                             ridge(1.0, NormalEquations()))[0], {}


def test_a_fitted_subject_gets_the_same_bits_and_attributes_with_and_without_a_direct_step():
    def run(direct):
        model = BrainScoreModel('made-up-direct-fitted', region_layer_map={'IT': 'early'},
                                extractor={'vision': _Extractor()})
        benchmark = _benchmark(direct=direct, fit=_ridge, stated=lambda layers, fitted: {'layers': layers})
        return brainscore.score(model, benchmark, check_mem=False)
    plain, with_step = run(None), run(_direct)
    assert np.float64(plain).tobytes() == np.float64(with_step).tobytes()
    assert set(plain.attrs) == set(with_step.attrs) and 'neural_response' not in plain.attrs
    for key in set(plain.attrs) - {'runtime_sec'}:
        a, b = plain.attrs[key], with_step.attrs[key]
        assert a.identical(b) if hasattr(a, 'identical') else a == b, key

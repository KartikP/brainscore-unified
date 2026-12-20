"""Release check G2: every neural benchmark with a made-up builder, through ``score()`` and ``participate``.

One stand-in subject answers what each benchmark requests; a mode changes one thing in its answer. A check
that fails on the present code is on ``KNOWN`` with the fault it shows (release plan, phase 1), so a repair
turns it green and an unexpected pass fails. Benchmarks with no made-up builder: ``NOT_COVERED``.
"""
import zlib

import numpy as np
import pytest

import brainscore
from brainscore_core.compatibility import benchmark_input_channels
from brainscore_core.contract import Subject
from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import drain_session_inputs, session_stimuli
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly

pytestmark = pytest.mark.integration
LAYERS, WIDTH = ('l0', 'l1', 'l2'), 6


def _stlaurent(region):
    def build(tmp_path, monkeypatch):
        from brainscore.benchmarks.stlaurent2026 import test as made_up
        return made_up._benchmark(region, made_up.packaged.__wrapped__(tmp_path, monkeypatch))
    return build


def _hebart(tmp_path, monkeypatch):
    from brainscore.benchmarks.hebart2023 import test as made_up
    return made_up._benchmark(made_up.packaged.__wrapped__(tmp_path, monkeypatch))


def _paugam(tmp_path, monkeypatch):
    from brainscore.benchmarks.paugam2025 import test as made_up
    return made_up._benchmark(made_up.packaged.__wrapped__(tmp_path, monkeypatch))


def _allen(tmp_path, monkeypatch):
    from brainscore.benchmarks.allen2022 import test as made_up
    return made_up._benchmark(made_up.packaged.__wrapped__(tmp_path, monkeypatch), layers_per_pass=1)


def _gifford(tmp_path, monkeypatch):
    from brainscore.benchmarks.gifford2022 import test as made_up
    return made_up._benchmark(made_up.packaged.__wrapped__(tmp_path, monkeypatch))


def _lahner(identifier):
    def build(tmp_path, monkeypatch):
        from tests.lahner_synthetic import install
        install(monkeypatch, tmp_path)
        return brainscore.load_benchmark(identifier)
    return build


def _algonauts(tmp_path, monkeypatch):
    from brainscore.benchmarks.algonauts2025 import test_participate as made_up
    table = made_up._clip_table(made_up.CLIPS, made_up.TRS)
    return made_up._score_benchmark(tmp_path, monkeypatch, 'video', table)


def _algonauts2027(tmp_path, monkeypatch):
    from brainscore.benchmarks.algonauts2027.benchmark import Algonauts2027Game
    from tests.test_benchmarks.test_algonauts2027_benchmark import GAME, IDENTIFIER, _write, stub_fit
    stub_fit(monkeypatch)       # a synthetic Shinobi III package and a stub ridge: no fit
    return Algonauts2027Game(GAME, identifier=IDENTIFIER, root=_write(tmp_path))


def _lebel(tmp_path, monkeypatch):
    from brainscore.benchmarks.lebel2023.benchmark import LeBel2023Encoding
    from brainscore.benchmarks.lebel2023.test import TestScoringEndToEnd
    made_up = type(TestScoringEndToEnd._benchmark())        # its made-up data, read through participate
    return type('LeBel2023MadeUp', (made_up,), {'_model_features': LeBel2023Encoding._model_features})(
        identifier='synthetic', n_splits=3)


def _yeatman(tmp_path, monkeypatch):
    from brainscore.benchmarks.roar_yeatman2021.benchmark import Yeatman2021LexicalDecision
    from brainscore.benchmarks.roar_yeatman2021.test import synthetic_roar
    synthetic_roar.__wrapped__(monkeypatch)
    return Yeatman2021LexicalDecision(channels=('text',), region='language_system', identifier='Yeatman2021-test')



# A made-up benchmark of sensors by time (phase 5): the parts a sensor-time plugin states, with no shared code of its
# own. Its target is presentation x sensor x time, flattened into one column per sensor and time bin on the data
# side; one fit per column; each time bin is scored against its own ceiling (voxel_score), then the mean over the
# bins of the window, with the curve, the peak time and three window means beside it.
SENSORS, REPEATS, IMAGES, BIN_STARTS = 4, 4, 60, tuple(range(0, 140, 10))       # ms, 10 ms bins


def _sensor_time(tmp_path, monkeypatch, late_end=110, windows=((30, 60), (60, 90), (90, 110))):
    from brainscore.benchmarks import VoxelBenchmark
    from brainscore.benchmarks._score import noise_ceiling, voxel_score
    from brainscore.metrics.encoding import NormalEquations, cross_validated_r, ridge
    images = _images(['img'] * IMAGES)
    ids = [str(i) for i in images['stimulus_id']]
    features = _values(ids, LAYERS)[0].astype(float)
    starts = np.array(BIN_STARTS)
    kept = (starts >= 30) & (starts < late_end)         # the window: from 30 ms to its late end

    def data(participant, stimuli):
        rng = np.random.default_rng(zlib.crc32(participant.encode()))
        gain = np.exp(-((starts - 60) / 20.0) ** 2) * (starts >= 30)        # signal from 30 ms, largest at 60 ms
        clean = np.einsum('if,fs,t->ist', features, rng.standard_normal((features.shape[1], SENSORS)), gain)
        trials = clean[:, None] + 2 * rng.standard_normal((IMAGES, REPEATS, SENSORS, len(starts)))
        trials = trials[..., kept].reshape(IMAGES * REPEATS, -1)            # one column per sensor and time bin
        image, viewing = np.repeat(ids, REPEATS), np.tile(np.arange(1, REPEATS + 1), IMAGES)
        return {'facts': {'n_sensors': SENSORS}, 'stimulus_id': np.array(ids), 'test': np.arange(IMAGES) >= 40,
                'target': trials.reshape(IMAGES, REPEATS, -1).mean(axis=1),
                'ceiling': noise_ceiling(trials, image, viewing, REPEATS)[0] / 100,
                'bin_start': np.tile(starts[kept], SENSORS)}

    def fit(features, layers, part):
        folds = [(~part['test'], part['test'])]
        return cross_validated_r(features, part['target'], folds, ridge(1.0, NormalEquations()))[0], {}

    def curve(r, part):
        """Each time bin against its own ceiling: {bin start: (value, median r, ceiling)}; a bin where no
        sensor counts is left out."""
        out = {}
        for start in np.unique(part['bin_start']):
            at = part['bin_start'] == start
            if (np.isfinite(r[at]) & (part['ceiling'][at] > 0)).any():
                score = voxel_score(benchmark, r[at], part['ceiling'][at])
                out[int(start)] = (float(score), float(score.attrs['raw']), float(score.attrs['ceiling']))
        return out

    def facts(points):
        times = sorted(points)
        value, median_r = (np.array([points[t][i] for t in times]) for i in (0, 1))
        return {'time_course_ms': times, 'time_course_value': value.tolist(),
                'time_course_median_r': median_r.tolist(), 'peak_time_ms': times[int(np.argmax(median_r))],
                'window_means': {f'{a}-{b}': float(np.mean([v for t, v in zip(times, value) if a <= t < b]))
                                 for a, b in windows}}

    def value(benchmark, r, part):
        points = curve(r, part)
        mean = lambda i: float(np.mean([point[i] for point in points.values()]))
        return mean(0), mean(1), mean(2), facts(points)

    def stated(layers, fitted):
        points = [curve(r, part) for part, r in fitted.values()]
        common = sorted(set.intersection(*(set(p) for p in points)))
        return {'window_ms': [30, late_end], 'unit': 'mean over the time bins of the window of sign(m) m^2 / C per '
                                                     'bin, m the median r and C the median ceiling of its sensors',
                **facts({t: tuple(np.mean([p[t][i] for p in points]) for i in range(3)) for t in common})}

    benchmark = VoxelBenchmark('SensorTime-made-up', region='cortex', participants=('p1', 'p2'), bibtex='',
                               stimuli=lambda: images, data=data, fit=fit, value=value, stated=stated)
    return benchmark

BUILDERS = {'StLaurent2026-cortex': _stlaurent('cortex'), 'StLaurent2026-V1': _stlaurent('V1'),
            'Hebart2023-cortex': _hebart,
            'Paugam2025-cortex': _paugam, 'Allen2022-cortex': _allen, 'Gifford2022-EEG': _gifford,
            'Lahner2024-clips': _lahner('Lahner2024-fMRI-naturalistic'),
            'Lahner2024-frames': _lahner('Lahner2024-fMRI-naturalistic-frames'),
            'Lahner2024-multimodal': _lahner('Lahner2024-fMRI-naturalistic-multimodal'),
            'Algonauts2025-video': _algonauts, 'Algonauts2027-shinobi': _algonauts2027, 'LeBel2023': _lebel, 'Yeatman2021-readout': _yeatman,
            'SensorTime-made-up': _sensor_time}
NOT_COVERED = {     # registered, with the reason they are not a case of their own
    'the other StLaurent2026 regions, Allen2022 forms, Lahner2024 ROI variants, Algonauts2025 forms and splits, '
    'the Algonauts2027 Mario and Mario 3 games, '
    'LeBel2023 variants, Yeatman2021 readout on images': 'the class and path of a covered case, other arguments',
    'CogGym, EWoK, GridGame, NodeKit, Sun2025, Paugam2025 buttons, Yeatman2021 answer variants':
        'no neural channel requested (behavior or an external library)',
}


_ALL = tuple(BUILDERS)
KNOWN = {}
BANDED = {'Allen2022-cortex', 'StLaurent2026-cortex', 'Hebart2023-cortex', 'Paugam2025-cortex',
          'Gifford2022-EEG'}   # banded_ridge


class _StandIn(Subject):
    """Answers every requested channel for the stimuli it is shown; ``mode`` changes one thing."""

    def __init__(self, benchmark, mode='whole', out_channels=None, layers=LAYERS, width=WIDTH, bins=None,
                 dtype=np.float32):
        self._in, self.mode, self.calls = frozenset(benchmark_input_channels(benchmark)), mode, 0
        self.requested = []     # the outputs each session requests, in session order
        self._out = frozenset(out_channels or benchmark.requested_output_channels)
        self.layers, self.width, self.dtype = layers, width, dtype
        self.bins = {'nan-bin': 2, 'empty-bins': 0}.get(mode, bins)

    identifier = property(lambda self: f'stand-in-{self.mode}')
    in_channels = property(lambda self: self._in)
    out_channels = property(lambda self: self._out)

    def reset(self):
        pass

    def participate(self, session):
        self.calls += 1
        self.requested.append(session.outputs)
        ids = [str(i) for i in session_stimuli(session, drain_session_inputs(session))['stimulus_id']]
        for channel in list(session.outputs) + (['neural:unrequested'] if self.mode == 'extra' else []):
            for part, layers in self._parts():
                session.respond(StreamEvent(channel, self._assembly(ids, layers, part), None,
                                            {} if part is None else {'neuroid_part': part}))

    def _parts(self):
        return {'parts': [(layer, [layer]) for layer in self.layers],
                'reversed': [(layer, [layer]) for layer in self.layers[::-1]],
                'twice': [('a', ['l0']), ('b', ['l0'])], 'unnamed': [('a', [None]), ('b', [None])]
                }.get(self.mode, [(None, list(self.layers))])

    def _assembly(self, ids, layers, part):
        values, coords = _values(ids, layers, self.width, part, self.dtype)
        if self.mode in ('nan-first', 'nan-row'):
            values[0 if self.mode == 'nan-first' else len(ids) // 2, 0] = np.nan
        if self.bins is None:
            return NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords=coords)
        values = np.repeat(values[:, :, None], self.bins, axis=2)
        if self.mode == 'nan-bin':
            values[0, 0, 1] = np.nan
        return NeuroidAssembly(values, dims=['presentation', 'neuroid', 'time_bin'], coords={
            **coords, 'time_bin_start': ('time_bin', [100 * b for b in range(self.bins)]),
            'time_bin_end': ('time_bin', [100 * b + 100 for b in range(self.bins)])})


def _values(ids, layers, width=WIDTH, part=None, dtype=np.float32):
    """Values made from each stimulus and layer, and their coordinates (a layer ``None``: no layer coordinate)."""
    values = np.stack([np.concatenate([np.random.default_rng(zlib.crc32(f'{i}|{layer}'.encode())).standard_normal(
        width) for layer in layers]) for i in ids]).astype(dtype)
    coords = {'stimulus_id': ('presentation', ids), 'row': ('presentation', np.arange(len(ids))),
              'neuroid_id': ('neuroid', [f'{part}.{layer}.{n}' for layer in layers for n in range(width)])}
    if layers[0] is not None:
        coords['layer'] = ('neuroid', [layer for layer in layers for _ in range(width)])
    return values, coords


def _response(ids, layers):
    return NeuroidAssembly(*_values(ids, layers), dims=['presentation', 'neuroid'])


def _run(name, tmp_path, monkeypatch, mode='whole'):
    tmp_path.mkdir(exist_ok=True)
    benchmark = BUILDERS[name](tmp_path, monkeypatch)
    return brainscore.score(_StandIn(benchmark, mode), benchmark, check_mem=False)


def _cases(*checks):
    return [pytest.param(name, check, id=f'{name}-{check}', marks=[pytest.mark.xfail(
        strict=True, reason=KNOWN[name, check])] if (name, check) in KNOWN else [])
        for name in BUILDERS for check in checks]


@pytest.mark.parametrize('name, mode', _cases('nan-first', 'nan-row', 'nan-bin', 'empty-bins', 'twice', 'unnamed'))
def test_a_response_that_is_not_valid_is_an_error_of_the_run(name, mode, tmp_path, monkeypatch):
    """A refusal of the response names the channel or the subject (or the layer given twice); a later failure
    of the fit (a solver that meets a NaN, a crash on an axis) is not one."""
    with pytest.raises(Exception, match='neural:|stand-in-|twice') as raised:
        _run(name, tmp_path, monkeypatch, mode)
    assert not isinstance(raised.value, AssertionError)


@pytest.mark.parametrize('name, mode', _cases('parts', 'reversed'))
def test_a_response_in_parts_gives_the_values_of_the_whole_response(name, mode, tmp_path, monkeypatch):
    whole, parted = (float(_run(name, tmp_path / m, monkeypatch, m)) for m in ('whole', mode))
    assert np.isfinite(whole)
    if name in BANDED:      # each band of the whole-brain fit, in the order of the layer names: equal bit for bit
        assert float(parted).hex() == float(whole).hex()
    else:                   # a fit on the layers joined in one array: another order sums in another order (rounding)
        assert parted == pytest.approx(whole, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize('name, check', _cases('not-applicable', 'unrequested'))
def test_an_incompatible_subject_is_not_applicable_before_any_call_and_an_unrequested_answer_is_refused(
        name, check, tmp_path, monkeypatch):
    if check == 'unrequested':
        with pytest.raises(ValueError):
            _run(name, tmp_path, monkeypatch, 'extra')
        return
    benchmark = BUILDERS[name](tmp_path, monkeypatch)
    subject = _StandIn(benchmark, out_channels={'neural:not-a-region-of-any-benchmark'})
    score = brainscore.score(subject, benchmark, check_mem=False)
    assert np.isnan(float(score)) and subject.calls == 0


@pytest.mark.parametrize('name', BUILDERS)
def test_each_session_requests_exactly_the_outputs_the_benchmark_names(name, tmp_path, monkeypatch):
    """Contract Rule 5.1a: each session asks only outputs the benchmark names, and its sessions together ask every
    one (a benchmark may record its regions in one session per input stream, as Lahner2024 multimodal does)."""
    benchmark = BUILDERS[name](tmp_path, monkeypatch)
    subject = _StandIn(benchmark)
    brainscore.score(subject, benchmark, check_mem=False)
    named = set(benchmark.requested_output_channels)
    assert subject.requested and all(outputs and set(outputs) <= named for outputs in subject.requested)
    assert set().union(*subject.requested) == named


def _images(labels):
    import pandas as pd
    from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
    ids = [f'{label}-{i}' for i, label in enumerate(labels)]
    images = StimulusSet(pd.DataFrame({'stimulus_id': ids, 'image_path': ids, 'image_label': labels}))
    images.identifier, images.stimulus_paths = f'driver-images-{len(ids)}', dict(zip(ids, ids))
    return images


class _Extractor:
    """Records the layers of each call; answers values made from the stimulus and the layer."""

    def __init__(self, independent_layers):
        self.identifier, self.independent_layers, self.calls = 'driver-extractor', independent_layers, []

    def __call__(self, stimuli, layers):
        self.calls.append(list(layers))
        return _response([str(i) for i in stimuli['stimulus_id']], list(layers))


def _driver_model(regions, extractor, readout=False):
    from brainscore import BrainScoreModel
    parts = {'behavioral_readout_layer': 'readout',
             'behavior_map': {'behavior:choice': ('readout', 'argmax')}} if readout else {}
    return BrainScoreModel('driver-model', region_layer_map=regions, extractor={'vision': extractor}, **parts)


def test_a_model_records_two_regions_in_one_pass_each_when_the_session_asks_one_layer_per_pass():
    from brainscore_core.streaming_helpers import stimulus_session
    extractor = _Extractor(independent_layers=True)
    model = _driver_model({'V1': 'l1', 'IT': 'l2'}, extractor)
    model.participate(stimulus_session(_images(['cat', 'dog']), ['neural:V1', 'neural:IT'], None, layers_per_pass=1))
    joint = [call for call in extractor.calls if len(call) > 1]
    assert extractor.calls and not joint, f'layers recorded in one call: {joint}'


class _LayerCountExtractor(_Extractor):
    """A layer's values depend on the other layers of the call (a stand-in for a forward pass that changes with
    what is asked): each value is shifted by the count of layers asked."""

    def __call__(self, stimuli, layers):
        return super().__call__(stimuli, layers) + len(layers)


def test_limit_a_readout_task_records_its_region_in_the_pass_that_gives_the_answer():
    """Limit (``_model/behavioral.py``): during a readout task the recording is the activity of the pass that gave
    the answer, one call with the readout layer, also on an extractor that does not state independent layers; its
    region values then differ from the region recorded alone (here by 1, the stand-in's shift for the extra layer).
    No registered benchmark asks for a readout and a region in one session (each states one output family)."""
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice
    from brainscore_core.streaming_helpers import neural_response, stimulus_session
    task = TaskContext(response=Choice(['cat', 'dog']), fitting_stimuli=_images(['cat', 'dog'] * 4))
    extractor = _LayerCountExtractor(independent_layers=False)
    session = stimulus_session(_images(['cat', 'dog']), ['behavior:choice', 'neural:V4'], task)
    _driver_model({'V4': 'l3'}, extractor, readout=True).participate(session)
    assert ['readout', 'l3'] in extractor.calls                 # one pass for the answer and the recording
    during_task = session.collect('neural:V4')
    alone = neural_response(_driver_model({'V4': 'l3'}, _LayerCountExtractor(independent_layers=False)),
                            _images(['cat', 'dog']), ['neural:V4'])
    np.testing.assert_allclose(during_task.values - alone.values, 1, atol=1e-5)


def test_join_events_joins_an_addressed_behavior_channel_as_collect_or_refuses_it_and_checks_the_channel():
    from brainscore_core import streaming
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice
    from brainscore_core.streaming_helpers import stimulus_session
    task = TaskContext(response=Choice(['cat', 'dog']))
    session = stimulus_session(_images(['cat', 'dog']), ['behavior:choice'], task)
    while (event := session.next_input()) is not None:
        session.respond(StreamEvent('behavior:choice', 'cat', None, {'stimulus_id': event.meta['stimulus_id']}))
    collected, events = session.collect('behavior:choice'), list(session.emitted)
    try:
        assert streaming.join_events('behavior:choice', events).equals(collected)
    except ValueError:
        pass                                    # refused: only collect joins the checked answers
    with pytest.raises(ValueError):
        streaming.join_events('neural:V1', [StreamEvent('neural:IT', _response(['cat-0'], ['l0']), None)])


def test_a_sensor_time_target_scores_a_static_response_and_states_an_averaged_time_axis(tmp_path, monkeypatch):
    """A subject with no time axis gives one response for each image, used for every time bin; one with its own time
    bins (here two equal bins) gives the same value and the score states the count; a NaN in one bin is an error."""
    benchmark = _sensor_time(tmp_path, monkeypatch)
    static = brainscore.score(_StandIn(benchmark), benchmark, check_mem=False)
    timed = brainscore.score(_StandIn(benchmark, bins=2), benchmark, check_mem=False)
    assert 'time_bins_averaged' not in static.attrs and timed.attrs['time_bins_averaged'] == 2
    assert float(timed).hex() == float(static).hex() and 0 < float(static) < 2
    assert static.attrs['peak_time_ms'] == 60 and static.attrs['time_course_ms'][0] == 30
    assert set(static.attrs['window_means']) == {'30-60', '60-90', '90-110'}
    with pytest.raises(Exception, match='neural:|stand-in-'):
        brainscore.score(_StandIn(benchmark, 'nan-bin'), benchmark, check_mem=False)

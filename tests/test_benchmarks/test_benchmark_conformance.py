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


def _paugam(tmp_path, monkeypatch):
    from brainscore.benchmarks.paugam2025 import test as made_up
    return made_up._benchmark(made_up.packaged.__wrapped__(tmp_path, monkeypatch))


def _allen(tmp_path, monkeypatch):
    from brainscore.benchmarks.allen2022 import test as made_up
    return made_up._benchmark(made_up.packaged.__wrapped__(tmp_path, monkeypatch), layers_per_pass=1)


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


BUILDERS = {'StLaurent2026-cortex': _stlaurent('cortex'), 'StLaurent2026-V1': _stlaurent('V1'),
            'Paugam2025-cortex': _paugam, 'Allen2022-cortex': _allen,
            'Lahner2024-clips': _lahner('Lahner2024-fMRI-naturalistic'),
            'Lahner2024-frames': _lahner('Lahner2024-fMRI-naturalistic-frames'),
            'Lahner2024-multimodal': _lahner('Lahner2024-fMRI-naturalistic-multimodal'),
            'Algonauts2025-video': _algonauts, 'LeBel2023': _lebel, 'Yeatman2021-readout': _yeatman}
NOT_COVERED = {     # registered, with the reason they are not a case of their own
    'the other StLaurent2026 regions, Allen2022 forms, Lahner2024 ROI variants, Algonauts2025 forms and splits, '
    'LeBel2023 variants, Yeatman2021 readout on images': 'the class and path of a covered case, other arguments',
    'CogGym, EWoK, GridGame, NodeKit, Sun2025, Paugam2025 buttons, Yeatman2021 answer variants':
        'no neural channel requested (behavior or an external library)',
}


def _known(check, fault, *names):
    return {(name, check): fault for name in names}


_ALL = tuple(BUILDERS)
_F1 = 'F1 (cortex-210 H1, finite-211 M1): no refusal of a value that is not a number; a silent score or a late fit error'
_F1_BIN = 'F1 (finite-211 M1): the time mean skips the NaN of one time bin; a silent score'
_F4 = 'F4 (finite-211 H2): an empty time axis is not refused; a silent score or a late fit error'
_F2 = 'F2 (cortex-210 H2): a layer given twice across parts is joined or overwritten without an error'
_F3 = 'F3 (cortex-210 M2): parts in another order change the value'
KNOWN = {**_known('nan-first', _F1, *_ALL), **_known('nan-row', _F1, *_ALL),
         **_known('nan-bin', _F1_BIN, *_ALL[:-1]), **_known('empty-bins', _F4, *_ALL[:-1]),
         **_known('twice', _F2, *(n for n in _ALL if n != 'Allen2022-cortex')),
         **_known('unnamed', _F2, *(n for n in _ALL if n != 'Allen2022-cortex')),
         **_known('reversed', _F3, 'StLaurent2026-cortex', 'Paugam2025-cortex')}


class _StandIn(Subject):
    """Answers every requested channel for the stimuli it is shown; ``mode`` changes one thing."""

    def __init__(self, benchmark, mode='whole', out_channels=None, layers=LAYERS, width=WIDTH, bins=None,
                 dtype=np.float32):
        self._in, self.mode, self.calls = frozenset(benchmark_input_channels(benchmark)), mode, 0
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
    assert np.isfinite(whole) and parted == pytest.approx(whole, rel=1e-5, abs=1e-6)     # rounding of the order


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


@pytest.mark.parametrize('regions, outputs', [
    pytest.param({'V1': 'l1', 'IT': 'l2'}, ['neural:V1', 'neural:IT'], id='two-regions-one-layer-per-pass', marks=[
        pytest.mark.xfail(strict=True, reason='F7 (unified#206 H2): two regions share one pass beyond layers_per_pass')]),
    pytest.param({'V4': 'l3'}, ['behavior:choice', 'neural:V4'], id='readout-of-dependent-layers', marks=[
        pytest.mark.xfail(strict=True, reason='F7 (unified#206 M4): the readout and the region share one call of an '
                                              'extractor that does not state independent layers')])])
def test_a_model_records_its_layers_as_the_session_and_its_extractor_allow(regions, outputs):
    from brainscore import BrainScoreModel
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice
    from brainscore_core.streaming_helpers import stimulus_session
    extractor = _Extractor(independent_layers=len(regions) > 1)
    readout = {} if len(regions) > 1 else {'behavioral_readout_layer': 'readout',
                                           'behavior_map': {'behavior:choice': ('readout', 'argmax')}}
    model = BrainScoreModel('driver-model', region_layer_map=regions, extractor={'vision': extractor}, **readout)
    task = None if len(regions) > 1 else TaskContext(response=Choice(['cat', 'dog']),
                                                     fitting_stimuli=_images(['cat', 'dog'] * 4))
    per_pass = {'layers_per_pass': 1} if len(regions) > 1 else {}
    model.participate(stimulus_session(_images(['cat', 'dog']), outputs, task, **per_pass))
    joint = [call for call in extractor.calls if len(call) > 1]
    assert extractor.calls and not joint, f'layers recorded in one call: {joint}'


@pytest.mark.xfail(strict=True, reason='F7 (core#279 H1, M3): no public join_events in the pinned core; '
                                       'core#279 adds it and its named repairs refuse these two cases')
def test_join_events_joins_an_addressed_behavior_channel_as_collect_or_refuses_it_and_checks_the_channel():
    from brainscore_core import streaming
    from brainscore_core.contract import TaskContext
    from brainscore_core.responses import Choice
    from brainscore_core.streaming_helpers import stimulus_session
    session = stimulus_session(_images(['cat', 'dog']), ['behavior:choice'], TaskContext(response=Choice(['cat', 'dog'])))
    while (event := session.next_input()) is not None:
        session.respond(StreamEvent('behavior:choice', 'cat', None, {'stimulus_id': event.meta['stimulus_id']}))
    collected, events = session.collect('behavior:choice'), list(session.emitted)
    try:
        assert streaming.join_events('behavior:choice', events).equals(collected)
    except ValueError:
        pass                                    # refused: only collect joins the checked answers
    with pytest.raises(ValueError):
        streaming.join_events('neural:V1', [StreamEvent('neural:IT', _response(['cat-0'], ['l0']), None)])

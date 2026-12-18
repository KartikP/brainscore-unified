"""The Algonauts 2027 benchmark against the frozen numbers of its own class before it moved onto ``VoxelBenchmark``
(``algonauts2027_frozen.json``, made at ``4bc2f97f`` by :func:`record` with the real ridge).

Each case runs on a tiny synthetic package of its game with fake media and a subject that answers from the
identifiers it is shown (in mode ``index``, also from the ``stimulus_index`` of each input event). The record holds
what the subject was asked (rows, row index, the ``stimulus_index`` of each event, columns, shown values, every key
and value of the path map, time bins, layers per pass, trial memory) and the rows of each fit (digests of ``x`` and ``y``), which are equal on every machine, and
the numbers of the fit (penalty, r of each parcel, mean r, score), which come from the BLAS of the machine: they are
compared bit for bit on the machine and versions that made the file (``platform``), and elsewhere each score is
checked against the means of its own participants.
"""
import dataclasses
import hashlib
import json
import platform
import sys
import zlib
from decimal import Decimal
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore.benchmarks import region_score
from brainscore.benchmarks.algonauts2027 import media, scoring, splits
from brainscore.data.algonauts2027.data_packaging.package import GAMES, INTERVAL_COLUMNS, align_run
from brainscore_core.contract import Subject
from brainscore_core.execution_plan import ExecutionPlan
from brainscore_core.streaming import StreamEvent
from brainscore_core.streaming_helpers import drain_session_inputs
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from tests.test_benchmarks.test_algonauts2027_media import FakeCodec

FROZEN = Path(__file__).with_name('algonauts2027_frozen.json')
SCANS, ONSET, DURATION = 12, '0.5', '16.0'      # scans 1 to 10 of each run are the 10 intervals of its one video
CASES = {
    'shinobi-test-video-audio': {},
    'shinobi-test-image': {'inputs': ['vision:image']},
    'shinobi-test-video': {'inputs': ['vision:video']},
    'shinobi-test-image-video': {'inputs': ['vision:image', 'vision:video']},
    'shinobi-test-shuffled': {'mode': 'shuffled'},
    'shinobi-test-two-bins': {'bins': 2},
    'shinobi-test-float64': {'mode': 'float64'},
    'shinobi-test-float64-two-bins': {'mode': 'float64', 'bins': 2},
    'shinobi-test-small-sessions': {'rows': 7},
    'shinobi-validation-index-small-sessions': {'role': 'validation', 'mode': 'index', 'rows': 7},
    'shinobi-validation': {'role': 'validation'},
    'shinobi-validation-image-audio-two-bins-small': {'role': 'validation', 'inputs': ['vision:image', 'audio'],
                                                      'bins': 2, 'rows': 7},
    'mario-test': {'game': 'mario'},
    'mario3-validation': {'game': 'mario3', 'role': 'validation'},
}


def write_package(root: Path, game: str) -> Path:
    """A package of every visit of ``game`` (one run, one video each) with prepared fake media."""
    package, source, rows = root / 'package', root / 'source', []
    for participant in splits.participants(game):
        for role in splits.ROLES:
            for session in splits.visits(game, participant, role):
                video = f'{participant}_{session}_task-{game}_run-01_level-1_rep-000_recording'
                rows += align_run([dict(trial=0, stim_file=f'{video}.mp4', events=[], onset=Decimal(ONSET),
                                        duration=Decimal(DURATION))], SCANS, participant, session, 1, GAMES[game])[0]
                path = media.source_path(source, game, participant, session, video)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(DURATION)
                seed = zlib.crc32(f'{game}{participant}{session}'.encode())
                values = np.random.default_rng(seed).standard_normal((SCANS, scoring.N_PARCELS)).astype(np.float32)
                array = xr.DataArray(values, dims=('presentation', 'neuroid'), name='bold', coords={
                    'participant': ('presentation', [participant] * SCANS),
                    'session': ('presentation', [session] * SCANS), 'run': ('presentation', np.ones(SCANS, int)),
                    'scan': ('presentation', np.arange(SCANS)),
                    'scan_id': ('presentation', [scoring.scan_id(participant, session, 1, k) for k in range(SCANS)]),
                    'time': ('presentation', 1.49 * np.arange(SCANS)),
                    'neuroid_id': ('neuroid', np.arange(scoring.N_PARCELS))})
                (package / participant).mkdir(parents=True, exist_ok=True)
                array.to_netcdf(package / participant / f'{session}.nc')
    pd.DataFrame(rows, columns=INTERVAL_COLUMNS).to_csv(package / 'intervals.csv', index=False)
    for participant in splits.participants(game):
        for role in splits.ROLES:
            media.prepare(source, package, game, participant, role, codec=FakeCodec())
    return package


def _digest(value) -> str:
    if isinstance(value, np.ndarray):
        value = np.ascontiguousarray(value)
        value = [str(value.dtype), list(value.shape), hashlib.sha256(value.tobytes()).hexdigest()]
    return hashlib.sha256(json.dumps(value, default=str).encode()).hexdigest()[:16]


class Recorder(Subject):
    """Answers ``neural:cortex`` with values made from the identifiers it is shown, and records each request.
    ``mode``: ``shuffled`` (rows in reverse order), ``float64`` or ``index`` (values from the ``stimulus_index`` of
    each row's events, as a subject that reads the event meta); ``bins``: two time bins inside the scan."""
    identifier = 'recorder'
    out_channels = property(lambda self: frozenset({'neural:cortex'}))
    in_channels = property(lambda self: self._in)

    def __init__(self, root: Path, inputs=('vision:video', 'audio'), mode=None, bins=None, width=3):
        self._roots = (str(Path(root).resolve()), str(root))
        self._in, self.mode, self.bins = frozenset(inputs), mode, bins
        self.width, self.requests, self.identifiers, self.indexes = width, [], [], []

    def _relative(self, value):
        return str(value).replace(self._roots[0], '<root>').replace(self._roots[1], '<root>')

    def participate(self, session):
        table = session.stimuli
        events = drain_session_inputs(session)
        ids = [str(i) for i in table['stimulus_id']]
        paths = getattr(table, 'stimulus_paths', None) or {}
        self.identifiers.append(table.identifier)
        index = {}
        for event in events:
            index.setdefault(str(event.meta['stimulus_id']), event.meta['stimulus_index'])
        self.indexes.append(list(table.index))
        self.requests.append({
            'rows': ids, 'index': [str(i) for i in table.index], 'columns': list(table.columns),
            'event_index': [str(event.meta.get('stimulus_index')) for event in events],
            'values': _digest([[self._relative(v) for v in row] for row in table.itertuples(index=False)]),
            'events': _digest([[event.channel, self._relative(event.payload)] for event in events]),
            'path_keys': sorted(str(key) for key in paths),
            'paths': _digest({str(key): self._relative(value) for key, value in sorted(paths.items())}),
            'time_bins': [list(pair) for pair in session.time_bins or []], 'layers_per_pass': session.layers_per_pass,
            'task': session.task, 'one_answer_per_trial': session.one_answer_per_trial,
            'outputs': list(session.outputs)})
        seeds = ([zlib.crc32(f'{i}{index[i]}'.encode()) for i in ids] if self.mode == 'index' else
                 [zlib.crc32(i.encode()) for i in ids])
        values = np.stack([np.random.default_rng(seed).standard_normal(self.width).astype(np.float32)
                           for seed in seeds])
        if self.mode == 'float64':
            values = values.astype(np.float64) / 3
        if self.mode == 'shuffled':
            ids, values = ids[::-1], values[::-1]
        coords = {'stimulus_id': ('presentation', ids), 'neuroid_id': ('neuroid', [f'unit{n}' for n in
                                                                                  range(self.width)])}
        if self.bins is None:
            response = NeuroidAssembly(values, dims=['presentation', 'neuroid'], coords=coords)
        else:
            response = NeuroidAssembly(np.stack([values * 0.75, values * 1.25 + 0.1], axis=2),
                                       dims=['presentation', 'neuroid', 'time_bin'],
                                       coords={**coords, 'time_bin_start': ('time_bin', [0, 745]),
                                               'time_bin_end': ('time_bin', [745, 1490])})
        session.respond(StreamEvent('neural:cortex', response, None, {}))


def platform_tag() -> str:
    import scipy
    import sklearn
    return (f'{sys.platform} {platform.machine()} numpy {np.__version__} scipy {scipy.__version__} '
            f'scikit-learn {sklearn.__version__}')


def record(make, package: Path, case: dict) -> dict:
    """The record of one case. ``make(game, root, rows_per_session)`` builds the benchmark."""
    fits, real = [], scoring.fit_ridge

    def fit(x, y):
        model = real(x, y)
        fits.append({'x': _digest(np.asarray(x)), 'y': _digest(np.asarray(y)), 'alpha': float(model.alpha_).hex()})
        return model
    game, role = case.get('game', 'shinobi'), case.get('role', 'test')
    subject = Recorder(package, inputs=case.get('inputs', ('vision:video', 'audio')), mode=case.get('mode'),
                       bins=case.get('bins'))
    benchmark = make(game, package, case.get('rows', 2000))
    with mock.patch.object(scoring, 'fit_ridge', fit):
        score = benchmark(subject) if role == 'test' else benchmark.validate(subject)
    plan = benchmark.execution_plan
    probe = plan.probe_stimuli(subject) if callable(plan.probe_stimuli) else plan.probe_stimuli
    facts, table = score.attrs['per_participant'], score.attrs['unit_scores']
    of_participant = {participant: table['r'].values[0][table['participant'].values == participant]
                      for participant in facts}       # the r of each parcel, in parcel order
    assert region_score(score) == float(score)        # the number from the table, to the bit
    return {
        'requests': subject.requests, 'identifiers': subject.identifiers, 'indexes': subject.indexes, 'fits': fits,
        'plan': {**{field.name: getattr(plan, field.name) for field in dataclasses.fields(ExecutionPlan)
                    if field.name != 'probe_stimuli'},
                 'metric_feature_width_of_300': plan.resolved_metric_feature_width(300),
                 'probe': [list(probe.columns), len(probe), subject._relative(probe.iloc[0].tolist())]},
        'score': float(score).hex(), 'participants': list(score.attrs['participants']),
        'per_participant': {participant: {'alpha': float(fact['alpha']).hex(), 'mean_r': float(fact['mean_r']).hex(),
                                          'r': _digest(of_participant[participant]), 'undefined': fact['undefined']}
                            for participant, fact in facts.items()},
        'attrs': {key: score.attrs[key] for key in ('scored_inputs', 'input_adaptation', 'time_bins_averaged',
                                                    'feature_width', 'units_named', 'n_undefined_parcels', 'role')
                  if key in score.attrs}}


def frozen_form(full: dict) -> dict:
    """The part of a record that the frozen file keeps: the requests as one digest (the identifiers, whose text may
    change, apart), the fits, the plan and the numbers."""
    return {**{key: full[key] for key in ('fits', 'plan', 'score', 'participants', 'per_participant', 'attrs')},
            'requests': _digest(full['requests']), 'n_requests': len(full['requests'])}


def _make(game, root, rows):
    from brainscore.benchmarks.algonauts2027.benchmark import Algonauts2027Game
    return Algonauts2027Game(game, identifier=f'Algonauts2027-fMRI-{game}-cortex', root=root, rows_per_session=rows)


@pytest.fixture(scope='module')
def packages(tmp_path_factory):
    return {game: write_package(tmp_path_factory.mktemp(game), game) for game in splits.GAMES}


@pytest.mark.parametrize('name', list(CASES))
def test_the_class_gives_the_frozen_requests_rows_and_numbers(packages, name):
    case, frozen = CASES[name], json.loads(FROZEN.read_text())
    full = record(_make, packages[CASES[name].get('game', 'shinobi')], case)
    assert len(set(full['identifiers'])) == len(full['identifiers'])        # each session names its own rows
    found, expected = json.loads(json.dumps(frozen_form(full), default=str)), frozen['cases'][name]
    for key in ('requests', 'n_requests', 'plan', 'participants', 'attrs'):
        assert found[key] == expected[key], key
    assert [(f['x'], f['y']) for f in found['fits']] == [(f['x'], f['y']) for f in expected['fits']]
    if frozen['platform'] == platform_tag():        # the numbers of the fit: bit for bit on the same machine
        assert (found['fits'], found['per_participant'], found['score']) == (
            expected['fits'], expected['per_participant'], expected['score'])
    else:                                           # elsewhere: the score is the mean of its participants' means
        means = [float.fromhex(found['per_participant'][p]['mean_r']) for p in found['participants']]
        assert float.fromhex(found['score']) == float(np.mean(means))

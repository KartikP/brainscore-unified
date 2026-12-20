"""Pin tests: the results of the unified code that depends on the form of xarray, frozen on xarray 2022.3.0.

The expected values are in ``xarray_pins.json`` beside this file. They were made on xarray 2022.3.0 (numpy 1.26,
pandas 2.3) with ``python tests/test_xarray_pins.py --write``, before any repair. On a later xarray these tests show
each place where a result differs from the frozen one.

Each result is described in one form for each xarray: an assembly by its class, its dimensions, the index names of
each dimension, the coordinates and levels as ``walk_coords`` gives them (name, dtype, values, attributes) grouped by
their dimensions, in their order within each group, the data with its dtype and the attributes; a ``Dataset`` by its
variables; a table by its columns and values; an error by its type. Floats are stored as hex text, so that a
comparison is bit for bit. Text values are compared, not their dtype (object on 2022.3.0, unicode later). The inputs
are small stand-ins: the cases pin the xarray steps of our code, not a model, a fit or a data set.
"""
import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore_core.metrics import Score
from brainscore_core.supported_data_standards.brainio.assemblies import (
    BehavioralAssembly, DataAssembly, NeuroidAssembly, walk_coords)
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

PINS_PATH = Path(__file__).parent / 'xarray_pins.json'


# ---------------------------------------------------------------- description, the same form on each xarray

def _plain(value):
    """A value as JSON text: floats as hex text (bit for bit), text without its dtype."""
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()] if value.ndim else _plain(value.item())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return float(value).hex()
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    return str(value)


def _dtype(values):
    values = np.asarray(values)
    return 'text or object' if values.dtype.kind in 'OUS' else str(values.dtype)


def _by_dimensions(entries):
    """Entries ``(dims, item)`` grouped by their dimensions, in their order within each group."""
    groups = {}
    for dims, item in entries:
        groups.setdefault(','.join(map(str, dims)), []).append(item)
    return groups


def describe(value):
    """``value`` in the form above; any other value as plain JSON."""
    if isinstance(value, xr.DataArray):
        return {
            'class': type(value).__name__,
            'dims': list(value.dims),
            'index_names': {dim: (list(value.indexes[dim].names) if dim in value.indexes else None)
                            for dim in value.dims},
            'coords': _by_dimensions(
                (dims, [name, _dtype(values), _plain(np.asarray(values)), describe(dict(value.coords[name].attrs))])
                for name, dims, values in walk_coords(value)),
            'data': _plain(np.asarray(value.values)),
            'data_dtype': str(value.dtype),
            'attrs': describe(dict(value.attrs)),
        }
    if isinstance(value, xr.Dataset):
        return {'class': 'Dataset', 'dims': {str(dim): int(size) for dim, size in value.sizes.items()},
                'indexes': sorted(str(name) for name in value.indexes),
                'variables': {str(name): [list(variable.dims), _dtype(variable.values), _plain(variable.values)]
                              for name, variable in value.variables.items()}}
    if isinstance(value, pd.DataFrame):
        return {'class': type(value).__name__, 'columns': [str(column) for column in value.columns],
                'values': {str(column): _plain(value[column].to_numpy()) for column in value.columns}}
    if isinstance(value, dict):
        return {str(key): describe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)) and any(isinstance(item, (xr.DataArray, dict)) for item in value):
        return [describe(item) for item in value]
    return _plain(value)


def outcome(function, *args, **kwargs):
    """The description of the result of the call, or ``{'error': <type>}`` for an error it raises."""
    try:
        return describe(function(*args, **kwargs))
    except Exception as error:
        return {'error': type(error).__name__}


def file_variables(path):
    """The variables of a netCDF file, grouped by their dimensions, in file order within each group: name, dtype,
    values and attributes. Read with netCDF4 itself, as the files are written."""
    with netCDF4.Dataset(path) as dataset:
        return _by_dimensions(
            (variable.dimensions, [name, _dtype(variable[:]), _plain(np.asarray(variable[:])),
                                   {key: _plain(variable.getncattr(key)) for key in variable.ncattrs()
                                    if key != 'coordinates'}])
            for name, variable in dataset.variables.items())


# ---------------------------------------------------------------- inputs

def neuroids(scale=3., neuroid_ids=('m.l1.0', 'm.l1.1', 'm.l2.0', 'm.l2.1'), layers=('l1', 'l2')):
    """A recording of 4 presentations x 2 neuroids of each layer, each axis with a MultiIndex."""
    count = 2 * len(layers)
    return NeuroidAssembly(np.arange(4. * count).reshape(4, count) / scale, coords={
        'stimulus_id': ('presentation', ['a', 'b', 'c', 'd']),
        'object_name': ('presentation', ['x', 'y', 'x', 'y']),
        'model': ('neuroid', ['m'] * count),
        'layer': ('neuroid', [layer for layer in layers for _ in range(2)]),
        'neuroid_num': ('neuroid', [0, 1] * len(layers)),
        'neuroid_id': ('neuroid', list(neuroid_ids))}, dims=['presentation', 'neuroid'])


def one_layer(layer, values, stimuli=('a', 'b')):
    """One layer's units for ``stimuli``, as an extractor gives them."""
    count = len(values[0])
    return NeuroidAssembly(np.asarray(values, dtype=float), coords={
        'stimulus_id': ('presentation', list(stimuli)),
        'object_name': ('presentation', ['x', 'y'][:len(stimuli)]),
        'layer': ('neuroid', [layer] * count),
        'neuroid_num': ('neuroid', list(range(count))),
        'neuroid_id': ('neuroid', [f'{layer}.{unit}' for unit in range(count)])}, dims=['presentation', 'neuroid'])


def stimulus_table():
    table = StimulusSet({'stimulus_id': ['a', 'b', 'c', 'd'], 'filename': ['a.png', 'b.png', 'c.png', 'd.png'],
                         'object_name': ['x', 'y', 'x', 'y']})
    table.identifier = 'pins'
    return table


@contextmanager
def patched(owner, **names):
    with mock.patch.multiple(owner, **names):
        yield


# ---------------------------------------------------------------- cases: B1, the walk of indexes

def _index_walks(folder):
    from brainscore._model import channels
    from brainscore._model.recording import _same_axes
    from brainscore.run_record import PayloadCodec
    selector = SimpleNamespace(layer_paths=['l1', 'l2'], required_layers=['l1', 'l2'])
    on_presentation = NeuroidAssembly(np.zeros((2, 2)), coords={
        'stimulus_id': ('presentation', ['a', 'b']), 'layer': ('presentation', ['l1', 'l2']),
        'neuroid_id': ('neuroid', ['n1', 'n2']), 'neuroid_num': ('neuroid', [0, 1])}, dims=['presentation', 'neuroid'])
    with patched(channels, region_selector=lambda model, region: selector):
        yield 'channels/layer_on_neuroid', outcome(channels.check_layer_provenance, None, neuroids(), 'IT')
        yield 'channels/layer_on_neuroid_part', outcome(channels.check_layer_provenance, None,
                                                        neuroids().isel(neuroid=[2, 3]), 'IT',
                                                        part=['l2'])
        yield 'channels/layer_on_presentation', outcome(channels.check_layer_provenance, None, on_presentation, 'IT')
    first, second = neuroids().isel(presentation=[0]), neuroids().isel(presentation=[1])
    other_units = neuroids(neuroid_ids=['p1', 'p2', 'p3', 'p4']).isel(presentation=[1])
    yield 'recording/same_axes_other_stimulus', outcome(_same_axes, first, second)
    yield 'recording/same_axes_other_units', outcome(_same_axes, first, other_units)
    yield 'recording/same_axes_other_sizes', outcome(_same_axes, first, neuroids().isel(presentation=[1, 2]))

    codec = PayloadCodec(folder)
    score = Score([.5, .25], coords={'region': ['IT', 'V4'], 'layer': ('region', ['l1', 'l2'])}, dims=['region'])
    behavior = BehavioralAssembly([['dog'], ['cat']], coords={'stimulus_id': ('presentation', ['a', 'b']),
                                                              'truth': ('presentation', ['dog', 'dog']),
                                                              'choice': ['label']}, dims=['presentation', 'choice'])
    for name, value in (('neuroid_assembly', neuroids()), ('data_array', xr.DataArray(neuroids())),
                        ('behavioral_assembly', behavior), ('score', score),
                        ('data_assembly_one_coordinate', DataAssembly(
                            [1., 2.], coords={'stimulus_id': ('presentation', ['a', 'b'])}, dims=['presentation']))):
        encoded = json.loads(json.dumps(codec.encode(value)))
        yield f'run_record/encode/{name}', encoded
        yield f'run_record/decode/{name}', describe(codec.decode(encoded))


# ---------------------------------------------------------------- cases: B1, sites written for both forms

def _both_forms():
    from brainscore._model.answers import readout_probabilities
    from brainscore.benchmarks._voxel_benchmark import _unit_names
    from brainscore.benchmarks.lahner2024 import benchmark_timeresolved
    from brainscore.benchmarks.lahner2024._util import read_stimulus_ids
    from brainscore.experiments._trials import _per_trial_coords
    from brainscore.model_helpers.extractors import attach_stimulus_set, in_layer_order
    from brainscore.presentation import response_stimulus_ids

    readout = BehavioralAssembly(np.arange(8.).reshape(4, 2) / 8, coords={
        'stimulus_id': ('presentation', ['a', 'b', 'c', 'd']), 'zeta': ('presentation', [1, 2, 3, 4]),
        'object_name': ('presentation', ['x', 'y', 'x', 'y']), 'choice': ['dog', 'cat']},
        dims=['presentation', 'choice'])
    yield 'answers/readout_probabilities', outcome(readout_probabilities, readout, stimulus_table())

    single = DataAssembly([1., 2.], coords={'stimulus_id': ('presentation', ['b', 'a'])}, dims=['presentation'])
    yield 'presentation/level', outcome(response_stimulus_ids, neuroids(), ['d', 'c', 'b', 'a'])
    yield 'presentation/single_index', outcome(response_stimulus_ids, single, ['a', 'b'])
    yield 'presentation/missing', outcome(response_stimulus_ids, neuroids(), ['a', 'b'])

    yield 'trials/per_trial_coords', outcome(_per_trial_coords, neuroids().assign_coords(
        trial_state=('presentation', ['ok', 'ok', 'invalid', 'ok'])))

    no_names = NeuroidAssembly(np.zeros((1, 2)), coords={
        'stimulus_id': ('presentation', ['a']), 'layer': ('neuroid', ['l1', 'l1']),
        'neuroid_num': ('neuroid', [0, 1])}, dims=['presentation', 'neuroid'])
    one_unit_index = DataAssembly([[1., 2.]], coords={'stimulus_id': ('presentation', ['a']),
                                                       'neuroid_id': ('neuroid', ['n1', 'n2'])},
                                  dims=['presentation', 'neuroid'])
    yield 'voxel/unit_names_level', outcome(_unit_names, neuroids())
    yield 'voxel/unit_names_single_index', outcome(_unit_names, one_unit_index)
    yield 'voxel/unit_names_none', outcome(_unit_names, no_names)

    clips = NeuroidAssembly(np.zeros((2, 1)), coords={'clip_id': ('presentation', ['c1', 'c2']),
                                                      'frame': ('presentation', [0, 0]),
                                                      'neuroid_id': ('neuroid', ['n1'])}, dims=['presentation', 'neuroid'])
    plain = xr.DataArray(np.zeros((2, 1)), coords={'stimulus_id': ('presentation', ['s1', 's2'])},
                         dims=['presentation', 'neuroid'])
    yield 'lahner/read_stimulus_ids_level', outcome(read_stimulus_ids, neuroids())
    yield 'lahner/read_stimulus_ids_clip_level', outcome(read_stimulus_ids, clips)
    yield 'lahner/read_stimulus_ids_coordinate', outcome(read_stimulus_ids, plain)

    timeresolved = NeuroidAssembly(np.zeros((2, 3, 2)), coords={
        'stimulus_id': ('presentation', ['a', 'b']), 'subject': ('presentation', ['s1', 's1']),
        'run': ('presentation', [1, 1]), 'task': ('presentation', ['test', 'test']),
        'n_valid_TR': ('presentation', [3, 3]), 'neuroid_id': ('neuroid', ['v0', 'v1', 'v2']),
        'time_bin_start_ms': ('time_bin', [0, 1000]), 'time_bin_end_ms': ('time_bin', [1000, 2000])},
        dims=['presentation', 'neuroid', 'time_bin'])
    check = benchmark_timeresolved.Lahner2024BOLDMoments_timeresolved._sanity_check_assembly
    with patched(benchmark_timeresolved, _VERTICES=3):
        yield 'lahner/timeresolved_sanity_check', outcome(check, None, timeresolved)
        yield 'lahner/timeresolved_sanity_check_no_task', outcome(check, None, timeresolved.reset_index(
            'presentation').drop_vars('task').set_index(presentation=['stimulus_id', 'subject', 'run', 'n_valid_TR']))

    yield 'extractors/in_layer_order', outcome(in_layer_order, neuroids(), ['l2', 'l1'])
    yield 'extractors/attach_stimulus_set_multiindex', outcome(attach_stimulus_set, neuroids(), stimulus_table())
    positions = xr.DataArray(np.zeros((4, 1)), coords={'presentation': [0, 1, 2, 3]}, dims=['presentation', 'neuroid'])
    yield 'extractors/attach_stimulus_set_positions', outcome(attach_stimulus_set, positions, stimulus_table())


# ---------------------------------------------------------------- cases: B5, a pandas MultiIndex given as a coordinate

def _multiindex_coordinates():
    from brainscore._model.dispatch import _layers_of
    from brainscore.model_helpers.extractors import labelled
    shared = neuroids()
    shared.attrs['description'] = 'shared'
    yield 'dispatch/layers_of_one', outcome(_layers_of, shared, ['l2'])
    yield 'dispatch/layers_of_two', outcome(_layers_of, shared, ['l1', 'l2'])
    yield 'dispatch/layers_of_other_order', outcome(_layers_of, shared, ['l2', 'l1'])
    yield 'extractors/labelled_levels', outcome(labelled, neuroids(), 'other-model')
    without_ids = NeuroidAssembly(np.zeros((1, 2)), coords={
        'stimulus_id': ('presentation', ['a']), 'model': ('neuroid', ['m', 'm']), 'layer': ('neuroid', ['l1', 'l2']),
        'neuroid_num': ('neuroid', [0, 0])}, dims=['presentation', 'neuroid'])
    yield 'extractors/labelled_new_ids', outcome(labelled, without_ids, 'other-model')
    yield 'extractors/labelled_same_model', outcome(labelled, neuroids(), 'm')


# ---------------------------------------------------------------- cases: B3, a groupby on a level

def _grouping():
    from brainscore.benchmarks.lahner2024.benchmark import _participant_mean
    assembly = NeuroidAssembly(np.arange(12.).reshape(4, 3, 1) / 7, coords={
        'stimulus_id': ('presentation', ['v2', 'v1', 'v2', 'v1']), 'subject': ('presentation', ['s1', 's1', 's2', 's2']),
        'neuroid_id': ('neuroid', ['n1', 'n2', 'n3']), 'time_bin_start': ('time_bin', [0]),
        'time_bin_end': ('time_bin', [1000])}, dims=['presentation', 'neuroid', 'time_bin'])
    yield 'lahner/participant_mean', outcome(_participant_mean, assembly, ['v1', 'v2'])


# ---------------------------------------------------------------- cases: B6, xr.concat

def _write(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    array.to_netcdf(path)


def _scans(session, rows=2, parcels=3, offset=0.):
    return xr.DataArray(np.arange(rows * parcels, dtype=np.float32).reshape(rows, parcels) / 3 + offset, coords={
        'participant': ('presentation', ['sub-01'] * rows), 'session': ('presentation', [session] * rows),
        'run': ('presentation', [1] * rows), 'scan': ('presentation', list(range(rows))),
        'scan_id': ('presentation', [f'{session}-{index}' for index in range(rows)]),
        'time': ('presentation', [1.49 * index for index in range(rows)]),
        'parcel': ('neuroid', [f'p{index}' for index in range(parcels)])}, dims=['presentation', 'neuroid'],
        attrs={'participant': 'sub-01'})


def _concatenations(folder):
    from brainscore._model import recording
    from brainscore._model.dispatch import _concat_modalities_along_neuroid
    from brainscore.benchmarks._voxel_benchmark import _joined_events
    from brainscore.benchmarks.algonauts2027 import benchmark as algonauts_benchmark
    from brainscore.data.algonauts2027 import data as algonauts_data
    from brainscore.data.cneuromod import data as cneuromod
    from brainscore.data.hebart2023 import data as hebart

    l1, l2 = one_layer('l1', [[1., 2.], [3., 4.]]), one_layer('l2', [[5.], [6.]])
    yield 'dispatch/concat_modalities', outcome(_concat_modalities_along_neuroid, [l1, l2], xr)

    events = [SimpleNamespace(payload=one_layer('l1', [[1., 2.]], stimuli=('a',))),
              SimpleNamespace(payload=one_layer('l1', [[3., 4.]], stimuli=('b',)))]
    yield 'voxel/joined_events', outcome(_joined_events, 'neural:IT', events)

    selector = SimpleNamespace(required_layers=['l1', 'l2'], gathers_units=True, gather_units=lambda units: units)
    with patched(recording, region_selector=lambda owner, region: selector):
        yield 'recording/gather_region', outcome(recording.gather_region, None, 'IT', [l1, l2])

    extracted = {('l1', 'l2'): neuroids(), ('l3',): neuroids(scale=5., neuroid_ids=['m.l3.0', 'm.l3.1'], layers=['l3'])}
    selectors = {'IT': SimpleNamespace(layer_paths=['l1', 'l2'], required_layers=['l1', 'l2'],
                                       gather_units=lambda units: units.isel(neuroid=[0, 3])),
                 'V4': SimpleNamespace(layer_paths=['l3'], required_layers=['l3'], gather_units=lambda units: units)}
    request = recording.RecordingRequest(SimpleNamespace(_region_modality_map={}))
    request.recording_regions = ['IT', 'V4']
    with patched(recording, region_selector=lambda owner, region: selectors[region],
                 extract_for_modality=lambda owner, stimuli, modality, layers: extracted[tuple(layers)]):
        yield 'recording/composite_regions', outcome(request.process_composite_regions, None, None)

    root = folder / 'algonauts'
    for session, offset in (('ses-002', 0.), ('ses-001', 10.)):
        _write(root / 'sub-01' / f'{session}.nc', _scans(session, offset=offset))
    yield 'algonauts2027/load_timeseries', outcome(algonauts_data.load_timeseries, 'sub-01', root=root)
    game = SimpleNamespace(_game='mario', _dataset='Algonauts2027-mario', _folder=lambda: root)
    with patched(algonauts_benchmark.splits, visits=lambda game, participant, role: {
            'fit': ('ses-002',), 'test': ('ses-001',)}[role]):
        yield 'algonauts2027/benchmark_scans', outcome(algonauts_benchmark.Algonauts2027Game._scans, game, 'sub-01',
                                                       ('fit', 'test'))

    mario = folder / 'mario'
    for session, offset in (('ses-001', 0.), ('ses-002', 5.)):
        _write(mario / 'sub-01' / session / 'timeseries_cneuromod2026.nc', _scans(session, offset=offset))
    yield 'cneuromod/load_timeseries', outcome(cneuromod.load_timeseries, 'sub-01', root=mario)
    things = folder / 'things'
    for session, ids, responses in (('ses-001', ['a', 'b', 'a'], ['1', 'n/a', '2']), ('ses-002', ['b', 'a'], ['1', '1'])):
        _write(things / 'sub-01' / session / 'trials.nc', xr.DataArray(
            np.arange(3. * len(ids)).reshape(len(ids), 3) / 9, coords={
                'stimulus_id': ('presentation', ids), 'response': ('presentation', responses),
                'region': ('neuroid', ['hV4', 'FFA', 'hV4']), 'voxel': ('neuroid', [0, 1, 2])},
            dims=['presentation', 'neuroid']))
    yield 'cneuromod/load_trials', outcome(cneuromod.load_trials, 'sub-01', 'hV4', root=things)

    trials = folder / 'hebart'
    voxels = pd.DataFrame({'voxel_id': [0, 1, 2], 'region': ['V1', 'IT', 'other'], 'nc_testset': [1.5, 20., 0.]})
    (trials / 'sub-01').mkdir(parents=True)
    voxels.to_csv(trials / 'sub-01' / 'voxels.csv', index=False)
    for number, session in enumerate(hebart.SESSIONS):
        _write(trials / 'sub-01' / session / 'trials.nc', xr.DataArray(
            np.full((1, 3), number, dtype=np.float32) / 3, coords={
                'stimulus_id': ('presentation', [f'img{number}']), 'trial_id': ('presentation', [number]),
                'session': ('presentation', [number + 1]), 'voxel_id': ('neuroid', [0, 1, 2])},
            dims=['presentation', 'neuroid'], attrs={'participant': 'sub-01'}))
    yield 'hebart2023/load_session', outcome(hebart.load_session, 'sub-01', 'ses-02', root=trials)
    yield 'hebart2023/load_trials', outcome(hebart.load_trials, 'sub-01', root=trials)


# ---------------------------------------------------------------- cases: B2 and own netCDF reads, LeBel2023

def lebel_build(pickle_path=None, context_window_tr=5):
    stimuli = StimulusSet({'story_id': ['s1', 's1', 's2'], 'tr_index': [0, 1, 0], 'tr_time_sec': [10., 12., 10.],
                           'sentence': ['a b', 'b c', '.'], 'stimulus_id': ['s1_tr0000', 's1_tr0001', 's2_tr0000']})
    stimuli.identifier = f'LeBel2023-context{context_window_tr}tr'
    stimuli.stimulus_paths = {}
    assembly = NeuroidAssembly(np.arange(6, dtype=np.float32).reshape(3, 2) / 3, dims=('presentation', 'neuroid'),
                               coords={'stimulus_id': ('presentation', stimuli['stimulus_id'].values),
                                       'story_id': ('presentation', stimuli['story_id'].values),
                                       'tr_index': ('presentation', stimuli['tr_index'].values),
                                       'tr_time_sec': ('presentation', stimuli['tr_time_sec'].values),
                                       'neuroid_id': ('neuroid', ['v00000', 'v00001']),
                                       'vertex_index': ('neuroid', np.arange(2)),
                                       'subject': ('neuroid', ['UTS03'] * 2)})
    assembly.name = 'LeBel2023'
    assembly.attrs['stimulus_set'] = stimuli
    assembly.attrs['tr_sec'] = 2.0
    return stimuli, assembly


def _lebel(folder):
    from brainscore.data.lebel2023 import data as lebel
    from brainscore.data.lebel2023.data_packaging import package_hosted
    with patched(lebel, build=lebel_build, _cache_dir=lambda: folder / 'cache'):
        built = lebel.load(context_window_tr=5)
        cache = next((folder / 'cache').glob('*.nc'))
        yield 'lebel2023/cache_file', file_variables(cache)
        loaded = lebel.load(context_window_tr=5)
        yield 'lebel2023/load_built', describe(built[1])
        yield 'lebel2023/load_cached', describe(loaded[1])
        yield 'lebel2023/load_cached_stimuli', describe(loaded[0])
    words = (pd.DataFrame({'stimulus_id': ['w0'], 'word': ['a']}), None, None)
    with patched(package_hosted, build=lebel_build, build_word_level=lambda pickle, context_words: words):
        files = package_hosted.write(folder / 'hosted', None)
        yield 'lebel2023/hosted_file', file_variables(files['assembly'])


# ---------------------------------------------------------------- cases: B12, a Dataset of unit rows

def _unit_tables():
    from brainscore.benchmarks._score import join_unit_rows, unit_rows
    first = unit_rows('sub-01', np.array([.5, .25]), space='fsaverage', index=[0, 3], counted=[True, False],
                      ceiling=[.75, .5], region=['V1', 'IT'])
    second = unit_rows('sub-02', np.array([[.1, .2], [.3, .4]]), space='fsaverage', index=[1, 2], counted=True,
                       fold=['f1', 'f2'], region=['IT', 'IT'])
    yield 'score/unit_rows', describe(first)
    yield 'score/join_unit_rows', outcome(join_unit_rows, [first, unit_rows(
        'sub-02', np.array([.1]), space='fsaverage', index=[1], counted=True, region=['IT'])])
    yield 'score/unit_rows_folds', describe(second)


CASES = [_index_walks, _both_forms, _multiindex_coordinates, _grouping, _concatenations, _lebel, _unit_tables]


def all_results():
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        for number, cases in enumerate(CASES):
            place = Path(folder) / str(number)
            place.mkdir()
            arguments = (place,) if cases.__code__.co_argcount else ()
            for name, result in cases(*arguments):
                assert name not in results, name
                results[name] = json.loads(json.dumps(result))
    return results


# ---------------------------------------------------------------- tests

@pytest.fixture(scope='module')
def pins():
    return json.loads(PINS_PATH.read_text())


@pytest.fixture(scope='module')
def results():
    return all_results()


def _case_names():
    """The names of the frozen cases (none before the first ``--write``; ``test_no_case_without_pin`` then fails)."""
    return sorted(json.loads(PINS_PATH.read_text())['results']) if PINS_PATH.is_file() else []


@pytest.mark.parametrize('name', _case_names())
def test_result(pins, results, name):
    assert results[name] == pins['results'][name]


def test_no_case_without_pin(pins, results):
    assert sorted(results) == sorted(pins['results'])


def test_lebel2023_cache_of_either_file_order_loads_the_same(tmp_path, pins):
    """A later xarray can write the blocks of the two dimensions in another order; the cache loads the same."""
    from brainscore.data.lebel2023 import data as lebel
    with patched(lebel, build=lebel_build, _cache_dir=lambda: tmp_path):
        lebel.load(context_window_tr=5)
        cache = next(tmp_path.glob('*.nc'))
        with xr.open_dataarray(cache) as written:
            written = written.load()
        names = list(written.coords)
        neuroid_first = [name for name in names if written[name].dims == ('neuroid',)] + \
                        [name for name in names if written[name].dims != ('neuroid',)]
        assert neuroid_first != names
        cache.unlink()
        xr.DataArray(written.values, dims=written.dims, name=written.name, attrs=written.attrs,
                     coords={name: written.coords[name].variable for name in neuroid_first}).to_netcdf(cache)
        groups = list(file_variables(cache))
        assert groups.index('neuroid') < groups.index('presentation')
        assert describe(lebel.load(context_window_tr=5)[1]) == pins['results']['lebel2023/load_cached']


if __name__ == '__main__' and sys.argv[1:] == ['--write']:
    frozen = {'versions': {'xarray': xr.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
              'results': all_results()}
    PINS_PATH.write_text(json.dumps(frozen, indent=1, sort_keys=True) + '\n')

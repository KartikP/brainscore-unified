"""Pin tests: the results of the public unified sites that depend on the form of xarray, frozen on xarray 2022.3.0.

The description, the inputs and the frozen pins are in ``xarray_pin_support.py``; its docstring states the form. The
pins of the sites that only a private name reaches are in test files of their modules (``PLACES`` there). Write all
pins again with ``python -m tests.test_xarray_pins --write`` (on xarray 2022.3.0 only).
"""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore_core.metrics import Score
from brainscore_core.supported_data_standards.brainio.assemblies import (
    BehavioralAssembly, DataAssembly, NeuroidAssembly)
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from tests.xarray_pin_support import (
    PINS_PATH, PLACES, describe, file_variables, neuroids, outcome, patched, pin_results, pins, placed_results,
    stimulus_table)


# ---------------------------------------------------------------- cases: B1, the walk of indexes in a record

def _index_walks(folder):
    from brainscore.run_record import PayloadCodec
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
    from brainscore.benchmarks.lahner2024 import benchmark_timeresolved
    from brainscore.model_helpers.extractors import attach_stimulus_set, in_layer_order
    from brainscore.presentation import response_stimulus_ids

    single = DataAssembly([1., 2.], coords={'stimulus_id': ('presentation', ['b', 'a'])}, dims=['presentation'])
    yield 'presentation/level', outcome(response_stimulus_ids, neuroids(), ['d', 'c', 'b', 'a'])
    yield 'presentation/single_index', outcome(response_stimulus_ids, single, ['a', 'b'])
    yield 'presentation/missing', outcome(response_stimulus_ids, neuroids(), ['a', 'b'])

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
    from brainscore.model_helpers.extractors import labelled
    yield 'extractors/labelled_levels', outcome(labelled, neuroids(), 'other-model')
    without_ids = NeuroidAssembly(np.zeros((1, 2)), coords={
        'stimulus_id': ('presentation', ['a']), 'model': ('neuroid', ['m', 'm']), 'layer': ('neuroid', ['l1', 'l2']),
        'neuroid_num': ('neuroid', [0, 0])}, dims=['presentation', 'neuroid'])
    yield 'extractors/labelled_new_ids', outcome(labelled, without_ids, 'other-model')
    yield 'extractors/labelled_same_model', outcome(labelled, neuroids(), 'm')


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
    from brainscore.benchmarks.algonauts2027 import benchmark as algonauts_benchmark
    from brainscore.data.algonauts2027 import data as algonauts_data
    from brainscore.data.cneuromod import data as cneuromod
    from brainscore.data.hebart2023 import data as hebart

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


CASES = [_index_walks, _both_forms, _multiindex_coordinates, _concatenations, _lebel, _unit_tables]


def all_results():
    results = {}
    for cases in CASES:
        for name, result in pin_results(cases).items():
            assert name not in results, name
            results[name] = result
    return results


# ---------------------------------------------------------------- tests

def _case_names():
    """The names of the frozen cases of this file (none before the first ``--write``)."""
    placed = {name for names in PLACES.values() for name in names}
    return sorted(set(pins()['results']) - placed) if PINS_PATH.is_file() else []


@pytest.mark.parametrize('name', _case_names())
def test_result(name):
    assert all_results()[name] == pins()['results'][name]


def test_no_case_without_pin():
    """Each pin is computed here or in its place, and each place holds the pins that ``PLACES`` names."""
    placed = [name for names in PLACES.values() for name in names]
    assert len(placed) == len(set(placed))
    assert sorted([*all_results(), *placed]) == sorted(pins()['results'])


def test_lebel2023_cache_of_either_file_order_loads_the_same(tmp_path):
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
        assert describe(lebel.load(context_window_tr=5)[1]) == pins()['results']['lebel2023/load_cached']


if __name__ == '__main__' and sys.argv[1:] == ['--write']:
    frozen = {'versions': {'xarray': xr.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
              'results': {**all_results(), **placed_results()}}
    PINS_PATH.write_text(json.dumps(frozen, indent=1, sort_keys=True) + '\n')

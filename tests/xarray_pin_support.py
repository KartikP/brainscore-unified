"""The shared part of the xarray pin tests: the description of a result, the small inputs and the frozen pins.

The pins are in ``xarray_pins.json`` beside this file. They were made on xarray 2022.3.0 (numpy 1.26, pandas 2.3)
with ``python -m tests.test_xarray_pins --write``, before any repair. On a later xarray they show each place where a
result differs from the frozen one. ``test_xarray_pins.py`` holds the pins of the public sites. A pin of a site that
only a private name reaches is in a test file of the site's module, which ``PLACES`` names by its module name; each
such file computes its own cases in ``xarray_pin_cases`` and names itself by that key, not by its path, so that it
finds its pins also where it is installed (the installed-package run collects plugin tests from site-packages). The test functions of these files are named ``test_xarray_pin_*`` and
``test_xarray_later_form_*``, so that the forward workflow selects them with ``-k``.

Each result is described in one form for each xarray: an assembly by its class, its dimensions, the index names of
each dimension, the coordinates and levels as ``walk_coords`` gives them (name, dtype, values, attributes) grouped by
their dimensions, in their order within each group, the data with its dtype and the attributes; a ``Dataset`` by its
variables; a table by its columns and values; an error by its type. Floats are stored as hex text, so that a
comparison is bit for bit. Text values are compared, not their dtype (object on 2022.3.0, unicode later). The inputs
are small stand-ins: the cases pin the xarray steps of our code, not a model, a fit or a data set.
"""
import functools
import importlib
import inspect
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly, walk_coords
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet

PINS_PATH = Path(__file__).parent / 'xarray_pins.json'

# The test module of each pin of a private site (the other pins are in test_xarray_pins.py).
PLACES = {
    'tests.brainscore_model.test_session_plan_recordings': [
        'channels/layer_on_neuroid', 'channels/layer_on_neuroid_part', 'channels/layer_on_presentation'],
    'tests.brainscore_model.test_task_recording_grid': [
        'recording/same_axes_other_stimulus', 'recording/same_axes_other_units', 'recording/same_axes_other_sizes',
        'recording/gather_region', 'recording/composite_regions', 'dispatch/layers_of_one', 'dispatch/layers_of_two',
        'dispatch/layers_of_other_order', 'dispatch/concat_modalities'],
    'tests.test_model.test_conformance_t4_formats': ['answers/readout_probabilities'],
    'tests.test_experiments.test_trial_states_in_results': ['trials/per_trial_coords'],
    'brainscore.benchmarks.allen2022.test': [
        'voxel/unit_names_level', 'voxel/unit_names_single_index', 'voxel/unit_names_none', 'voxel/joined_events'],
    'brainscore.benchmarks.lahner2024.test_multimodal_benchmark': [
        'lahner/read_stimulus_ids_level', 'lahner/read_stimulus_ids_clip_level', 'lahner/read_stimulus_ids_coordinate'],
    'brainscore.benchmarks.lahner2024.test': ['lahner/participant_mean'],
}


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


# ---------------------------------------------------------------- the frozen pins

@functools.lru_cache(maxsize=None)
def pins():
    return json.loads(PINS_PATH.read_text())


def pin_names(key):
    """The names of the pins of the test module ``key`` of ``PLACES`` (none before the first ``--write``)."""
    return PLACES[key] if PINS_PATH.is_file() else []


@functools.lru_cache(maxsize=None)
def pin_results(cases):
    """``{name: result}`` of the generator function ``cases`` (with a new folder when it takes one), as JSON."""
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        for name, result in cases(*((Path(folder),) if cases.__code__.co_argcount else ())):
            assert name not in results, name
            results[name] = json.loads(json.dumps(result))
    return results


def check_pin(key, cases, name):
    """The result ``name`` of ``cases`` equals its pin; ``cases`` gives exactly the pins of the test module ``key``."""
    results = pin_results(cases)
    assert sorted(results) == sorted(pin_names(key))
    assert results[name] == pins()['results'][name]


def placed_results():
    """The results of the pins of ``PLACES``, each from the cases of its own test file."""
    results = {}
    for key in PLACES:
        module = importlib.import_module(key)
        results.update(pin_results(module.xarray_pin_cases))
    return results


# ---------------------------------------------------------------- an assembly in the form of a later xarray

def later_xarray() -> bool:
    """True from xarray 2022.06 on, where ``stack`` takes ``create_index`` and each MultiIndex level is a coordinate."""
    return 'create_index' in inspect.signature(xr.DataArray.stack).parameters


class LaterForm:
    """``assembly`` as a later xarray shows it: each MultiIndex level is a key of ``indexes`` and of ``coords``.

    From xarray 2022.06 on, each MultiIndex level is a coordinate of its own and a key of ``indexes``. With this form,
    a walk of ``indexes`` or ``coords`` can be checked on xarray 2022.3.0."""

    def __init__(self, assembly):
        self._assembly = assembly

    def __getattr__(self, name):
        return getattr(self._assembly, name)

    def __getitem__(self, key):
        return self._assembly[key]

    def _levels(self):
        for dim in self._assembly.dims:
            index = self._assembly.indexes[dim] if dim in self._assembly.indexes else None
            if isinstance(index, pd.MultiIndex):
                yield from ((level, index) for level in index.names)

    @property
    def indexes(self):
        return {**dict(self._assembly.indexes), **dict(self._levels())}

    @property
    def coords(self):
        return {**dict(self._assembly.coords), **{level: self._assembly[level] for level, _ in self._levels()}}


def later_form_recording(stimuli=('a', 'b'), layers=('l1', 'l2'), unit='0'):
    return NeuroidAssembly(np.zeros((len(stimuli), len(layers))), coords={
        'stimulus_id': ('presentation', list(stimuli)), 'object_name': ('presentation', ['x'] * len(stimuli)),
        'layer': ('neuroid', list(layers)), 'neuroid_id': ('neuroid', [f'{layer}.{unit}' for layer in layers])},
        dims=['presentation', 'neuroid'])

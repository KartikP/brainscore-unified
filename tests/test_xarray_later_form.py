"""The repairs for a later xarray, checked on the pinned xarray 2022.3.0.

From xarray 2022.06 on, each MultiIndex level is a coordinate of its own and a key of ``indexes``. ``LaterForm``
shows an assembly of xarray 2022.3.0 in that form, so that a walk of ``indexes`` or ``coords`` can be checked here.
The pin tests (``test_xarray_pins.py``) check the same sites on each xarray in the forward workflow.
"""
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly, walk_coords


class LaterForm:
    """``assembly`` as a later xarray shows it: each MultiIndex level is a key of ``indexes`` and of ``coords``."""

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


def recording(stimuli=('a', 'b'), layers=('l1', 'l2'), unit='0'):
    return NeuroidAssembly(np.zeros((len(stimuli), len(layers))), coords={
        'stimulus_id': ('presentation', list(stimuli)), 'object_name': ('presentation', ['x'] * len(stimuli)),
        'layer': ('neuroid', list(layers)), 'neuroid_id': ('neuroid', [f'{layer}.{unit}' for layer in layers])},
        dims=['presentation', 'neuroid'])


def test_the_form_shows_each_level_as_a_key():
    later = LaterForm(recording())
    assert sorted(later.indexes) == ['layer', 'neuroid', 'neuroid_id', 'object_name', 'presentation', 'stimulus_id']
    assert later.coords['layer'].dims == ('neuroid',)


@pytest.mark.parametrize('form', [lambda assembly: assembly, LaterForm], ids=['pinned', 'later'])
def test_layer_provenance_reads_the_index_of_each_dimension(form):
    from brainscore._model import channels
    selector = SimpleNamespace(layer_paths=['l1', 'l2'], required_layers=['l1', 'l2'])
    with mock.patch.object(channels, 'region_selector', lambda model, region: selector):
        channels.check_layer_provenance(None, form(recording()), 'IT')
        on_presentation = NeuroidAssembly(np.zeros((2, 1)), coords={
            'stimulus_id': ('presentation', ['a', 'b']), 'layer': ('presentation', ['l1', 'l2']),
            'neuroid_id': ('neuroid', ['n1'])}, dims=['presentation', 'neuroid'])
        with pytest.raises(ValueError, match="'layer' coordinate on 'presentation'"):
            channels.check_layer_provenance(None, form(on_presentation), 'IT')


@pytest.mark.parametrize('form', [lambda assembly: assembly, LaterForm], ids=['pinned', 'later'])
def test_trials_of_other_stimuli_have_the_same_axes(form):
    from brainscore._model.recording import _same_axes
    _same_axes(form(recording(stimuli=('a',))), form(recording(stimuli=('b',))))
    with pytest.raises(ValueError, match="Trials gave different 'neuroid(_id)?' coordinates on"):
        _same_axes(form(recording(stimuli=('a',))), form(recording(stimuli=('b',), unit='1')))


def test_the_form_is_read_from_the_installed_xarray():
    import xarray as xr
    from packaging.version import Version
    from brainscore._xarray_forms import levels_are_coordinates
    assert levels_are_coordinates() is (Version(xr.__version__) >= Version('2022.06'))


@pytest.mark.parametrize('names', [['layer', 'neuroid_id'], ['layer', 'unit']])
def test_a_multi_index_replaces_the_index_and_its_levels(names):
    from brainscore._xarray_forms import with_multi_index
    index = pd.MultiIndex.from_arrays([['l2', 'l1'], ['q', 'p']], names=names)
    result = with_multi_index(recording(), 'neuroid', index)
    assert type(result) is NeuroidAssembly
    assert list(result.indexes['neuroid'].names) == names
    assert [list(result[name].values) for name in names] == [['l2', 'l1'], ['q', 'p']]
    assert [name for name, dims, _ in walk_coords(result) if dims == ('neuroid',)] == names
    assert list(result['stimulus_id'].values) == ['a', 'b'] and list(result.indexes['presentation'].names) == [
        'stimulus_id', 'object_name']


def test_each_concat_states_the_arguments_of_xarray_2022_3():
    """A later xarray changes the defaults of ``xr.concat`` (and warns where the result would differ): each call of the
    library outside the packaging scripts states the arguments of xarray 2022.3.0."""
    import ast
    from pathlib import Path
    import brainscore
    root = Path(brainscore.__file__).parent
    calls, missing = 0, []
    for path in sorted(root.rglob('*.py')):
        if 'data_packaging' in path.parts or path.name.startswith('test'):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'concat' \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in ('xr', 'xarray'):
                calls += 1
                if not {'coords', 'compat', 'join'} <= {keyword.arg for keyword in node.keywords}:
                    missing.append(f'{path.relative_to(root)}:{node.lineno}')
    assert calls >= 9 and not missing, missing

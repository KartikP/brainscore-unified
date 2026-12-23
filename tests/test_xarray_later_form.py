"""The repairs for a later xarray, checked through public entry points on each xarray.

From xarray 2022.06 on, each MultiIndex level is a coordinate of its own and a key of ``indexes``. ``LaterForm``
(``xarray_pin_support.py``) shows an assembly of xarray 2022.3.0 in that form. The later-form checks of private sites
are in the test files of their modules (``test_xarray_later_form_*``); the pin tests check the same sites on each
xarray in the forward workflow.
"""
import warnings

import numpy as np
import pytest

from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly, walk_coords
from brainscore.model_helpers.extractors import labelled
from tests.xarray_pin_support import LaterForm, later_form_recording, neuroids


def without_ids():
    """Units with a ``model`` level and no ``neuroid_id``: the relabel adds the ids as a plain coordinate."""
    return NeuroidAssembly(np.zeros((1, 2)), coords={
        'stimulus_id': ('presentation', ['a']), 'model': ('neuroid', ['m', 'm']), 'layer': ('neuroid', ['l1', 'l2']),
        'neuroid_num': ('neuroid', [0, 0])}, dims=['presentation', 'neuroid'])


def test_the_form_shows_each_level_as_a_key():
    later = LaterForm(later_form_recording())
    assert sorted(later.indexes) == ['layer', 'neuroid', 'neuroid_id', 'object_name', 'presentation', 'stimulus_id']
    assert later.coords['layer'].dims == ('neuroid',)


def test_a_relabel_gives_xarray_no_pandas_multiindex_as_a_coordinate():
    """The form is read from the installed xarray: a later xarray warns on a pandas MultiIndex given as a coordinate,
    so there the relabel sets the MultiIndex as coordinates of its own; xarray 2022.3.0 gives no such warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        labelled(neuroids(), 'other-model')
        labelled(without_ids(), 'other-model')
    assert not [warning for warning in caught
                if issubclass(warning.category, FutureWarning) and 'MultiIndex' in str(warning.message)]


@pytest.mark.parametrize('units, levels', [
    (neuroids, ['model', 'layer', 'neuroid_num', 'neuroid_id']),
    (without_ids, ['model', 'layer', 'neuroid_num']),
], ids=['ids_in_the_index', 'ids_added'])
def test_a_relabel_replaces_the_index_and_its_levels(units, levels):
    result = labelled(units(), 'other-model')
    assert type(result) is NeuroidAssembly
    assert list(result.indexes['neuroid'].names) == levels
    assert set(result['model'].values) == {'other-model'}
    assert all(str(name).startswith('other-model.') for name in result['neuroid_id'].values)
    neuroid = [name for name, dims, _ in walk_coords(result) if dims == ('neuroid',)]
    assert neuroid == levels + ([] if 'neuroid_id' in levels else ['neuroid_id'])
    assert list(result.indexes['presentation'].names) == list(units().indexes['presentation'].names)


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


def test_a_relabel_keeps_the_place_and_the_dtype_of_each_coordinate():
    """The relabelled units equal units made with these labels: a later xarray lists the levels among the coordinates
    and gives a text level a fixed width, so an index set anew must not move its levels or make them objects."""
    ids = ('longer-model.l1.0', 'longer-model.l1.1', 'longer-model.l2.0', 'longer-model.l2.1')
    made = neuroids(neuroid_ids=ids)
    made = NeuroidAssembly(made.values, dims=made.dims, coords={
        name: (dims, ['longer-model'] * 4 if name == 'model' else values) for name, dims, values in walk_coords(made)})
    result = labelled(neuroids(), 'longer-model')
    assert list(result.coords) == list(made.coords)
    for name, _, values in walk_coords(made):
        assert result[name].dtype == made[name].dtype, name
        np.testing.assert_array_equal(result[name].values, values)


def test_a_relabel_keeps_a_level_of_objects_and_the_width_of_numbers():
    units = NeuroidAssembly(np.zeros((1, 2)), coords={
        'stimulus_id': ('presentation', ['a']), 'model': ('neuroid', ['m', 'm']),
        'layer': ('neuroid', np.array(['l1', 'l2'], dtype=object)),
        'neuroid_num': ('neuroid', np.array([0, 0], dtype=np.int32))}, dims=['presentation', 'neuroid'])
    result = labelled(units, 'other-model')
    for name in ('layer', 'neuroid_num'):
        assert result[name].dtype == units[name].dtype, name
        np.testing.assert_array_equal(result[name].values, units[name].values)


def test_a_relabel_does_not_cut_a_label_to_the_width_of_the_bytes_that_it_replaces():
    units = NeuroidAssembly(np.zeros((1, 2)), coords={
        'stimulus_id': ('presentation', ['a']), 'model': ('neuroid', np.array([b'm', b'm'])),
        'layer': ('neuroid', ['l1', 'l2']), 'neuroid_num': ('neuroid', [0, 0])}, dims=['presentation', 'neuroid'])
    result = labelled(units, 'longer-model')
    assert result['model'].values.tolist() == ['longer-model'] * 2
    assert result.indexes['neuroid'].get_level_values('model').tolist() == ['longer-model'] * 2

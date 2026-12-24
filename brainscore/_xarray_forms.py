"""The form of a MultiIndex, and of the text of its levels, in the installed xarray.

On xarray 2022.3.0, the pinned version, a MultiIndex is one coordinate and its levels are virtual. From xarray 2022.06
on, each level is a coordinate of its own and a key of ``indexes``, and a ``pandas.MultiIndex`` given as a coordinate
gives a ``FutureWarning`` (from xarray 2023.09). On xarray 2022.3.0 the code makes the calls that it made before; the
other form runs only on a later xarray.
"""
import functools


@functools.lru_cache(maxsize=None)
def levels_are_coordinates() -> bool:
    """True from xarray 2022.06 on, where each MultiIndex level is a coordinate and a key of ``indexes``."""
    import inspect
    import xarray as xr
    return 'create_index' in inspect.signature(xr.DataArray.stack).parameters


def text_labels(values):
    """``np.asarray(values).astype(str)`` for the labels of a coordinate, on numpy 2 too: a MultiIndex level made of a
    text column of pandas 3 has the variable-width text of numpy 2 (kind 'T'), which casts to a fixed width only
    through objects."""
    import numpy as np
    labels = np.asarray(values)
    return (labels.astype(object) if labels.dtype.kind == 'T' else labels).astype(str)


def _holds(dtype, labels) -> bool:
    """Whether each of ``labels``, an array, stays equal when it is cast to ``dtype``."""
    import numpy as np
    try:
        with np.errstate(invalid='ignore', over='ignore'):
            return labels.astype(dtype).tolist() == labels.tolist()
    except (TypeError, ValueError, OverflowError):
        return False


def with_multi_index(assembly, dim: str, index):
    """``assembly``, of its own class, with the ``pandas.MultiIndex`` ``index`` as the index of ``dim``, in place of
    the index of ``dim`` and its levels.

    On a later xarray the levels stand where the replaced index stood, as on xarray 2022.3.0, and a level keeps the
    dtype of the coordinate that it replaces, if that dtype holds each new label exactly. A text level gets the width
    of its own values, as a level made from a list of them has. Any other level has the dtype that xarray reads from
    ``index``.
    """
    if not levels_are_coordinates():
        return assembly.assign_coords({dim: index})
    import numpy as np
    import xarray as xr
    present = assembly.indexes[dim] if dim in assembly.indexes else None
    old = {dim, *(present.names if present is not None else ())}
    variables = assembly.coords.variables
    new = xr.indexes.PandasMultiIndex(index, dim)
    dtypes = dict(new.level_coords_dtype)
    for name in dtypes:
        if name in old and name in variables:
            dtype, labels = variables[name].dtype, np.asarray(index.unique(name))
            if getattr(dtype, 'kind', None) == 'U':
                dtype = labels.astype(str).dtype
            if _holds(dtype, labels):
                dtypes[name] = dtype
    new = xr.indexes.PandasMultiIndex(index, dim, level_coords_dtype=dtypes)
    levels, coords = new.create_variables(), {}
    for name, variable in variables.items():
        coords.update(levels if name in old else {name: variable})
    coords.update(levels)       # a dimension that had no index
    indexes = {name: held for name, held in assembly.xindexes.items() if name not in old}
    return assembly.drop_vars(list(variables)).assign_coords(
        xr.Coordinates(coords, indexes={**indexes, **dict.fromkeys(levels, new)}))

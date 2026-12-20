"""The form of a MultiIndex in the installed xarray.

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


def with_multi_index(assembly, dim: str, index):
    """``assembly``, of its own class, with the ``pandas.MultiIndex`` ``index`` as the index of ``dim``, in place of
    the index of ``dim`` and its levels."""
    if not levels_are_coordinates():
        return assembly.assign_coords({dim: index})
    import xarray as xr
    present = assembly.indexes[dim] if dim in assembly.indexes else None
    old = [dim, *(present.names if present is not None else ())]
    plain = assembly.drop_vars([name for name in old if name in assembly.coords])
    return plain.assign_coords(xr.Coordinates.from_pandas_multiindex(index, dim))

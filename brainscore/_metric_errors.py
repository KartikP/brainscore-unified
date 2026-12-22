"""What to do when a metric of brainscore_vision stops on the assemblies it was given.

These metrics pass on the errors of scikit-learn and xarray, which name neither the argument of the metric nor the
coordinate to correct. ``load_metric`` returns them through ``explained``: a call that succeeds is unchanged, and a
call that fails for a known reason raises the same type of error with the cause and the argument to change.
"""
import functools
import re

_PAGE = 'docs/guides/write_a_benchmark.md, section "Metrics"'


class _AbsentCoordinate(KeyError):
    """A ``KeyError`` whose text prints as written (a ``KeyError`` prints the quoted form of its key)."""

    __str__ = Exception.__str__


def explained(metric, identifier: str):
    """``metric``, whose call explains a known failure. Its class stays a class of the same name, a subclass of its
    own class: only ``__call__`` changes. A function (no class of its own) is returned as it is."""
    cls = type(metric)
    if '__call__' not in {name for base in cls.__mro__ for name in vars(base)} or not hasattr(metric, '__dict__'):
        return metric
    if cls.__module__ == 'builtins':
        return metric
    metric.__class__ = _explaining(cls, identifier)
    return metric


@functools.lru_cache(maxsize=None)
def _explaining(cls, identifier: str):
    def __call__(self, *args, **kwargs):
        try:
            return super(explaining, self).__call__(*args, **kwargs)
        except (ValueError, KeyError, AssertionError) as error:
            reason = _reason(identifier, error, args)
            if reason is None:
                raise
            raise (_AbsentCoordinate if type(error) is KeyError else type(error))(reason) from error

    def __reduce__(self):       # a copy or a pickle is made of the class that a module holds
        plain = object.__new__(cls)
        plain.__dict__.update(self.__dict__)
        return explained, (plain, identifier)
    explaining = type(cls.__name__, (cls,), {'__call__': functools.wraps(cls.__call__)(__call__),
                                             '__reduce__': __reduce__, '__module__': cls.__module__,
                                             '__qualname__': cls.__qualname__, '__doc__': cls.__doc__})
    return explaining


def _reason(identifier: str, error, assemblies) -> 'str | None':
    """Why ``load_metric(identifier)`` stopped with ``error``, and what to change; None for another error."""
    text = str(error)
    if type(error) is ValueError and (sizes := re.search(
            r'The (test|train)_size = (\d+) should be greater or equal to the number of classes = (\d+)', text)):
        return (f"the metric '{identifier}' cannot split the stimuli: each {sizes[1]} set holds {sizes[2]} stimuli, "
                f"and the split keeps one of each of the {sizes[3]} values of the stratification coordinate "
                f"('object_name') in it. Give a larger {sizes[1]} set, for example load_metric('{identifier}', "
                f"crossvalidation_kwargs=dict(splits=10, train_size=0.5)), or no stratification: "
                f"crossvalidation_kwargs=dict(stratification_coord=None). See {_PAGE}.")
    if type(error) is ValueError and (bound := re.search(
            r'`n_components` upper bound is (\d+)\. Got (\d+)', text)):
        return (f"the metric '{identifier}' fits {bound[2]} PLS components, and the data allows at most {bound[1]} "
                f"(the smaller of the number of model units and of stimuli to fit). Record a layer with more units, "
                f"show more stimuli, or use a metric with no such limit: load_metric('linear_predictivity') or "
                f"load_metric('ridge'). See {_PAGE}.")
    if type(error) is KeyError and error.args and isinstance(error.args[0], str):
        return _absent_coordinate(identifier, error.args[0], assemblies)
    if type(error) is AssertionError and not text:
        return _different_stimuli(identifier, assemblies)
    return None


def _absent_coordinate(identifier, name, assemblies):
    for position, assembly in enumerate(assemblies[:2]):
        if not hasattr(assembly, 'dims') or 'presentation' not in assembly.dims or hasattr(assembly, name):
            continue
        has = sorted(str(coordinate) for coordinate, value in assembly.coords.items()
                     if value.dims == ('presentation',) and coordinate != 'presentation')
        return (f"the metric '{identifier}' reads the presentation coordinate '{name}', and the "
                f"{('first', 'second')[position]} assembly has no coordinate of that name (it has {has}). Give the "
                f"axis at least two coordinates: a single one loses its name in an assembly. Or, for a coordinate that "
                f"the data does not have, name another one in crossvalidation_kwargs (split_coord, "
                f"stratification_coord). See {_PAGE}.")
    return None


def _different_stimuli(identifier, assemblies):
    """The text of the check that both assemblies hold the same stimuli, which has none of its own."""
    if len(assemblies) < 2 or not all(hasattr(assembly, 'stimulus_id') for assembly in assemblies[:2]):
        return None
    first, second = ([str(value) for value in assembly['stimulus_id'].values] for assembly in assemblies[:2])
    if sorted(first) == sorted(second):
        return None
    start = f"the metric '{identifier}' compares two assemblies with one row for each stimulus_id in both. "
    if set(first) == set(second):
        name = 'second' if len(second) > len(set(second)) else 'first'
        return (f"{start}The {name} one has more than one row for a stimulus_id ({len(first)} and {len(second)} rows, "
                f"{len(set(first))} stimuli): a repetition of a stimulus is a row of its own. Take the mean over the "
                f"repetitions first, grouped by each presentation coordinate except 'repetition': "
                f"assembly.multi_groupby(['stimulus_id', 'object_name']).mean(dim='presentation'). See "
                f'docs/guides/add_data.md, "Repeated trials".')
    only = [sorted(set(first) - set(second))[:3], sorted(set(second) - set(first))[:3]]
    return (f"{start}Here the stimulus_id values differ: only in the first {only[0]}, only in the second {only[1]} "
            f"(at most three of each). Give both the stimulus_id of the stimulus set. See {_PAGE}.")

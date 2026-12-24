"""One stand-in benchmark for the tests of the score builders.

It carries every attribute a real benchmark always has (``BenchmarkBase``:
``identifier``, ``version``, ``ceiling``, ``parent``, ``bibtex``), so a score builder
that starts to read one more of them does not break the tests that use it.
"""
from brainscore.benchmarks._ceilings import digest
from brainscore_core.benchmarks import BenchmarkBase
from brainscore_core.metrics import Score


def stated(value) -> Score:
    """A ceiling of ``value`` (one number, or one for each unit) that says what it is, as the ceiling of a benchmark
    from repeated trials does."""
    return Score(value, attrs={'status': 'unbiased', 'estimator': 'across_trial_variance', 'trials': 'repetition',
                               'bound_to': digest(value)})


class StandInBenchmark(BenchmarkBase):
    """A benchmark with the fields of ``BenchmarkBase`` and the extra attributes a test gives."""

    def __init__(self, ceiling, version=1, identifier='stand-in-benchmark', **attributes):
        super().__init__(identifier=identifier, ceiling=ceiling, version=version, parent='stand-in')
        for name, value in attributes.items():
            setattr(self, name, value)

    def __call__(self, candidate):
        raise NotImplementedError('a stand-in for the score builders; it runs no subject')


def without_init(cls, identifier, ceiling, version, **attributes):
    """An instance of a real benchmark class built without ``__init__`` (which loads
    data), with the fields of ``BenchmarkBase`` and the extra attributes a test gives."""
    benchmark = object.__new__(cls)
    BenchmarkBase.__init__(benchmark, identifier=identifier, ceiling=ceiling, version=version,
                           parent='stand-in')
    for name, value in attributes.items():
        setattr(benchmark, name, value)
    return benchmark


def with_labels_of_a_table(assembly):
    """``assembly`` with each text label as the array of a pandas text column, set as vision sets the columns of the
    stimulus table: coordinates first, then one index of them. On pandas 3 with numpy 2 such a label has the text type
    of numpy 2."""
    import pandas as pd
    for dim in ('presentation', 'neuroid'):
        names = list(assembly.indexes[dim].names)
        labels = {name: assembly[name].values.tolist() for name in names}
        assembly = assembly.reset_index(dim)
        assembly = assembly.assign_coords({name: (dim, pd.Series(values).values) for name, values in labels.items()})
        assembly = assembly.set_index({dim: names})
    return assembly

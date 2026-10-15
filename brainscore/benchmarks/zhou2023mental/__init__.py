"""Sixteen Mental Jenga protocol/experiment/condition benchmarks."""

from brainscore import benchmark_registry


def _load(experiment, condition, protocol):
    from .benchmark import MentalJenga
    return MentalJenga(experiment, condition, protocol)


for _protocol in ('coggym', 'original'):
    for _experiment in (1, 2, 3):
        _conditions = ('selection', 'prediction', 'responsibility') if _experiment < 3 else (
            'prediction', 'responsibility')
        for _condition in _conditions:
            _key = f'Zhou2023Mental.exp{_experiment}-{_condition}-{_protocol}'
            benchmark_registry[_key] = lambda e=_experiment, c=_condition, p=_protocol: _load(e, c, p)

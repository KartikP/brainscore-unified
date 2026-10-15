"""Lazy registrations for the user-supplied Mental Jenga EML package."""

from brainscore import data_registry, stimulus_set_registry
from brainscore.data.local import LocalAsset, register

register(LocalAsset(
    name='zhou2023mental', env_var='BRAINSCORE_MENTAL_JENGA_ROOT',
    default_path='Downloads/Zhou2023Mental', kind='stimuli',
    why_local='The supplied CogGym adaptation is not redistributed by this plugin.',
    source='https://coggym.org/', obtain='Obtain the Zhou2023Mental EML study folder.',
    used_by=['Zhou2023Mental.*'],
))


def _dataset(experiment):
    from .data import load_targets
    return load_targets(experiment)


def _stimuli(experiment):
    from .data import load_stimuli
    return load_stimuli(experiment)


for _experiment in (1, 2, 3):
    _key = f'Zhou2023Mental.exp{_experiment}'
    data_registry[_key] = lambda e=_experiment: _dataset(e)
    stimulus_set_registry[_key] = lambda e=_experiment: _stimuli(e)

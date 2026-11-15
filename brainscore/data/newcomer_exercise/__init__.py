"""Exercise data plugin: registers made-up stimuli, a recording and participant choices."""
from brainscore import data_registry, stimulus_set_registry

from .data import load_choices, load_fit_stimulus_set, load_recording, load_stimulus_set

stimulus_set_registry['newcomer-stimuli'] = load_stimulus_set
stimulus_set_registry['newcomer-fit-stimuli'] = load_fit_stimulus_set
data_registry['newcomer-recording'] = load_recording
data_registry['newcomer-choices'] = load_choices

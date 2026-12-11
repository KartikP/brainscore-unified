"""A2: activation extraction must bypass result_caching while a perturbation is
active, so a lesioned run never returns cached UNperturbed activations."""
import os

import numpy as np

from brainscore import BrainScoreModel
from brainscore_core.events import Perturbation, PerturbationApplied, Selection, StateChange
from brainscore_core.streaming_helpers import apply_state_change, stimulus_session
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet


def _run_recording(perturbed: bool):
    seen = []

    def extractor(stimuli, layers):
        seen.append(os.environ.get('RESULTCACHING_DISABLE'))
        return NeuroidAssembly(np.ones((len(stimuli), 1)), dims=['presentation', 'neuroid'], coords={
            'stimulus_id': ('presentation', list(stimuli['stimulus_id'])),
            'neuroid_id': ('neuroid', ['u0']), 'layer': ('neuroid', [layers[0]])})

    subject = BrainScoreModel(
        'cache-check', extractor={'vision': extractor}, region_layer_map={'IT': 'layer'},
        intervention={'lesion': lambda change: (
            PerturbationApplied(handle_id='h1', target=change.target, perturbation=change.perturbation), lambda: None)})
    if perturbed:
        apply_state_change(subject, StateChange(
            kind='ablation', target=Selection('layer'), perturbation=Perturbation('zero')))
    stimuli = StimulusSet([{'stimulus_id': 's0', 'image_file_name': 's0.png'}])
    stimuli.identifier = 'cache-check-stim'
    session = stimulus_session(stimuli, ['neural:IT'])
    subject.participate(session)
    assert session.collect('neural:IT').shape == (1, 1)
    return seen[-1]


def test_cache_bypassed_while_perturbed(monkeypatch):
    monkeypatch.delenv('RESULTCACHING_DISABLE', raising=False)
    assert _run_recording(perturbed=True) == '1'
    assert os.environ.get('RESULTCACHING_DISABLE') is None


def test_cache_untouched_when_not_perturbed(monkeypatch):
    monkeypatch.delenv('RESULTCACHING_DISABLE', raising=False)
    assert _run_recording(perturbed=False) is None
    assert os.environ.get('RESULTCACHING_DISABLE') is None


def test_prior_disable_flag_is_restored(monkeypatch):
    monkeypatch.setenv('RESULTCACHING_DISABLE', 'some.module')
    assert _run_recording(perturbed=True) == '1'
    assert os.environ.get('RESULTCACHING_DISABLE') == 'some.module'
